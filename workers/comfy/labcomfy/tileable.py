"""Offset a texture and sample only the seam in the model's latent space."""
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageOps

import labworker

PAD = 64
PROMPT = 'A continuous repeating surface texture, even lighting, consistent pattern and scale, straight-on view.'


def kind(name, title, seed, runtime=1800):
    return {'id': name + '.tileable', 'title': title + ' · make tileable', 'form': name,
            'output': 'image', 'max_runtime_s': runtime,
            'inputs': [{'field': 'images', 'media': ['image'], 'min': 1, 'max': 1}],
            'params': {"type": "object", "additionalProperties": False, "required": [],
              "properties": {
                  "axes": labworker.choice({"xy": "Both", "x": "Left/right", "y": "Top/bottom"}, "xy"),
                  "width": {"type": "integer", "minimum": 8, "maximum": 1024, "multipleOf": 2, "default": 64,
                            "description": "Total seam width in pixels, including feather. Use an even number."},
                  "feather": {"type": "integer", "minimum": 0, "maximum": 512, "default": 16,
                              "description": "Fade inside each side of the band. At most half the width."},
                  "prompt": {"type": "string", "maxLength": 7800, "default": ""},
                  "strength": {"type": "number", "minimum": 0, "maximum": 1, "default": 1,
                               "description": "Opacity of the repair."},
                  "seed": seed,
              }}}


def source(job):
    entries = job.inputs.get('images', [])
    if len(entries) != 1 or entries[0].get('role'):
        raise ValueError('Make tileable needs one image without a role')
    p = job.params
    if p['axes'] not in ('x', 'y', 'xy') or not 0 <= p['strength'] <= 1:
        raise ValueError('Use axes x, y or xy and strength between 0 and 1')
    try:
        with Image.open(entries[0]['path']) as raw:
            if min(raw.size) < 128 or max(raw.size) > 4096:
                raise ValueError('Tile dimensions must be between 128 and 4096 pixels')
            image = ImageOps.exif_transpose(raw)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Cannot decode texture') from exc
    width = p['width']
    if not 8 <= width <= 1024 or width % 2 or any(width >= n for axis, n in zip('xy', image.size) if axis in p['axes']):
        raise ValueError('Use an even seam width smaller than each selected dimension')
    if not 0 <= p['feather'] <= width // 2:
        raise ValueError('Feather cannot exceed half the seam width')
    return image.convert('RGBA' if image.has_transparency_data else 'RGB')


def band(size, axis, width, feather):
    """Build one arm in source coordinates. A pixel at either edge has distance zero."""
    n = size[axis]
    line = Image.new('L', (1, n) if axis else (n, 1))
    half = width // 2
    edge = [255] * (half - feather) + [round(255 * i / (feather + 1)) for i in range(feather, 0, -1)]
    line.putdata(edge + [0] * (n - width) + edge[::-1])
    return line.resize(size, Image.Resampling.NEAREST)


def wrap(image):
    w, h = image.size
    out = Image.new(image.mode, (w + 2 * PAD, h + 2 * PAD))
    for x in (-w, 0, w):
        for y in (-h, 0, h):
            out.paste(image, (PAD + x, PAD + y))
    return out


def match_and_transpose(image):
    """Blend strips one period apart, then cut through the middle of the blend.

    Each pair represents the same pixel, not reflected neighbors. Keep the outer
    half of the padding for context only. Transpose for the other direction.
    """
    w, h = image.size
    period = w - 2 * PAD
    start = PAD // 2
    left = image.crop((start, 0, start + PAD, h))
    right = image.crop((start + period, 0, start + period + PAD, h))
    ramp = Image.new('L', (PAD, 1))
    ramp.putdata([round(255 * i / (PAD - 1)) for i in range(PAD)])
    blend = Image.composite(left, right, ramp.resize(left.size))
    image.paste(blend, (start, 0))
    image.paste(blend, (start + period, 0))
    return image.transpose(Image.Transpose.TRANSPOSE)


def run(comfy, job, progress, build, schema=None):
    original = source(job)
    p = job.params
    axes = p['axes']
    w, h = original.size
    dx, dy = w // 2 if 'x' in axes else 0, h // 2 if 'y' in axes else 0
    visual = Image.new('L', original.size)
    opacity = Image.new('L', original.size)
    for axis in axes:
        index = 'xy'.index(axis)
        visual = ImageChops.lighter(visual, band(original.size, index, p['width'], 0))
        opacity = ImageChops.lighter(opacity, band(original.size, index, p['width'], p['feather']))

    padded = (w + 2 * PAD, h + 2 * PAD)
    scale = min(1, 2048 / max(padded))
    props = schema['properties'] if schema else {}
    minimum = props['width']['minimum'] if props else 256
    size = tuple(max(minimum, round(n * scale / 32) * 32) for n in padded)
    params = dict(width=size[0], height=size[1], seed=p['seed'], prompt=(p['prompt'].strip() or PROMPT))
    defaults = {k: spec['default'] for k, spec in props.items() if 'default' in spec}
    workflow, meta = build({**defaults, **params}, job.id)
    # Replace the empty text-to-image latent. The encoder clears the masked
    # pixels before encoding and attaches a noise mask for the full sampler run.
    latent = next(key for key, node in workflow.items() if node['class_type'].startswith('Empty')
                  and 'Latent' in node['class_type'])
    vae = next(key for key, node in workflow.items() if node['class_type'] == 'VAELoader')
    try:
        with TemporaryDirectory() as tmp:
            for key, image in [('texture', original.convert('RGB')), ('mask', visual)]:
                path = Path(tmp) / f'{key}.png'
                wrapped = wrap(ImageChops.offset(image, dx, dy))
                method = Image.Resampling.NEAREST if key == 'mask' else Image.Resampling.LANCZOS
                wrapped.resize(size, method).save(path)
                name = comfy.stage(job, path)
                workflow[key] = {'class_type': 'LoadImage', 'inputs': {'image': name}}
        workflow['channel'] = {'class_type': 'ImageToMask', 'inputs': {'image': ['mask', 0], 'channel': 'red'}}
        workflow[latent] = {'class_type': 'VAEEncodeForInpaint', 'inputs': {
            'pixels': ['texture', 0], 'vae': [vae, 0], 'mask': ['channel', 0], 'grow_mask_by': 0}}
        names = comfy.run(job, workflow, progress)
    except Exception:
        comfy.cleanup(job)
        raise
    if len(names) != 1:
        raise ValueError('Expected one tile repair')
    result = job.out_dir / names[0]
    with Image.open(result) as decoded:
        edit = decoded.convert('RGB')
    if edit.size != size:
        raise ValueError('Unexpected tile repair dimensions')
    edit = edit.resize(padded, Image.Resampling.LANCZOS)
    if axes == 'xy':
        edit = match_and_transpose(match_and_transpose(edit))
    edit = edit.crop((PAD, PAD, PAD + w, PAD + h))
    repair = ImageChops.offset(edit, -dx, -dy)
    output = Image.composite(repair, original.convert('RGB'), opacity.point(lambda a: a * p['strength']))
    if original.mode == 'RGBA':
        output.putalpha(original.getchannel('A'))
    output.save(result, 'PNG')
    meta.update(width=w, height=h, tileable={k: p[k] for k in ('axes', 'width', 'feather', 'strength')})
    return names, meta
