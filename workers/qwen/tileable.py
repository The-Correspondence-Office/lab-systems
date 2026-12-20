"""Repair a shifted tile with Qwen's visual-mask edit workflow."""
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops

import qwen_workflow as qw

PAD = 64
PROMPT = ("Remove the seams. Continue the surrounding texture, pattern, scale, lighting and colors "
          "across each join so the image tiles naturally. Do not add borders or new objects.")


def source(job):
    entries = job.inputs.get('images', [])
    if len(entries) != 1 or entries[0].get('role'):
        raise ValueError('Make tileable needs one image without a role')
    p = job.params
    if p['axes'] not in ('x', 'y', 'xy') or not 0 <= p['strength'] <= 1:
        raise ValueError('Use axes x, y or xy and strength between 0 and 1')
    image = qw.open_oriented(entries[0]['path'])
    if min(image.size) < 128 or max(image.size) > 4096:
        raise ValueError('Tile dimensions must be between 128 and 4096 pixels')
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


def run(comfy, job, progress, model):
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
    size = qw.upscaled_dimensions(*padded, 1)
    params = dict(model=model, profile='standard', scheduler='simple', steps=40, cfg=1,
                  prompt=PROMPT + '\n' + p['prompt'].strip(), negative_prompt='', seed=p['seed'],
                  transparent=False, reference_resolution=0)
    with TemporaryDirectory() as tmp:
        refs = []
        for role, image in [('edit_target', original), ('mask', visual)]:
            path = Path(tmp) / f'{role}.png'
            wrapped = wrap(ImageChops.offset(image, dx, dy))
            method = Image.Resampling.NEAREST if role == 'mask' else Image.Resampling.LANCZOS
            wrapped.resize(size, method).save(path)
            refs.append(qw.Ref(comfy.input_name(job, path), path, role))
        workflow, meta = qw.build('edit', params, refs, None, job.id)
        for ref in refs:
            comfy.stage(job, ref.path)
    names = comfy.run(job, workflow, progress)
    if len(names) != 1:
        raise ValueError('Expected one Qwen tile repair')
    result = job.out_dir / names[0]
    edit = qw.open_oriented(result).convert('RGB')
    if edit.size != size:
        raise ValueError('Unexpected Qwen tile repair dimensions')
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
