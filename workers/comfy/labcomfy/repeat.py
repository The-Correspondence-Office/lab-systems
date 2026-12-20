"""Reuse the text-to-image sampler to repair offset seams before VAE decoding."""
import labworker

PROPERTIES = {
    'tileable': {'type': 'boolean', 'default': False,
                 'description': 'Run a second masked pass with the same prompt to join opposite edges.'},
    'tile_axes': labworker.choice({'xy': 'Both', 'x': 'Left/right', 'y': 'Top/bottom'}, 'xy'),
    'seam_percent': {'type': 'number', 'minimum': 2, 'maximum': 50, 'default': 12.5},
    'repair_strength': {'type': 'number', 'minimum': 0.1, 'maximum': 1, 'default': 1},
}


def padding(p, stride, max_pixels, max_side):
    axes = p.get('tile_axes', 'xy')
    pad = 4
    if max_pixels:
        while pad:
            w = p['width'] + (2 * pad * stride if 'x' in axes else 0)
            h = p['height'] + (2 * pad * stride if 'y' in axes else 0)
            if w * h <= max_pixels and max(w, h) <= max_side:
                break
            pad -= 1
        if not pad:
            raise ValueError('Choose a smaller texture to leave space for wrapped borders.')
    return pad


def apply(graph, p, stride, max_pixels=None, max_side=4096):
    if not p.get('tileable'):
        return
    axes = p.get('tile_axes', 'xy')
    strength = p.get('repair_strength', 1)
    pad = padding(p, stride, max_pixels, max_side)
    tile = dict(axes=axes, pad=pad, percent=p.get('seam_percent', 12.5))
    decode = next(k for k, n in graph.items() if n['class_type'] == 'VAEDecode')
    save = next(n['inputs'] for n in graph.values() if n['class_type'] == 'SaveImage')
    first = graph[decode]['inputs']['samples']
    sampler = graph[first[0]]

    def add(kind, **inputs):
        key = str(max(map(int, graph)) + 1)
        graph[key] = {'class_type': kind, 'inputs': inputs}
        return [key, 0]

    latent = add('LabTileLatent', **tile, stage='repair', samples=first)
    args = dict(sampler['inputs'], latent_image=latent)
    if sampler['class_type'] == 'SamplerCustomAdvanced':
        # Qwen reference and turbo use an explicit schedule and noise source.
        args['noise'] = add('RandomNoise', noise_seed=p['seed'] ^ 1)
        if strength < 1:
            args['sigmas'] = add('SplitSigmasDenoise', sigmas=args['sigmas'], denoise=strength)
            args['sigmas'][1] = 1
    elif sampler['class_type'] == 'KSamplerAdvanced':
        # Krea's SDA adapter is only active for the first two steps.
        early = graph[sampler['inputs']['latent_image'][0]]['inputs']
        start = min(args['steps'] - 1, round(args['steps'] * (1 - strength)))
        args['noise_seed'] ^= 1
        if start < early['end_at_step']:
            args['latent_image'] = add('KSamplerAdvanced', **dict(early, latent_image=latent,
                                       noise_seed=args['noise_seed'], start_at_step=start))
        else:
            args.update(add_noise='enable', start_at_step=start)
    else:
        args.update(seed=args['seed'] ^ 1, denoise=strength)
    repaired = add(sampler['class_type'], **args)
    graph[decode]['inputs']['samples'] = add('LabTileLatent', **tile, stage='decode', samples=repaired)
    border = pad * stride
    save['images'] = add('ImageCrop', image=[decode, 0], width=p['width'], height=p['height'],
                         x=border if 'x' in axes else 0, y=border if 'y' in axes else 0)
