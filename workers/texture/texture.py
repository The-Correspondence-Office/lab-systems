"""Choose a repeat length, then join overlapping strips along a low-error path."""
import numpy as np
from PIL import Image, ImageOps

import labworker


def period(image):
    """Find a strong horizontal repeat that leaves room for a cut."""
    h, w = image.shape[:2]
    sample = image[::max(1, h // 64)]
    lines = sample.transpose(0, 2, 1).reshape(-1, w).astype(float)
    lines -= lines.mean(axis=1, keepdims=True)
    # Zero padding gives linear (not circular) autocorrelation. Normalize by
    # the energy in the two strips so a wider overlap does not win by default.
    power = np.abs(np.fft.rfft(lines, n=2*w)) ** 2
    corr = np.fft.irfft(power.sum(axis=0), n=2*w)
    energy = np.r_[0, np.cumsum((lines**2).sum(axis=0))]
    shifts = np.arange(2*w//3, w - w//16 + 1)
    norm = np.sqrt(energy[w-shifts] * (energy[w] - energy[shifts]))
    scores = corr[shifts] / np.maximum(norm, 1)
    # APPROXIMATION: accept near-ties to retain more of a repeating pattern.
    padded = np.pad(scores, 1, constant_values=-np.inf)
    peaks = (scores >= padded[:-2]) & (scores >= padded[2:])
    candidates = shifts[peaks & (scores >= max(.35, scores.max() - .025))]
    return int(candidates[-1]) if candidates.size else w - w//6


def cut(cost, closed):
    """Cross the strip top to bottom. Allow sideways runs along gaps like mortar."""
    h, w = cost.shape
    total = cost[0].copy()
    x = np.arange(w)
    if closed:
        start = (cost[0] + cost[-1]).argmin()
        total[x != start] = np.inf
    parent = np.empty((h, w), dtype=np.int32)
    for y in range(1, h):
        # A horizontal run costs the sum of the visited pixels. Prefix minima
        # give the cheapest entry column from either side in linear time.
        row = cost[y]
        prefix = row.cumsum()
        left = total - (prefix - row)
        right = total + prefix
        a = np.maximum.accumulate(np.where(left <= np.minimum.accumulate(left), x, 0))
        b = np.minimum.accumulate(np.where(right <= np.minimum.accumulate(right[::-1])[::-1], x, w-1)[::-1])[::-1]
        lcost, rcost = left[a] + prefix, right[b] - prefix + row
        parent[y] = np.where(lcost <= rcost, a, b)
        total = np.minimum(lcost, rcost)
    path = np.empty(h, dtype=int)
    path[-1] = start if closed else total.argmin()
    for y in range(h-1, 0, -1):
        path[y-1] = parent[y, path[y]]
    return path


def join(image, length, feather, closed):
    overlap = image.shape[1] - length
    result = image[:, :length].copy()
    left = result[:, :overlap].astype(np.float32)
    right = image[:, length:].astype(np.float32)
    cost = ((left-right)**2).mean(axis=2)
    path = cut(cost[:, 1:-1], closed) + 1
    distance = np.arange(overlap) - path[:, None]
    weight = np.clip(.5 - distance / max(1, 2*feather), 0, 1) if feather else distance < 0
    weight[:, 0], weight[:, -1] = 1, 0
    result[:, :overlap] = np.rint(left + (right-left)*weight[..., None])
    return result


class Texture:
    name = 'texture'
    kinds = [{'id': 'texture.tileable', 'title': 'Texture · make tileable', 'form': name,
              'output': 'image', 'max_runtime_s': 120,
              'inputs': [{'field': 'images', 'media': ['image'], 'min': 1, 'max': 1}],
              'params': {'type': 'object', 'additionalProperties': False, 'properties': {
                  'axes': labworker.choice({'xy': 'Both', 'x': 'Left/right', 'y': 'Top/bottom'}, 'xy'),
                  'align': {'type': 'boolean', 'default': True, 'description': 'Find a repeating pattern before cutting.'},
                  'feather': {'type': 'integer', 'minimum': 0, 'maximum': 8, 'default': 1,
                              'description': 'Blend radius in pixels. Use zero for sharp patterns.'},
              }}}]

    def available(self):
        return {'texture.tileable': None}

    def run(self, job, progress):
        axes = job.params.get('axes', 'xy')
        if axes not in ('x', 'y', 'xy') or len(job.inputs.get('images', [])) != 1:
            raise labworker.JobError('Select one texture and at least one axis.')
        try:
            with Image.open(job.inputs['images'][0]['path']) as src:
                if min(src.size) < 128 or max(src.size) > 4096:
                    raise labworker.JobError('Each side must be 128 to 4096 pixels.')
                oriented = ImageOps.exif_transpose(src)
                pixels = np.asarray(oriented.convert('RGBA' if oriented.has_transparency_data else 'RGB'))
        except (OSError, Image.DecompressionBombError):
            raise labworker.JobError('Cannot decode the texture.') from None
        for i, axis in enumerate(axes):
            if job.cancelled.is_set():
                raise labworker.Cancelled()
            progress(i, len(axes), 'Joining ' + axis)
            strip = pixels if axis == 'x' else pixels.swapaxes(0, 1)
            width = strip.shape[1]
            length = period(strip) if job.params.get('align', True) else width - width//6
            result = join(strip, length, job.params.get('feather', 1), closed=i > 0)
            pixels = result if axis == 'x' else result.swapaxes(0, 1)
        Image.fromarray(pixels).save(job.out_dir / 'tile.png')
        return ['tile.png'], {'width': pixels.shape[1], 'height': pixels.shape[0]}


if __name__ == '__main__':
    labworker.main(Texture())
