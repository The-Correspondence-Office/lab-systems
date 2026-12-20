"""Comfy node for masked resampling and wraparound VAE context."""
import torch


class TileLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'samples': ('LATENT',), 'stage': (['repair', 'decode'],),
                             'axes': (['xy', 'x', 'y'],), 'percent': ('FLOAT', {'default': 12.5})}}

    RETURN_TYPES = ('LATENT',)
    FUNCTION = 'prepare'
    CATEGORY = 'Lab'

    def prepare(self, samples, stage, axes, percent):
        x = samples['samples']
        # MOSS uses 16 pixels per latent cell. Four extra cells give each
        # border 64 pixels of context from the opposite side.
        pad = 4
        dims = tuple(-1 if axis == 'x' else -2 for axis in axes)
        if stage == 'repair':
            shifts = [x.size(d) // 2 for d in dims]
            x = torch.roll(x, shifts, dims)
            mask = x.new_zeros((x.shape[0], *x.shape[-2:]))
            for d, center in zip(dims, shifts):
                radius = max(1, round(x.size(d) * percent / 200))
                mask.narrow(d, center - radius, 2 * radius).fill_(1)
            return ({'samples': wrap(x, dims, pad), 'noise_mask': wrap(mask, dims, pad)},)

        # Join the independently sampled copies in the overlap before undoing
        # the shift. The VAE gets fresh wrapped context, removed after decode.
        for d in dims:
            n = x.size(d) - 2 * pad
            strip = x.movedim(d, -1)
            ramp = torch.linspace(0, 1, 2 * pad, device=x.device, dtype=x.dtype)
            blend = torch.lerp(strip[..., n:], strip[..., :2*pad], ramp)
            strip = torch.cat((blend[..., pad:], strip[..., 2*pad:n], blend[..., :pad]), -1)
            x = strip.movedim(-1, d).roll(-(n // 2), d)
        return ({'samples': wrap(x, dims, pad)},)


def wrap(x, dims, pad):
    for d in dims:
        x = torch.cat((x.narrow(d, x.size(d)-pad, pad), x, x.narrow(d, 0, pad)), d)
    return x


NODE_CLASS_MAPPINGS = {'LabTileLatent': TileLatent}
