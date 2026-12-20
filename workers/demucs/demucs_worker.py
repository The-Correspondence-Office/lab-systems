"""Offline HTDemucs stem separation."""
from pathlib import Path

import labworker
from labworker.stems import RATE, StemWorker, segment_progress, stem_kind

WEIGHTS = '955717e8-8726e21a.th'
STEMS = ('vocals', 'drums', 'bass', 'other')


def load_model(path):
    import torch
    from demucs.repo import check_checksum
    from demucs.states import load_model as restore

    # Demucs checkpoints include the model class. Check the upstream filename
    # checksum before opening the local checkpoint with PyTorch 2.8.
    check_checksum(path, path.stem.split('-')[1])
    package = torch.load(path, map_location='cpu', weights_only=False)
    return restore(package).eval()


def separate(model, mix, job, progress):
    import torch
    from demucs.apply import apply_model

    # Keep full tracks in host memory. Demucs moves one segment at a time to CUDA.
    std, mean = torch.std_mean(mix.mean(0))
    if std == 0:
        std = mix.std(dim=1).mean()  # Opposite-phase stereo can cancel in mono.
    if not torch.isfinite(std) or std == 0:
        raise labworker.JobError('Choose audio with a signal, not silence.')
    mix.sub_(mean).div_(std)
    segment = int(model.segment * RATE)
    total = len(range(0, mix.shape[-1], int(segment * .75)))
    with torch.inference_mode(), segment_progress(model, job, progress, total):
        tracks = apply_model(model, mix[None], device='cuda', split=True, overlap=.25, shifts=0)[0]
        tracks.mul_(std).add_(mean)
    return dict(zip(model.sources, tracks))


class Demucs(StemWorker):
    name = 'demucs'
    title = 'HTDemucs'
    weights = WEIGHTS
    stems = {s: s.title() for s in STEMS}
    kinds = [stem_kind(name, 'Demucs', stems, 'Return this stem and the remaining mix, or all four stems.')]
    kind = kinds[0]['id']
    load_model = staticmethod(load_model)
    separate = staticmethod(separate)


if __name__ == '__main__':
    labworker.main(Demucs(Path('/models')))
