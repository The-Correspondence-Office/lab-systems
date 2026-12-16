"""Offline HTDemucs stem separation."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import labworker

WEIGHTS = '955717e8-8726e21a.th'
STEMS = ('vocals', 'drums', 'bass', 'other')
RATE = 44100
MAX_SECONDS = 1200


def check_cancel(job):
    if job.cancelled.is_set():
        raise labworker.Cancelled()


def decode(job):
    import soundfile as sf
    import torch

    with TemporaryDirectory(dir=job.out_dir) as temp:
        path = Path(temp) / 'source.wav'
        try:
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', job.inputs['source'][0]['path'],
                            '-map', '0:a:0', '-t', str(MAX_SECONDS + 1), '-ac', '2', '-ar', str(RATE),
                            '-c:a', 'pcm_f32le', path], check=True, timeout=120)
            if sf.info(path).frames > MAX_SECONDS * RATE:
                raise labworker.JobError('Choose a track of 20 minutes or less.')
            audio, _ = sf.read(path, dtype='float32')
        except (subprocess.SubprocessError, sf.LibsndfileError):
            raise labworker.JobError('Cannot decode the first audio track.') from None
    if len(audio) < 2:
        raise labworker.JobError('The audio track is empty.')
    return torch.from_numpy(audio.T)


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
    step = 0

    def on_segment(module, args):
        nonlocal step
        check_cancel(job)
        progress(step, total, 'Separating stems')
        step += 1

    with torch.inference_mode(), model.register_forward_pre_hook(on_segment):
        tracks = apply_model(model, mix[None], device='cuda', split=True, overlap=.25, shifts=0)[0]
        tracks.mul_(std).add_(mean)
    return dict(zip(model.sources, tracks))


class Demucs:
    name = 'demucs'
    kind = 'demucs.separate'
    kinds = [{
        'id': kind, 'title': 'Demucs · separate stems', 'form': 'demucs', 'output': 'audio',
        'inputs': [{'field': 'source', 'media': ['audio', 'video'], 'min': 1, 'max': 1}],
        'max_runtime_s': 1200,
        'params': {'type': 'object', 'additionalProperties': False, 'properties': {
            'stem': labworker.choice({**{s: s.title() for s in STEMS}, 'all': 'All stems'}, 'vocals',
                                     'Return this stem and the remaining mix, or all four stems.'),
        }},
    }]

    def __init__(self, models):
        self.path = models / WEIGHTS
        self.model = None

    def available(self):
        return {self.kind: None if self.path.is_file() else 'Missing: ' + WEIGHTS}

    def validate(self, job):
        if problem := self.available()[self.kind]:
            raise ValueError(problem)
        if len(job.inputs.get('source', [])) != 1:
            raise ValueError('Choose one audio or video file.')
        if job.params.get('stem', 'vocals') not in (*STEMS, 'all'):
            raise ValueError('Unknown stem.')

    def run(self, job, progress):
        import soundfile as sf
        import torch

        check_cancel(job)
        progress(0, 1, 'Decoding audio')
        mix = decode(job)
        check_cancel(job)
        if self.model is None:
            progress(0, 1, 'Loading HTDemucs')
            self.model = load_model(self.path)
        tracks = separate(self.model, mix, job, progress)
        check_cancel(job)
        stem = job.params.get('stem', 'vocals')
        if stem != 'all':
            selected = tracks.pop(stem)
            tracks = {stem: selected, 'no_' + stem: sum(tracks.values())}
        names = []
        for name, track in tracks.items():
            check_cancel(job)
            progress(len(names), len(tracks), 'Writing WAV files')
            if not torch.isfinite(track).all():
                raise labworker.JobError('The model returned invalid audio.')
            filename = name + '.wav'
            sf.write(job.out_dir / filename, track.T.numpy(), RATE, subtype='FLOAT')
            names.append(filename)
        return names, {'stem': stem}


if __name__ == '__main__':
    labworker.main(Demucs(Path('/models')))
