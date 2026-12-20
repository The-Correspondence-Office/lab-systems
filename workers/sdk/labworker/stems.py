"""Shared audio input and output for stem workers."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import labworker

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


def segment_progress(model, job, progress, total):
    step = 0

    def on_segment(module, args):
        nonlocal step
        check_cancel(job)
        progress(step, total, 'Separating stems')
        step += 1

    return model.register_forward_pre_hook(on_segment)


def stem_kind(name, title, stems, description):
    return {
        'id': name + '.separate', 'title': title + ' · separate stems', 'form': name, 'output': 'audio',
        'inputs': [{'field': 'source', 'media': ['audio', 'video'], 'min': 1, 'max': 1}],
        'max_runtime_s': 1200,
        'params': {'type': 'object', 'additionalProperties': False, 'properties': {
            'stem': labworker.choice({**stems, 'all': 'All stems'}, 'vocals', description),
        }},
    }


class StemWorker:
    def __init__(self, models):
        self.path = models / self.weights
        self.model = None

    def available(self):
        return {self.kind: None if self.path.is_file() else 'Missing: ' + self.weights}

    def validate(self, job):
        if problem := self.available()[self.kind]:
            raise ValueError(problem)
        if len(job.inputs.get('source', [])) != 1:
            raise ValueError('Choose one audio or video file.')
        if job.params.get('stem', 'vocals') not in (*self.stems, 'all'):
            raise ValueError('Unknown stem.')

    def run(self, job, progress):
        import soundfile as sf
        import torch

        check_cancel(job)
        progress(0, 1, 'Decoding audio')
        mix = decode(job)
        check_cancel(job)
        if self.model is None:
            progress(0, 1, 'Loading ' + self.title)
            self.model = self.load_model(self.path)
        tracks = self.separate(self.model, mix, job, progress)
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
