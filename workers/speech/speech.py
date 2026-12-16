"""One speech model per container. Load its weights only on the first job."""
import random
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import labworker


class Speech:
    def __init__(self, adapter, models):
        self.adapter = adapter
        self.models = models
        self.model = None
        self.name = adapter.NAME
        self.kind = self.name + '.tts'
        inputs = [{'field': 'reference', 'media': ['audio'], 'min': 0, 'max': getattr(adapter, 'MAX_REFERENCES', 1)}]
        if getattr(adapter, 'CONTINUATION', False):
            inputs.append({'field': 'continuation', 'media': ['audio'], 'min': 0, 'max': 1})
        self.kinds = [{
            'id': self.kind, 'title': 'Speech · ' + adapter.TITLE, 'form': 'speech', 'output': 'audio',
            'inputs': inputs, 'max_runtime_s': 1200,
            'params': {'type': 'object', 'additionalProperties': False, 'required': ['prompt'],
                       'properties': {
                           'prompt': {'type': 'string', 'pattern': r'\S', 'maxLength': adapter.MAX_CHARS},
                           **adapter.PROPERTIES,
                           'format': labworker.choice({'mp3': 'MP3', 'wav': 'WAV'}, 'mp3'),
                           'seed': {'type': 'integer', 'minimum': -1, 'maximum': 2**31-1, 'default': -1},
                       }},
        }]

    def available(self):
        missing = [str(f) for f in self.adapter.FILES if not (self.models / f).exists()]
        return {self.kind: 'Missing: ' + ', '.join(missing) if missing else None}

    def validate(self, job):
        problem = self.available()[self.kind]
        if problem:
            raise ValueError(problem)
        if not job.params['prompt'].strip():
            raise ValueError('Enter text to speak.')
        if job.inputs.get('continuation') and not job.params.get('reference_text', '').strip():
            raise ValueError('Enter the transcript of the continuation clip.')
        if job.params.get('reference_text') and not (job.inputs.get('reference') or job.inputs.get('continuation')):
            raise ValueError('A transcript needs a reference recording.')

    def run(self, job, progress):
        import numpy as np
        import soundfile as sf
        import torch

        p = job.params
        with TemporaryDirectory(dir=job.out_dir) as temp:
            clips = []
            prefix = job.inputs.get('continuation', [])
            for i, entry in enumerate(job.inputs.get('reference', []) + prefix):
                reference = Path(temp) / f'reference-{i}.wav'
                clips.append(reference)
                source = entry['path']
                subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', source, '-t', '31',
                                '-vn', '-ac', '1', '-ar', '24000', reference], check=True, timeout=45)
                if sf.info(reference).duration > 30:
                    raise labworker.JobError('Choose a reference recording of 30 seconds or less.')
            if self.model is None:
                progress(0, 2, 'Loading voice model')
                self.model = self.adapter.load(self.models)
            if job.cancelled.is_set():
                raise labworker.Cancelled()
            progress(1, 2, 'Generating speech')
            random.seed(p['seed'])
            np.random.seed(p['seed'])
            torch.manual_seed(p['seed'])
            try:
                extra = {'continuation': clips.pop()} if prefix else {}
                reference = clips if hasattr(self.adapter, 'MAX_REFERENCES') else next(iter(clips), None)
                waveform, rate = self.adapter.synthesize(self.model, p, reference, **extra)
            except ValueError as exc:
                raise labworker.JobError(str(exc)) from None
            if job.cancelled.is_set():
                raise labworker.Cancelled()
            if not len(waveform) or not np.isfinite(waveform).all():
                raise labworker.JobError('The model returned invalid audio.')
            filename = 'speech.' + p['format']
            settings = {'bitrate_mode': 'CONSTANT', 'compression_level': 0} if p['format'] == 'mp3' else {}
            sf.write(job.out_dir / filename, waveform, rate, **settings)
        return [filename], {'seed': p['seed']}


if __name__ == '__main__':
    import adapter
    labworker.main(Speech(adapter, Path('/models')))
