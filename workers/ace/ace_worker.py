"""Run one local ACE Music v1 Flash session per job."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import labworker


REFERENCE = {'field': 'reference', 'media': ['audio'], 'min': 0, 'max': 1}
MELODY = {'type': 'boolean', 'default': False,
          'description': 'Extract the melody without chords. SheetSage2 is for non-commercial use.'}


class AceWorker:
    name = 'ace'
    kinds = [{
        'id': 'ace.t2m', 'title': 'ACE Music v1 Flash', 'form': 'ace',
        'output': 'audio', 'inputs': [REFERENCE], 'max_runtime_s': 1800,
        'params': {'type': 'object', 'additionalProperties': False, 'required': ['prompt'],
                   'properties': {
                       # Leave room for the caption and lyric headers within 4096 characters.
                       'prompt': {'type': 'string', 'pattern': r'\S', 'maxLength': 1024},
                       'lyrics': {'type': 'string', 'maxLength': 3040, 'default': ''},
                       'duration': {'type': 'integer', 'minimum': 1, 'maximum': 600, 'default': 60},
                       'melody_only': MELODY,
                       'abc': {'type': 'boolean', 'default': False,
                               'description': 'Write an ABC score before generating music.'},
                       'score': {'type': 'string', 'default': '', 'maxLength': 32768,
                                 'description': 'Supply ABC notation instead. Include K: and a complete bar.'},
                       'format': labworker.choice({'mp3': 'MP3', 'wav': 'WAV'}, 'mp3'),
                       'seed': {'type': 'integer', 'minimum': -1, 'maximum': 2**31 - 1, 'default': -1},
                   }},
    }, {
        'id': 'ace.transcribe', 'title': 'Transcribe song to ABC', 'form': 'ace',
        'output': 'score', 'inputs': [dict(REFERENCE, min=1)], 'max_runtime_s': 900,
        'params': {'type': 'object', 'additionalProperties': False, 'properties': {'melody_only': MELODY}},
    }]

    def __init__(self, models: Path):
        self.models = models
        self.pipeline = None

    def available(self):
        files = ('lm-int4/model.safetensors', 'lm-int4/loop/weights.safetensors', 'lm-int4/tokenizer.json',
                 'drafter/model.safetensors', 'dit/weights.safetensors', 'dit/tokenizer/tokenizer.json',
                 'decoder/weights.safetensors')
        files += tuple(f'{folder}/config.json' for folder in ('lm-int4', 'lm-int4/loop', 'drafter', 'dit', 'decoder'))
        missing = [file for file in files if not (self.models / file).is_file()]
        ready = all((self.models / folder / file).is_file()
                    for folder in ('SheetSage2', 'MERT-v2-FullSong')
                    for file in ('model.safetensors', 'config.json'))
        return {'ace.t2m': 'Missing ACE files: ' + ', '.join(missing) if missing else None,
                'ace.transcribe': None if ready else 'Install SheetSage2 and MERT-v2-FullSong.'}

    def validate(self, job):
        status = self.available()
        problem = status[job.kind] or (status['ace.transcribe'] if job.inputs.get('reference') else None)
        if problem:
            raise ValueError(problem)
        if job.kind == 'ace.transcribe':
            return
        if job.inputs.get('reference') and job.params.get('score'):
            raise ValueError('Supply a reference song or a score, not both.')
        if any('\0' in job.params[key] for key in ('prompt', 'lyrics')):
            raise ValueError('Remove null characters from the prompt and lyrics.')

        if job.params.get('score'):
            from acemusic.options import validate_options
            try:
                options = validate_options(dict(caption=job.params['prompt'], score=job.params['score']))
            except (ArithmeticError, ValueError):
                raise ValueError('Use a valid ABC score with a K: header and at least one complete bar.') from None
            if options.get('score') != job.params['score'].strip():
                raise ValueError('End the ABC score with a complete bar.')

    def close(self):
        if self.pipeline is not None:
            self.pipeline.close()
            self.pipeline = None
            self.logs.cleanup()

    def run(self, job, progress):
        # Lab runs one job at a time. Only the models survive between jobs.
        fmt = job.params.get('format', 'mp3')
        output = job.out_dir / ('music.mp3' if fmt == 'mp3' else 'music.wav')
        with TemporaryDirectory(dir=job.out_dir) as temp:
            if job.inputs.get('reference'):
                progress(0, 1, 'Transcribing reference song')
                score = transcribe(self.models, Path(temp), job)
                if job.kind == 'ace.transcribe':
                    return [], {'score': score}
                job.params['score'] = score
            if self.pipeline is None:
                progress(0, 1, 'Loading ACE Music')
                self.logs = TemporaryDirectory()
                self.pipeline = load_pipeline(self.models, Path(self.logs.name))
            else:
                progress(0, 1, 'Generating music')
            try:
                score = render(self.pipeline, Path(temp), job, output, progress)
            except labworker.Cancelled:
                raise
            except Exception:
                self.close()
                raise
        meta = {'seed': job.params['seed']}
        if score:
            meta['score'] = score
        return [output.name], meta


def transcribe(models, temp, job):
    source = job.inputs['reference'][0]['path']
    result = temp / 'result.json'
    command = ['/opt/sheet/bin/python', '/opt/ace/acemusic/cover/sheetsage2_runner.py',
               '--root', models, '--audio', source, '--out', temp / 'score', '--result', result]
    if job.params.get('melody_only'):
        command.append('--melody-only')
    with subprocess.Popen(command, stdout=subprocess.DEVNULL) as proc:
        while proc.poll() is None:
            if job.cancelled.wait(0.25):
                proc.kill()
                raise labworker.Cancelled()
        if proc.returncode:
            raise labworker.JobError('SheetSage2 could not transcribe this recording.')
    data = json.loads(result.read_text())
    score = data['abc'].strip()
    if data.get('abc_error') or not score:
        raise labworker.JobError('SheetSage2 found no playable score.')
    return score


def load_pipeline(models, logs):
    from acemusic.backend import add_model_arguments, worker_commands
    from acemusic.pipeline import Pipeline

    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args(['--models', str(models), '--drafter', str(models / 'drafter'),
                              '--backend', 'pytorch', '--lm-backend', 'vllm', '--bits', '4'])
    return Pipeline(worker_commands(args), logs, quiet=True)


def render(pipeline, temp, job, output, progress):
    from acemusic.audio_output import committed_pcm, write_audio
    from acemusic.options import validate_options
    from acemusic.session import Session
    from acemusic.timeline import SAMPLE_RATE

    p = job.params
    options = validate_options(dict(caption=p['prompt'], lyrics=p['lyrics'], seed=p['seed'],
                                    duration=p['duration'], abc=p.get('abc', False), score=p.get('score'),
                                    fixed_window=True,
                                    sampler='ab3', steps=15))
    session = Session(temp, options)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(pipeline.run, session)
        seconds = 0
        while not future.done():
            if job.cancelled.wait(0.25):
                session.request_cancel()
                raise labworker.Cancelled()
            rendered = session.timeline.committed // SAMPLE_RATE
            if rendered > seconds:
                seconds = rendered
                progress(min(seconds, p['duration']), p['duration'], 'Generating music')
        future.result()
    if session.status != 'complete' or not session.timeline.committed:
        raise labworker.JobError('ACE Music could not complete the song.')
    progress(0, 1, 'Encoding ' + output.suffix[1:].upper())
    write_audio(committed_pcm(session.pcm), output, output.suffix[1:])
    if job.cancelled.is_set():
        raise labworker.Cancelled()
    return (session.state.get('abc') or '').strip()


if __name__ == '__main__':
    worker = AceWorker(Path('/models'))
    try:
        labworker.main(worker)
    finally:
        worker.close()
