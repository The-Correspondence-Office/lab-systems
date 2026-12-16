"""SDK entry point. Keep CUDA and all of its child processes in one job group."""
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import labworker
import run

VIEWS = 'fdanyone.views'
RECONSTRUCT = 'fdanyone.reconstruct'


def number(default, low, high, description):
    return {'type': 'integer' if isinstance(default, int) else 'number', 'default': default,
            'minimum': low, 'maximum': high, 'description': description}


def kind(name, title, inputs, props):
    return {'id': name, 'title': '4DAnyone · ' + title, 'form': 'fdanyone', 'output': 'scene',
            'max_runtime_s': 86400, 'inputs': inputs,
            'params': {'type': 'object', 'additionalProperties': False, 'properties': {
                **props, 'seed': number(42, 0, 2147483647, 'Random seed.')}}}


views = kind(VIEWS, 'generate views', [
    {'field': 'video', 'media': ['video'], 'min': 1, 'max': 1},
    {'field': 'references', 'media': ['video'], 'min': 0, 'max': 4},
], {
    'model': labworker.choice({'turbo': 'Turbo', 'base': 'Base'}, 'turbo'),
    'views_per_layer': number(24, 4, run.MAX_VIEWS, 'Total views must be a multiple of 6, up to 72.'),
    'layer_pitches': {'type': 'string', 'default': '15',
                      'description': 'Comma-separated camera elevations from -15 to 45 degrees.'},
    'start_yaw': number(0, -180, 180, 'First camera angle in degrees. 0 faces the subject.'),
    'yaw_span': number(360, 1, 360, 'Arc in degrees. The last angle is excluded.'),
    'start_time': number(0.0, 0, 86400, 'Start in seconds. Use synchronized clips with 121 usable frames.'),
    'target_fps': number(0.0, 0, 120, 'Frames per second. 0 selects the rate automatically.'),
    'enable_rcp': {'type': 'boolean', 'default': True, 'description': 'Generate proposals without references.'},
    'enable_tcr': {'type': 'boolean', 'default': True, 'description': 'Rotate view groups during denoising.'},
})
reconstruct = kind(RECONSTRUCT, 'reconstruct', [
    {'field': 'views', 'source_kind': VIEWS, 'media': ['scene'], 'min': 1, 'max': 1},
], {
    'steps': number(100000, 1, 300000, 'Training steps.'),
    'batch_size': number(4, 1, 16, 'Images per training step. Reduce to save GPU memory.'),
    'image_scale': dict(number(1.0, 0.25, 1, 'Scale training images in steps of 0.25.'), multipleOf=0.25),
    'voxel_size': number(0.025, 0.015, 0.1, 'Initial voxel size in scene units.'),
    'perceptual_weight': number(0.5, 0, 2, 'VGG loss weight. Set to 0 to disable.'),
    'perceptual_start_step': number(75000, 0, 300000, 'First step with VGG loss.'),
})


CAPTURE = 'gvhmr.capture'
capture = dict(id=CAPTURE, title='GVHMR · motion capture', form='gvhmr', output='scene',
               max_runtime_s=1800, inputs=views['inputs'][:1],
               params=dict(type='object', additionalProperties=False, properties={
                   k: views['params']['properties'][k] for k in ('start_time', 'target_fps')}))
specs = {k['id']: k for k in (views, reconstruct, capture)}


def options(job):
    schema = specs[job.kind]['params']['properties']
    if job.params.keys() - schema.keys():
        raise ValueError('Unknown 4DAnyone setting')
    params = {}
    for key, spec in schema.items():
        value = job.params.get(key, spec['default'])
        if 'minimum' in spec:
            if type(value) not in (int, float) or not spec['minimum'] <= value <= spec['maximum']:
                raise ValueError(f'Invalid {key}')
            if spec['type'] == 'integer':
                if int(value) != value:
                    raise ValueError(f'Expected an integer for {key}')
                value = int(value)
        elif type(value) is not type(spec['default']):
            raise ValueError(f'Invalid {key}')
        elif 'oneOf' in spec and value not in [item['const'] for item in spec['oneOf']]:
            raise ValueError(f'Invalid {key}')
        params[key] = value
    if job.kind == VIEWS:
        pitches = [int(p) for p in params['layer_pitches'].split(',')]
        if len(set(pitches)) != len(pitches) or not all(-15 <= p <= 45 for p in pitches):
            raise ValueError('Use distinct pitches between -15 and 45')
        count = len(pitches) * params['views_per_layer']
        if count % 6 or count > run.MAX_VIEWS:
            raise ValueError('Use a multiple of 6 views, up to 72')
        params.update(layer_pitches=pitches, enable_turbo=params.pop('model') == 'turbo',
                      target_fps=params['target_fps'] or 'auto')
    elif job.kind == RECONSTRUCT and params['image_scale'] % 0.25:
        raise ValueError('Use image_scale in steps of 0.25')
    return params


def training_progress(work, steps):
    log = work / 'reconstruction/train.jsonl'
    if log.exists():
        lines = log.read_text().splitlines()
        if lines:
            try:
                return json.loads(lines[-1])['step'], steps, 'Train 4D scene'
            except json.JSONDecodeError:  # Upstream is appending a record.
                pass
    masks = sum(1 for _ in (work / 'reconstruction').glob('*/fmasks/*/*.png'))
    return 0, steps, f'Prepare views ({masks} masks)'


class Worker:
    name = 'fdanyone'
    kinds = list(specs.values())

    def available(self):
        return {k['id']: run.missing(k['id']) for k in self.kinds}

    def validate(self, job):
        slots = specs[job.kind]['inputs']
        if job.inputs.keys() - {s['field'] for s in slots}:
            raise ValueError('Unexpected input field')
        for slot in slots:
            if not slot['min'] <= len(job.inputs.get(slot['field'], [])) <= slot['max']:
                raise ValueError(f"Expected {slot['min']} to {slot['max']} inputs for {slot['field']}")
        options(job)

    def run(self, job, progress):
        generate = job.kind != RECONSTRUCT
        paths = [str(entry['path']) for name in (['video', 'references'] if generate else ['views'])
                 for entry in job.inputs.get(name, [])]
        with tempfile.TemporaryDirectory(dir=job.out_dir.parent) as tmp:
            work = Path(tmp).resolve()
            params = options(job)
            cmd = [sys.executable, str(Path(run.__file__).resolve()), str(work), job.kind,
                   json.dumps(params), *paths]
            progress(0, 2, specs[job.kind]['title'])
            exporting = False
            polls = 0
            with subprocess.Popen(cmd, cwd=run.ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                                  env=dict(os.environ, LAB_VIEW_PROGRESS=str(work / 'stage'),
                                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')) as proc:
                while proc.poll() is None:
                    if job.cancelled.wait(0.25):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        raise labworker.Cancelled
                    polls += 1
                    if generate and not exporting and (work / 'stage').exists():
                        progress(0, 2, (work / 'stage').read_text())
                    if not generate and not exporting and polls % 20 == 0:
                        progress(*training_progress(work, params['steps']))
                    if not exporting and (work / 'export').exists():
                        exporting = True
                        progress(1, 2, 'Export scene')
                if proc.returncode:
                    error = work / 'error.txt'
                    raise labworker.JobError(error.read_text() if error.exists() else f'4DAnyone exited {proc.returncode}')
            meta = json.loads((work / 'meta.json').read_text())
            (work / 'scene.zip').replace(job.out_dir / 'scene.zip')
            progress(2, 2, 'Done')
            return ['scene.zip'], meta


if __name__ == '__main__':
    labworker.main(Worker())
