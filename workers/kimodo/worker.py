"""Kimodo SDK entry point. Only the job process imports CUDA."""
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import labworker
import motion

KIND = 'kimodo.motion'
MODELS = Path('/models')
PROPS = {
    'prompt': dict(type='string', minLength=1, maxLength=300, description='Describe one movement in English.'),
    'duration': dict(type='number', minimum=1, maximum=10, default=5, description='Seconds at 30 fps.'),
    'steps': dict(type='integer', minimum=10, maximum=200, default=100, description='Denoising steps.'),
    'seed': dict(type='integer', minimum=0, maximum=2147483647, default=42),
    'path': dict(type='string', default='[]', maxLength=16000, description='JSON: [[frame,x,z], ...] in metres.'),
    'poses': dict(type='string', default='[]', maxLength=96000,
                  description='JSON: [[frame,[x,y,z],30 local axis-angle vectors], ...].'),
}


def missing(root):
    files = ['Qwen3-8B/config.json', 'Qwen3-8B/tokenizer.json', 'Qwen3-8B/tokenizer_config.json',
             'Qwen3-8B/model.safetensors.index.json', 'projection/qwen3_8b_projection.pt',
             *(f'Qwen3-8B/model-{i:05}-of-00005.safetensors' for i in range(1, 6)),
             f'{motion.MODEL}/config.yaml', f'{motion.MODEL}/model.safetensors',
             *(f'{motion.MODEL}/stats/motion/{part}/{stat}.npy' for part in ['body', 'local_root', 'global_root']
               for stat in ['mean', 'std'])]
    for name in files:
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            return f'Missing {path}. Run kimodo/download.sh.'


def vector(values, size, bound):
    if not isinstance(values, list) or len(values) != size or not all(
            type(v) in (int, float) and -bound <= v <= bound for v in values):
        raise ValueError(f'Expected {size} coordinates between {-bound} and {bound}')
    return list(map(float, values))


def control(text, frames, pose):
    try:
        rows = json.loads(text or '[]')
    except (ValueError, RecursionError):
        raise ValueError('Expected JSON keyframes') from None
    if not isinstance(rows, list) or len(rows) > (32 if pose else frames):
        raise ValueError('Expected a list of up to 32 poses or one waypoint per frame')
    indices = []
    data = dict(root_positions=[], local_joints_rot=[]) if pose else dict(smooth_root_2d=[])
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError('Expected [frame, root, rotations] or [frame, x, z]')
        frame, a, b = row
        if type(frame) is not int or not 0 <= frame < frames or (indices and frame <= indices[-1]):
            raise ValueError(f'Use increasing frame numbers from 0 to {frames - 1}')
        indices.append(frame)
        if pose:
            if not isinstance(b, list) or len(b) != 30:
                raise ValueError('Expected 30 SOMA joint rotations')
            data['root_positions'].append(vector(a, 3, 50))
            data['local_joints_rot'].append([vector(rot, 3, 6.284) for rot in b])
        else:
            data['smooth_root_2d'].append(vector([a, b], 2, 50))
    return dict(frame_indices=indices, **data)


def options(job):
    if job.inputs or job.params.keys() - PROPS.keys():
        raise ValueError('Unexpected Kimodo inputs or parameters')
    p = {}
    for name, spec in PROPS.items():
        value = job.params.get(name, spec.get('default'))
        if spec['type'] == 'string':
            if not isinstance(value, str) or len(value) > spec['maxLength']:
                raise ValueError(f'Invalid {name}')
            value = value.strip()
            if len(value) < spec.get('minLength', 0):
                raise ValueError(f'Expected a nonempty {name}')
        elif type(value) not in (int, float) or not spec['minimum'] <= value <= spec['maximum']:
            raise ValueError(f'Invalid {name}')
        elif spec['type'] == 'integer':
            if value != int(value):
                raise ValueError(f'Expected integer {name}')
            value = int(value)
        p[name] = value
    p['frames'] = round(p.pop('duration') * motion.FPS)
    for key in ['path', 'poses']:
        p[key] = control(p[key], p['frames'], key == 'poses')
    if set(p['path']['frame_indices']).intersection(p['poses']['frame_indices']):
        raise ValueError('A pose already sets the path at that frame')
    return p


class Worker:
    name = 'kimodo'
    kinds = [dict(id=KIND, title='Kimodo · Text to motion', form='kimodo', inputs=[], output='scene',
                  max_runtime_s=900, params=dict(type='object', properties=PROPS, required=['prompt'],
                                                 additionalProperties=False))]

    def available(self):
        return {KIND: missing(MODELS)}

    def validate(self, job):
        options(job)

    def run(self, job, progress):
        if job.cancelled.is_set():
            raise labworker.Cancelled
        reason = missing(MODELS)
        if reason:
            raise labworker.JobError(reason)
        with tempfile.TemporaryDirectory(dir=job.out_dir.parent) as tmp:
            work = Path(tmp).resolve()
            (work / 'params.json').write_text(json.dumps(options(job)))
            progress(0, 3, 'Load Qwen3 and Kimodo')
            cmd = [sys.executable, str(Path(motion.__file__).resolve()), str(work)]
            with subprocess.Popen(cmd, start_new_session=True) as proc:
                stage = 0
                while proc.poll() is None:
                    if job.cancelled.wait(0.25):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        raise labworker.Cancelled
                    if stage == 0 and (work / 'sample').exists():
                        stage = 1
                        progress(1, 3, 'Generate motion')
                    if stage == 1 and (work / 'export').exists():
                        stage = 2
                        progress(2, 3, 'Export skeleton')
                if proc.returncode:
                    error = work / 'error.txt'
                    raise labworker.JobError(error.read_text() if error.exists() else f'Kimodo exited {proc.returncode}')
            with ZipFile(work / 'scene.zip') as archive:
                meta = json.loads(archive.read('scene.json'))
            (work / 'scene.zip').replace(job.out_dir / 'scene.zip')
            progress(3, 3, 'Done')
            return ['scene.zip'], meta


if __name__ == '__main__':
    labworker.main(Worker())
