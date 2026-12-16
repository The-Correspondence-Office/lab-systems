"""Lab SDK entry point. Only the UniRig child processes load CUDA and Blender."""
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import labworker
from glb import read

RIG = 'unirig.rig'
HUMAN = 'rigging.humanoid'
RETARGET = 'rigging.retarget'
KIMODO = 'rigging.kimodo'
MOTION = {RETARGET: 'gvhmr.capture', KIMODO: 'kimodo.motion'}
CHECKPOINTS = {'skeleton/articulation-xl_quantization_256/model.ckpt': 1439617174,
               'skin/articulation-xl/model.ckpt': 4375464854}


def kind(key, title, properties):
    inputs = [{'field': 'mesh', 'media': ['mesh'], 'min': 1, 'max': 1}]
    if key in MOTION:
        inputs.append({'field': 'motion', 'media': ['scene'], 'source_kind': MOTION[key], 'min': 1, 'max': 1})
    return {'id': key, 'title': title, 'form': 'unirig' if key == RIG else 'rigging', 'output': 'mesh', 'inputs': inputs,
            'max_runtime_s': 1800, 'params': {'type': 'object', 'properties': properties, 'additionalProperties': False}}


def stage(job, work, name, args, output):
    if job.cancelled.is_set():
        raise labworker.Cancelled
    with subprocess.Popen([sys.executable, *args], cwd=work, start_new_session=True) as proc:
        while proc.poll() is None:
            if job.cancelled.wait(.25):
                os.killpg(proc.pid, signal.SIGKILL)
                raise labworker.Cancelled
        if proc.returncode or not (work / output).is_file():
            raise labworker.JobError(f'{name} failed (exit {proc.returncode}, expected {output})')


def rig(job, work, progress, models):
    seed = job.params.get('seed', 12345)
    # UniRig builds intermediate paths from the input stem. Use job-local relative names.
    (work / 'configs').symlink_to('/opt/unirig/configs')
    (work / 'experiments').symlink_to(models.resolve())
    (work / 'input.glb').symlink_to(job.inputs['mesh'][0]['path'].resolve())
    for i, (name, source, dest, config) in enumerate([
            ('Skeleton', 'input.glb', 'bones.fbx', 'skeleton_articulationxl_ar_256'),
            ('Skin weights', 'bones.fbx', 'skin.fbx', 'unirig_skin')]):
        progress(i*2, 5, 'Extract ' + source)
        stage(job, work, 'Extract ' + source, [
            '-m', 'src.data.extract', '--config=configs/data/quick_inference.yaml', '--num_runs=1',
            '--id=0', '--time=job', '--force_override=true', '--require_suffix=glb,fbx',
            '--faces_target_count=50000', '--output_dir=tmp', '--input', source],
            f'tmp/{Path(source).stem}/raw_data.npz')
        progress(i*2+1, 5, name)
        stage(job, work, name, ['/opt/unirig/run.py', '--task', f'configs/task/quick_inference_{config}.yaml',
                               '--seed', str(seed), '--input', source, '--output', dest,
                               '--npz_dir=tmp', '--data_name=raw_data.npz'], dest)
    progress(4, 5, 'Transfer weights to original mesh')
    stage(job, work, 'Transfer', ['-m', 'src.inference.merge', '--require_suffix=glb,fbx', '--num_runs=1',
                                '--id=0', '--source=skin.fbx', '--target=input.glb', '--output=rig.glb'], 'rig.glb')
    return {'seed': seed}


class Worker:
    name = 'rigging'
    motion_params = {
        'joint_map': {'type': 'string', 'default': '{}', 'description': 'JSON object: body name to skin joint name.'},
        'yaw': {'type': 'number', 'default': 0., 'minimum': -180, 'maximum': 180,
                'description': 'Turn the motion around the vertical axis in degrees. Use 180 for a back view.'},
        'travel_scale': {'type': 'number', 'default': 1., 'minimum': 0, 'maximum': 100,
                         'description': 'Root travel multiplier. Zero keeps the hips in place.'}}
    kinds = [kind(RIG, 'UniRig · skeleton and skin', {
        'seed': {'type': 'integer', 'default': 12345, 'minimum': 0, 'maximum': 2**32-1}}),
        kind(HUMAN, 'Rigging · fit humanoid skeleton', {}),
        kind(RETARGET, 'Rigging · apply GVHMR motion', motion_params),
        kind(KIMODO, 'Rigging · apply Kimodo motion', motion_params)]

    def __init__(self, models=Path('/models')):
        self.models = models
        if os.getenv('RIGGING_CPU_ONLY'):
            self.kinds = [k for k in self.kinds if k['id'] != RIG]

    def available(self):
        problem = next((f'Missing or incomplete {p}' for p, size in CHECKPOINTS.items()
                        if not (self.models / p).is_file() or (self.models / p).stat().st_size != size), None)
        return {k['id']: problem if k['id'] == RIG else None for k in self.kinds}

    def validate(self, job):
        spec = next(k for k in self.kinds if k['id'] == job.kind)
        if {k: len(v) for k, v in job.inputs.items()} != {i['field']: 1 for i in spec['inputs']}:
            raise ValueError('Expected one mesh' + (' and one motion scene' if job.kind in MOTION else ''))
        if job.params.keys() - spec['params']['properties'].keys():
            raise ValueError('Unexpected parameter')
        seed = job.params.get('seed', 12345)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Invalid seed')
        scale = job.params.get('travel_scale', 1.)
        if type(scale) not in (float, int) or not 0 <= scale <= 100:
            raise ValueError('Invalid travel_scale')
        raw = job.params.get('joint_map', '{}')
        mapping = json.loads(raw) if isinstance(raw, str) else None
        if not isinstance(mapping, dict) or not all(isinstance(n, str) for n in mapping.values()):
            raise ValueError('Expected a JSON object of joint names in joint_map')
        read(job.inputs['mesh'][0]['path'], rigged=job.kind in MOTION, metadata_only=True)
        if problem := self.available()[job.kind]:
            raise ValueError(problem)

    def run(self, job, progress):
        def check():
            if job.cancelled.is_set():
                raise labworker.Cancelled
        check()
        with tempfile.TemporaryDirectory(dir=job.out_dir.parent) as tmp:
            work = Path(tmp)
            try:
                if job.kind == RIG:
                    meta = rig(job, work, progress, self.models)
                    total, filename = 5, 'rig.glb'
                elif job.kind == HUMAN:
                    import humanoid
                    total, filename = 1, 'rig.glb'
                    progress(0, total, 'Fit humanoid skeleton')
                    meta = humanoid.rig(job.inputs['mesh'][0]['path'], work / filename)
                else:
                    from retarget import animate
                    total, filename = 1, 'animated.glb'
                    progress(0, total, 'Apply motion')
                    meta = animate(job.inputs['mesh'][0]['path'], job.inputs['motion'][0]['path'], work / filename,
                                   json.loads(job.params.get('joint_map', '{}')), job.params.get('travel_scale', 1.), check,
                                   job.params.get('yaw', 0.))
                check()
                doc, _ = read(work / filename, rigged=True, metadata_only=True)
            except ValueError as exc:
                raise labworker.JobError(str(exc)) from exc
            joints = doc['skins'][0]['joints']
            meta.update(joints=len(joints), joint_names=[doc['nodes'][i].get('name', '') for i in joints])
            (work / filename).replace(job.out_dir / filename)
        progress(total, total, 'Done')
        return [filename], meta


if __name__ == '__main__':
    labworker.main(Worker())
