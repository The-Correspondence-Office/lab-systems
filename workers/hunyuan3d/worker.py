"""Lab worker for Hunyuan3D 2.1. Keep the SDK process free of CUDA imports."""
import json
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

import labworker
from generate import DIT, MAX_PAINT_FACES

SHAPE = 'hunyuan3d.shape'
TEXTURED = 'hunyuan3d.textured'
RETEXTURE = 'hunyuan3d.retexture'
PBR = 'hunyuan3d-paintpbr-v2-1'


def number(default, low, high):
    return {'type': 'integer' if isinstance(default, int) else 'number',
            'default': default, 'minimum': low, 'maximum': high}


def kind(key, title):
    fields = ['image']
    props = {'seed': number(-1, -1, 2**32 - 1),
             'remove_background': {'type': 'boolean', 'default': True},
             'cleanup': {'type': 'boolean', 'default': key != RETEXTURE},
             'target_faces': {**number(0 if key == RETEXTURE else 40000, 0, 500000 if key == SHAPE else MAX_PAINT_FACES),
                              'description': 'Approximate triangle limit. 0 keeps all faces up to the paint limit.'}}
    if key == RETEXTURE:
        fields.append('mesh')
    else:
        props.update(steps=number(50, 1, 100), guidance=number(5.0, 0, 20),
                     octree_resolution=number(384, 128, 512))
    if key != SHAPE:
        props.update(paint_steps=number(15, 1, 50), paint_guidance=number(3.0, 1.1, 10),
                     texture_resolution=labworker.choice({'512': '512 px', '768': '768 px'}, '512',
                                                         'Resolution per diffusion view. Final maps are 2048 px.'),
                     views=number(6, 6, 9))
    return {'id': key, 'title': 'Hunyuan3D 2.1 · ' + title, 'form': 'hunyuan3d', 'output': 'mesh',
            'max_runtime_s': 3600, 'inputs': [{'field': f, 'media': [f], 'min': 1, 'max': 1} for f in fields],
            'params': {'type': 'object', 'additionalProperties': False, 'properties': props}}


def stage(job, name, work, params):
    if job.cancelled.is_set():
        raise labworker.Cancelled
    cmd = [sys.executable, str(Path(__file__).resolve().with_name('generate.py')), name, str(work), json.dumps(params)]
    with subprocess.Popen(cmd, cwd='/opt/hy3d') as proc:
        while proc.poll() is None:
            if job.cancelled.wait(0.25):
                proc.kill()
                raise labworker.Cancelled
        if proc.returncode:
            error = work / 'error.txt'
            detail = error.read_text() if error.exists() else f'exit {proc.returncode}'
            raise labworker.JobError(f'{name} failed: {detail}')


class Worker:
    name = 'hunyuan3d'
    kinds = [kind(SHAPE, 'shape'), kind(TEXTURED, 'textured'), kind(RETEXTURE, 'retexture')]

    def __init__(self, models=Path('/models')):
        self.models = models

    def available(self):
        def missing(paths):
            return next((f'Missing {p}' for p in paths if not (self.models / p).is_file()), None)
        shape = missing([f'{DIT}/model.fp16.ckpt', f'{DIT}/config.yaml'])
        paint = missing([f'{PBR}/model_index.json', f'{PBR}/unet/diffusion_pytorch_model.bin',
                         f'{PBR}/unet/config.json', f'{PBR}/unet/modules.py', f'{PBR}/unet/attn_processor.py',
                         f'{PBR}/vae/diffusion_pytorch_model.bin', f'{PBR}/image_encoder/model.safetensors',
                         f'{PBR}/text_encoder/pytorch_model.bin', 'dinov2-giant/config.json',
                         'dinov2-giant/model.safetensors', 'dinov2-giant/preprocessor_config.json',
                         'RealESRGAN_x4plus.pth'])
        return {SHAPE: shape, TEXTURED: shape or paint, RETEXTURE: paint}

    def validate(self, job):
        spec = next(k for k in self.kinds if k['id'] == job.kind)
        for entry in spec['inputs']:
            field = entry['field']
            if len(job.inputs.get(field, [])) != 1:
                raise ValueError(f'Expected one {field}')
        if len(job.inputs) != len(spec['inputs']):
            raise ValueError('Unexpected input')
        if job.kind == RETEXTURE:
            with job.inputs['mesh'][0]['path'].open('rb') as src:
                if src.read(8) != b'glTF\x02\0\0\0':
                    raise ValueError('Expected a GLB 2.0 mesh')
        if problem := self.available()[job.kind]:
            raise ValueError(problem)
        if job.params.get('remove_background', True) and not (self.models / 'u2net.onnx').is_file():
            raise ValueError('Missing u2net.onnx')

    def run(self, job, progress):
        spec = next(k for k in self.kinds if k['id'] == job.kind)
        params = {k: job.params.get(k, v['default']) for k, v in spec['params']['properties'].items()}
        if params['seed'] == -1:
            params['seed'] = secrets.randbits(32)
        params['image'] = str(job.inputs['image'][0]['path'])
        if job.kind == RETEXTURE:
            params['mesh'] = str(job.inputs['mesh'][0]['path'])
        stages = {SHAPE: ['shape'], TEXTURED: ['shape', 'paint'], RETEXTURE: ['paint']}[job.kind]
        with tempfile.TemporaryDirectory(dir=job.out_dir.parent) as tmp:
            work = Path(tmp).resolve()
            for i, name in enumerate(stages):
                progress(i, len(stages), name)
                stage(job, name, work, params)
            (work / 'mesh.glb').replace(job.out_dir / 'mesh.glb')
        progress(len(stages), len(stages), 'done')
        return ['mesh.glb'], {'seed': params['seed']}


if __name__ == '__main__':
    labworker.main(Worker())
