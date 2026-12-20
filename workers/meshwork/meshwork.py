"""CPU mesh tools. Each variant starts from the input GLB in a fresh process."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import labworker

ENGINE = Path(__file__).resolve().with_name('mesh.mjs')


def number(default, low, high, description):
    return {'type': 'integer' if isinstance(default, int) else 'number', 'default': default,
            'minimum': low, 'maximum': high, 'description': description}


MAPS = ('basecolor', 'normal', 'roughness', 'ao')
MATERIAL_INDEX = number(-1, -1, 65535, 'Zero-based material index. -1 edits all.')


def kind(task, title, **props):
    inputs = [{'field': 'mesh', 'media': ['mesh'], 'min': 1, 'max': 1}]
    if task == 'texture':
        inputs.extend({'field': name, 'media': ['image'], 'min': int(name == 'basecolor'), 'max': 1}
                      for name in MAPS)
    return {'id': 'meshwork.' + task, 'title': 'Mesh tools · ' + title, 'form': 'meshwork',
            'inputs': inputs,
            'output': 'mesh', 'max_runtime_s': 1800,
            'params': {'type': 'object', 'additionalProperties': False, 'properties': props}}


REDUCTION = dict(ratio=number(.5, .01, .99, 'Fraction of triangles to keep per step.'),
                 error=number(.05, 0, 1, 'Maximum relative geometry error.'),
                 lock_border={'type': 'boolean', 'default': False, 'description': 'Keep open edges fixed.'})


def process(job, output, params):
    cmd = ['node', str(ENGINE), str(job.inputs['mesh'][0]['path']), str(output), job.kind, json.dumps(params)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        while True:
            try:
                result, err = proc.communicate(timeout=.25)
                break
            except subprocess.TimeoutExpired:
                if job.cancelled.is_set():
                    proc.kill()
                    raise labworker.Cancelled
        if proc.returncode:
            raise labworker.JobError(err.strip()[-500:] or f'Mesh process exited {proc.returncode}')
        return json.loads(result)


class Worker:
    name = 'meshwork'
    kinds = [kind('inspect', 'inspect geometry and UVs'),
             kind('reduce', 'reduce triangles', **REDUCTION,
                  target_faces=number(0, 0, 10000000, 'Approximate triangle budget. Zero uses ratio.')),
             kind('lod', 'generate LODs', **REDUCTION, levels=number(3, 1, 5, 'Number of reduced copies.')),
             kind('texture', 'apply Tatami maps', material_index=MATERIAL_INDEX),
             kind('material', 'adjust materials',
                  material_index=MATERIAL_INDEX,
                  metallic=number(-1., -1, 1, 'Metallic factor (0 to 1). Negative values keep the original.'),
                  roughness=number(-1., -1, 1, 'Roughness factor (0 to 1). Negative values keep the original.'),
                  sides=labworker.choice({'keep': 'Keep', 'single': 'Single-sided', 'double': 'Double-sided'}, 'keep'))]
    specs = {k['id']: k['params']['properties'] for k in kinds}

    def available(self):
        reason = None
        if not shutil.which('node') or not (ENGINE.parent / 'node_modules/meshoptimizer').is_dir():
            reason = 'Install Node.js 24 and run npm ci in meshwork'
        return dict.fromkeys(self.specs, reason)

    def validate(self, job):
        fields = next(k['inputs'] for k in self.kinds if k['id'] == job.kind)
        if set(job.inputs) - {f['field'] for f in fields}:
            raise ValueError('Unexpected input field')
        for field in fields:
            name = field['field']
            if not field['min'] <= len(job.inputs.get(name, [])) <= field['max']:
                raise ValueError(f'Invalid input count for {name}')
        with job.inputs['mesh'][0]['path'].open('rb') as src:
            if src.read(8) != b'glTF\x02\0\0\0':
                raise ValueError('Expected a GLB 2.0 mesh')
        spec = self.specs[job.kind]
        for key, value in job.params.items():
            if key not in spec:
                raise ValueError(f'Unknown parameter: {key}')
            field = spec[key]
            if field['type'] == 'boolean':
                valid = isinstance(value, bool)
            elif field['type'] == 'string':
                valid = value in [v['const'] for v in field['oneOf']]
            else:
                types = (int,) if field['type'] == 'integer' else (int, float)
                valid = type(value) in types and field['minimum'] <= value <= field['maximum']
            if not valid:
                raise ValueError(f'Invalid {key}')
        if problem := self.available()[job.kind]:
            raise ValueError(problem)

    def run(self, job, progress):
        params = {k: job.params.get(k, v['default']) for k, v in self.specs[job.kind].items()}
        if job.kind == 'meshwork.texture':
            params['maps'] = {k: str(job.inputs[k][0]['path']) for k in MAPS if job.inputs.get(k)}
        levels = params.get('levels', 1)
        names, outputs = [], []
        with tempfile.TemporaryDirectory(dir=job.out_dir.parent) as tmp:
            for level in range(1, levels + 1):
                if job.cancelled.is_set():
                    raise labworker.Cancelled
                name = f'lod-{level}.glb' if 'levels' in params else 'mesh.glb'
                progress(level - 1, levels, name)
                report = process(job, Path(tmp) / name, dict(params, level=level))
                outputs.append({'file': name, **report['output']})
                names.append(name)
            if job.cancelled.is_set():
                raise labworker.Cancelled
            for name in names:
                (Path(tmp) / name).replace(job.out_dir / name)
        progress(levels, levels, 'done')
        return names, {'source': report['source'], 'outputs': outputs}


if __name__ == '__main__':
    labworker.main(Worker())
