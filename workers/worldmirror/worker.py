"""One reconstruction subprocess per job so cancellation releases GPU memory."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import labworker

IMAGES = 'worldmirror.images'
VIDEO = 'worldmirror.video'


def number(default, low, high, description):
    return {'type': 'integer' if isinstance(default, int) else 'number', 'default': default,
            'minimum': low, 'maximum': high, 'description': description}


def kind(video):
    props = {
        'resolution': labworker.choice({str(n): f'{n} px' for n in [392, 518, 700, 952]}, '518',
                                       'Maximum long edge per view. Use fewer views at high resolution.'),
        'remove_sky': {'type': 'boolean', 'default': True},
        'sky_threshold': number(0.45, 0, 1, 'Sky probability threshold when removing sky.'),
        'filter_edges': {'type': 'boolean', 'default': True},
        'edge_depth_threshold': number(0.03, 0.001, 1, 'Relative depth change for the edge filter.'),
        'edge_normal_threshold': number(1.0, 0.01, 90, 'Surface normal threshold for the edge filter.'),
        'confidence_percentile': number(10, 0, 90, 'Discard this bottom percent by confidence. 0 disables this filter.'),
        'max_splats': number(1000000, 50000, 2000000, 'Maximum number of Gaussians.'),
        'max_points': number(500000, 10000, 2000000, 'Maximum point cloud size.'),
        'voxel_size': number(0.002, 0.0001, 0.1, 'Point cloud grid size in scene units.'),
    }
    if video:
        props.update(fps=number(2, 1, 30, 'Sample evenly across the clip at up to this rate.'),
                     max_frames=number(16, 2, 32, 'Maximum number of frames across the whole video.'))
    slot = {'field': 'video', 'media': ['video'], 'min': 1, 'max': 1} if video else {
        'field': 'images', 'media': ['image'], 'min': 2, 'max': 32}
    return {'id': VIDEO if video else IMAGES, 'title': 'WorldMirror 2.0 · ' + ('video' if video else 'images'),
            'form': 'worldmirror', 'inputs': [slot], 'output': 'scene', 'max_runtime_s': 1800,
            'params': {'type': 'object', 'additionalProperties': False, 'properties': props}}


def sample_indices(frames, rate, fps, limit):
    if frames < 2 or not math.isfinite(rate) or rate <= 0:
        raise ValueError('Expected a video with at least two frames and a known frame rate')
    n = min(frames, limit, max(2, math.ceil(frames / rate * fps)))
    return [round(i * (frames - 1) / (n - 1)) for i in range(n)]


class Worker:
    name = 'worldmirror'
    kinds = [kind(False), kind(True)]

    def available(self):
        folder = Path('/models/HY-WorldMirror-2.0')
        reason = next((f'Missing {name}' for name in ('model.safetensors', 'config.json')
                       if not (folder / name).is_file()), None)
        return {k['id']: reason for k in self.kinds}

    def validate(self, job):
        slot = self.kinds[job.kind == VIDEO]['inputs'][0]
        field = slot['field']
        if set(job.inputs) != {field} or not slot['min'] <= len(job.inputs[field]) <= slot['max']:
            raise ValueError(f"Expected {slot['min']} to {slot['max']} inputs for {field}")

    def run(self, job, progress):
        video = job.kind == VIDEO
        props = self.kinds[video]['params']['properties']
        params = {k: job.params.get(k, v['default']) for k, v in props.items()}
        for key, schema in props.items():
            if schema['type'] == 'integer':
                params[key] = int(params[key])
        paths = [str(entry['path']) for entry in job.inputs['video' if video else 'images']]
        with tempfile.TemporaryDirectory(dir=job.out_dir.parent) as tmp:
            work = Path(tmp).resolve()
            cmd = [sys.executable, str(Path(__file__).with_name('reconstruct.py')), str(work),
                   json.dumps(params), *paths]
            progress(0, 3, 'Prepare views')
            with subprocess.Popen(cmd) as proc:
                last = 0
                while proc.poll() is None:
                    if job.cancelled.wait(0.25):
                        proc.kill()
                        raise labworker.Cancelled
                    for i, name in enumerate(['Infer', 'Export'], 1):
                        if last < i and (work / name).exists():
                            progress(i, 3, name)
                            last = i
                if proc.returncode:
                    error = work / 'error.txt'
                    raise labworker.JobError(error.read_text() if error.exists() else f'WorldMirror exited {proc.returncode}')
            (work / 'scene.zip').replace(job.out_dir / 'scene.zip')
            progress(3, 3, 'Done')
            return ['scene.zip'], json.loads((work / 'meta.json').read_text())


if __name__ == '__main__':
    labworker.main(Worker())
