"""Offline human portrait animation. InsightFace weights: non-commercial research only."""
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import labworker

KIND = 'liveportrait.animate'
MODELS = Path('/models')
SCRIPT = Path('/opt/liveportrait/inference.py')
WEIGHTS = {name: int(size) for size, name in
           (line.split() for line in Path(__file__).with_name('weights.txt').read_text().splitlines())}
REGIONS = {'all': 'All', 'pose': 'Head pose', 'exp': 'Expression', 'eyes': 'Eyes', 'lip': 'Lips'}


def check_cancel(job):
    if job.cancelled.is_set():
        raise labworker.Cancelled()


def execute(job, cwd, command, error):
    check_cancel(job)
    with subprocess.Popen(command, cwd=cwd, start_new_session=True, stdin=subprocess.DEVNULL) as proc:
        while proc.poll() is None:
            if job.cancelled.wait(0.2):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)  # Include upstream ffmpeg children.
                except ProcessLookupError:
                    pass
                raise labworker.Cancelled()
        if proc.returncode:
            raise labworker.JobError(error)


def frames(path):
    count = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                     '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', path])
    return int(count) if count.strip().isdigit() else 0


def prepare(job, cwd):
    # Fixed names keep untrusted paths and pickle templates out of upstream inference.
    # The pipeline holds the entire clip in memory. Stop after one excess frame.
    for field, formats, options in (
        ('source', 'png_pipe,jpeg_pipe,webp_pipe', ['-frames:v', '1', 'source.png']),
        ('driving', 'mov,matroska,webm', ['-frames:v', '251', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                                         '-crf', '16', 'driving.mp4']),
    ):
        filters = 'scale=min(1024\\,iw):min(1024\\,ih):force_original_aspect_ratio=decrease:force_divisible_by=2'
        if field == 'driving':
            filters = 'fps=25,' + filters
        execute(job, cwd, ['ffmpeg', '-v', 'error', '-xerror', '-protocol_whitelist', 'file',
                           '-format_whitelist', formats, '-max_pixels', '16777216', '-i', job.inputs[field][0]['path'],
                           '-map', '0:v:0', '-an', '-vf', filters, *options], f'Cannot decode {field}')
    if not 2 <= frames(cwd / 'driving.mp4') <= 250:
        raise labworker.JobError('Use a driving video of 2–250 frames at 25 fps (10 seconds maximum)')


class Worker:
    name = 'liveportrait'
    kinds = [{'id': KIND, 'title': 'LivePortrait · animate (non-commercial research only)',
              'form': 'liveportrait', 'output': 'video', 'max_runtime_s': 1800,
              'inputs': [{'field': field, 'media': [media], 'min': 1, 'max': 1}
                         for field, media in [('source', 'image'), ('driving', 'video')]],
              'params': {'type': 'object', 'additionalProperties': False, 'properties': {
                  'animation_region': labworker.choice(REGIONS, 'all'),
                  'driving_multiplier': {'type': 'number', 'minimum': 0, 'maximum': 2, 'default': 1},
              }}}]

    def available(self):
        for name, size in WEIGHTS.items():
            path = MODELS / name
            if not path.is_file() or path.stat().st_size != size:
                return {KIND: f'Missing or incomplete model: {path}'}
        return {KIND: None}

    def validate(self, job):
        if set(job.inputs) != {'source', 'driving'} or any(len(v) != 1 for v in job.inputs.values()):
            raise ValueError('Provide one source image and one driving video')
        for field, limit in [('source', 32), ('driving', 128)]:
            if not 0 < job.inputs[field][0]['path'].stat().st_size <= limit << 20:
                raise ValueError(f'Use a nonempty {field} file up to {limit} MiB')
        if job.params.keys() - {'animation_region', 'driving_multiplier'}:
            raise ValueError('Unknown LivePortrait setting')
        region = job.params.get('animation_region', 'all')
        if not isinstance(region, str) or region not in REGIONS:
            raise ValueError('Unknown animation region')
        strength = job.params.get('driving_multiplier', 1)
        if type(strength) not in (int, float) or not 0 <= strength <= 2:
            raise ValueError('Use a driving multiplier between 0 and 2')

    def run(self, job, progress):
        check_cancel(job)
        self.validate(job)
        if reason := self.available()[KIND]:
            raise labworker.JobError(reason)
        with tempfile.TemporaryDirectory(dir=job.out_dir) as tmp:
            cwd = Path(tmp)
            progress(0, 2, 'Prepare portrait and motion')
            prepare(job, cwd)
            expected = frames(cwd / 'driving.mp4')
            progress(1, 2, 'Animate portrait')
            execute(job, cwd, [sys.executable, SCRIPT, '-s', 'source.png', '-d', 'driving.mp4', '-o', '.',
                               '--flag-crop-driving-video', '--animation-region', job.params.get('animation_region', 'all'),
                               '--driving-multiplier', str(job.params.get('driving_multiplier', 1))],
                    'LivePortrait failed. Check that one face is visible in both inputs and CUDA is available.')
            video = cwd / 'source--driving.mp4'
            if not video.is_file() or video.stat().st_size == 0:
                raise labworker.JobError('LivePortrait produced no animation')
            if frames(video) != expected:
                raise labworker.JobError('Motion was cut short. Use a video with a visible face from the first frame.')
            check_cancel(job)
            video.replace(job.out_dir / 'animation.mp4')
        return ['animation.mp4'], {'fps': 25, 'audio': False}


if __name__ == '__main__':
    labworker.main(Worker())
