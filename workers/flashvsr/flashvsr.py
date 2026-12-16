"""Offline FlashVSR+ Turbo worker. Only the inference child imports CUDA."""
import json
import os
import signal
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import labworker

ROOT = Path('/opt/FlashVSR_Plus')
MODELS = Path('/models')
KIND = 'flashvsr.upscale'
PARAMS = {
    'scale': {'type': 'integer', 'enum': [2, 4], 'default': 2,
              'description': 'Multiply width and height by 2 or 4. Maximum output: 3840 x 2160 or portrait.'},
    'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2147483647, 'default': 1},
}


def canvas(width, height, scale):
    if min(width, height) <= 0 or max(width, height) * scale > 3840 or min(width, height) * scale > 2160:
        raise labworker.JobError('Use a smaller source or scale. Maximum output is 3840 x 2160 or portrait.')
    return tuple((side * scale + 127) // 128 * 128 for side in (width, height))


def probe(path):
    try:
        data = subprocess.check_output(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file',
                                        '-show_streams', '-of', 'json', path], timeout=30)
        streams = json.loads(data)['streams']
        video = next(s for s in streams if s['codec_type'] == 'video' and not s['disposition']['attached_pic'])
        audio = [s['codec_name'] for s in streams if s['codec_type'] == 'audio']
        fps = Fraction(video['avg_frame_rate'])
        if not 0 < fps <= 120:
            raise ValueError
        return video, audio, str(fps)
    except (subprocess.SubprocessError, StopIteration, KeyError, ValueError, ZeroDivisionError) as exc:
        raise labworker.JobError('Expected a readable video with a frame rate up to 120 fps.') from exc


def execute(job, cmd, stage):
    if job.cancelled.is_set():
        raise labworker.Cancelled
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True) as proc:
        while proc.poll() is None:
            if job.cancelled.wait(0.25):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise labworker.Cancelled
        if proc.returncode:
            raise labworker.JobError(f'{stage} failed (exit {proc.returncode}). See the worker log.')


def infer(job, source, output, width, height):
    execute(job, [sys.executable, '-m', 'inference.run_stream', '--mode', 'turbo',
                  '--input', source, '--output', output, '--width', str(width), '--height', str(height),
                  '--seed', str(job.params.get('seed', PARAMS['seed']['default'])),
                  '--attn-kernel', 'triton_block_sparse', '--decode-every', '4',
                  '--tiny-decoder-mode', 'serial', '--cache-offload-mode', 'auto'], 'FlashVSR+ inference')


class Worker:
    name = 'flashvsr'
    kinds = [{'id': KIND, 'title': 'FlashVSR+ · upscale video', 'form': name, 'output': 'video',
              'max_runtime_s': 14400, 'inputs': [{'field': 'video', 'media': ['video'], 'min': 1, 'max': 1}],
              'params': {'type': 'object', 'properties': PARAMS, 'additionalProperties': False}}]

    def available(self):
        for name, size in [('turbo/dit.safetensors', 5676070392), ('turbo/lq_proj_in.safetensors', 1151384272),
                           ('TCDecoder.ckpt', 189018333)]:
            path = MODELS / name
            if not path.is_file() or path.stat().st_size != size:
                return {KIND: f'Missing {path}. Run workers/flashvsr/download.sh and mount the result at /models.'}
        for name in ('inference/run_stream.py', 'prompt_tensor/posi_prompt.pth'):
            if not (ROOT / name).is_file():
                return {KIND: f'Missing {name}. Rebuild the FlashVSR+ image.'}
        return {KIND: None}

    def validate(self, job):
        if set(job.inputs) != {'video'} or len(job.inputs['video']) != 1:
            raise ValueError('Provide one video.')
        if job.params.keys() - PARAMS.keys():
            raise ValueError('Unknown FlashVSR+ setting.')
        scale = job.params.get('scale', PARAMS['scale']['default'])
        seed = job.params.get('seed', PARAMS['seed']['default'])
        if type(scale) is not int or scale not in PARAMS['scale']['enum']:
            raise ValueError('Invalid scale. Use 2 or 4.')
        if type(seed) is not int or not 0 <= seed <= PARAMS['seed']['maximum']:
            raise ValueError('Invalid seed.')

    def run(self, job, progress):
        if job.cancelled.is_set():
            raise labworker.Cancelled
        reason = self.available()[KIND]
        if reason:
            raise labworker.JobError(reason)
        progress(0, 3, 'Prepare video')
        source = job.inputs['video'][0]['path']
        video, audio, fps = probe(source)
        width, height = video['width'], video['height']
        rotation = next((s['rotation'] for s in video.get('side_data_list', []) if 'rotation' in s), 0)
        if rotation % 180:
            width, height = height, width
        scale = job.params.get('scale', PARAMS['scale']['default'])
        w, h = canvas(width, height, scale)
        width, height = width * scale, height * scale
        ffmpeg = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror']
        with tempfile.TemporaryDirectory(dir=job.out_dir.parent) as tmp:
            padded, enhanced, result = (Path(tmp) / name for name in ('input.mp4', 'turbo.mp4', 'upscaled.mp4'))
            # Match the target aspect before upstream's center crop. Leave audio out
            # of its -shortest mux so a short soundtrack cannot cut off video.
            execute(job, [*ffmpeg, '-protocol_whitelist', 'file', '-i', source, '-t', '31', '-map', '0:V:0',
                          '-vf', f'pad={w // scale}:{h // scale}:0:0,setsar=1,fps={fps}:start_time=0',
                          '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '0', '-pix_fmt', 'yuv420p', padded],
                    'Video conversion')
            frames = probe(padded)[0]['nb_frames']
            if int(frames) > 30 * Fraction(fps) + 1:
                raise labworker.JobError('Trim the video to 30 seconds or less.')
            progress(1, 3, 'Upscale with FlashVSR+ Turbo')
            infer(job, padded, enhanced, w, h)
            padded.unlink()
            progress(2, 3, 'Remove padding and restore audio')
            # imageio rounds fractional FPS. Restore the source time base by frame index.
            execute(job, [*ffmpeg, '-r', fps, '-i', enhanced, '-protocol_whitelist', 'file', '-i', source,
                          '-map', '0:v:0', '-map', '1:a?', '-vf', f'crop={width}:{height}:0:0,setsar=1',
                          '-c:v', 'libx264', '-crf', '16', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                          '-c:a', 'copy' if all(c == 'aac' for c in audio) else 'aac',
                          '-t', str(float(int(frames) / Fraction(fps))), '-movflags', '+faststart', result], 'MP4 export')
            final, tracks, rate = probe(result)
            if (final.get('nb_frames'), len(tracks), rate) != (frames, len(audio), fps):
                raise labworker.JobError('Output frame count, audio track count or frame rate changed.')
            result.replace(job.out_dir / result.name)
        progress(3, 3, 'Done')
        return [result.name], dict(width=width, height=height, frames=int(frames), fps=fps, audio_tracks=len(audio))


if __name__ == '__main__':
    labworker.main(Worker())
