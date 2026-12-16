"""Offline RIFE 4.26 interpolation for short, constant-rate clips."""
import subprocess
import tempfile
import time
from pathlib import Path

import labworker

KIND = 'rife.interpolate'
WEIGHTS = Path('/models/flownet.pkl')
MAX_BYTES = 256 << 20


def check_limits(width, height, fps, count, factor):
    if (min(width, height) < 2 or max(width, height) > 1920 or width * height > 1920 * 1080
            or width % 2 or height % 2):
        raise labworker.JobError('Use even video dimensions up to 1920 × 1080 or portrait equivalent')
    if not fps or not 1 <= fps <= 60:
        raise labworker.JobError('Use a constant rate of 1–60 fps')
    if count > fps * 60 or count * factor > 3600 or count * factor * width * height > 3_000_000_000:
        raise labworker.JobError('Clip too long. Trim it or reduce the interpolation factor or resolution')


def check_cancel(job):
    if job.cancelled.is_set():
        raise labworker.Cancelled()


def interpolator():
    import torch
    from IFNet_HDv3 import IFNet
    from model.warplayer import backwarp_tenGrid

    backwarp_tenGrid.clear()  # Upstream caches one grid per resolution across jobs.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = IFNet()
    state = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()
                           if not k.startswith(('module.teacher.', 'module.caltime.'))})
    model.eval().to(device)

    def between(left, right, factor):
        height, width = left.shape[:2]
        pair = torch.cat([torch.from_numpy(a) for a in (left, right)], dim=2)
        pair = pair.permute(2, 0, 1).unsqueeze(0).to(device, torch.float32) / 255
        pair = torch.nn.functional.pad(pair, (0, -width % 64, 0, -height % 64), mode='replicate')
        for i in range(1, factor):
            result = model(pair, i / factor, [16, 8, 4, 2, 1])[2][-1]
            rgb = result[0, :, :height, :width].permute(1, 2, 0)
            yield rgb.mul(255).round().clamp(0, 255).byte().cpu().numpy()

    return torch.inference_mode()(between)


def render(job, progress, source, dest, factor, slow):
    import av
    with av.open(str(source), options={'protocol_whitelist': 'file', 'format_whitelist': 'mov,matroska,webm'}) as clip:
        if not clip.streams.video:
            raise labworker.JobError('No video track')
        video = clip.streams.video[0]
        w, h, fps = video.width, video.height, video.average_rate
        check_limits(w, h, fps, video.frames, factor)
        video.thread_count = 2
        video.codec_context.options = {'max_pixels': str(1920 * 1088)}
        rate = fps if slow else fps * factor
        total = video.frames or int((video.duration or 0) * video.time_base * fps)
        progress(0, max(total, 1), 'Load RIFE')
        between = interpolator()
        previous = None
        count = 0
        with av.open(str(dest), 'w') as out:
            track = out.add_stream('libx264', rate=rate)
            track.width, track.height, track.pix_fmt = w, h, 'yuv420p'
            track.thread_count = 4
            track.options = {'preset': 'veryfast', 'crf': '17', 'maxrate': '24M', 'bufsize': '48M'}

            def emit(rgb):
                out.mux(track.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')))

            for count, frame in enumerate(clip.decode(video=0), 1):
                check_cancel(job)
                check_limits(w, h, fps, count, factor)
                if (frame.width, frame.height) != (w, h) or frame.rotation or frame.pts is None:
                    raise labworker.JobError('Use a fixed resolution video with no rotation metadata and valid timestamps')
                timestamp = frame.pts * frame.time_base
                if count == 1:
                    start = timestamp
                if abs((timestamp - start) * fps - (count - 1)) > .1:
                    raise labworker.JobError('Convert variable frame rate video to a constant rate first')
                current = frame.to_ndarray(format='rgb24')
                if previous is not None:
                    for rgb in between(previous, current, factor):
                        check_cancel(job)
                        emit(rgb)
                emit(current)
                previous = current
                progress(count, max(count, total), 'Interpolate')
            if count < 2 or (video.frames and count != video.frames):
                raise labworker.JobError('Need a complete video with at least two frames')
            # Hold the last frame for its full interval, just like every other source frame.
            for _ in range(factor - 1):
                emit(previous)
            out.mux(track.encode())
        return start, dict(width=w, height=h, fps=float(rate), frame_count=count * factor,
                           duration=float(count * factor / rate), audio=bool(clip.streams.audio))


def mux_audio(job, source, silent, dest, start, duration, stretch):
    # Align audio to the first decoded video PTS before changing tempo.
    filters = [f'asetpts=PTS-({float(start)})/TB', 'aresample=48000:async=1:first_pts=0']
    if stretch > 1:
        filters.append('atempo=0.5')
    if stretch == 4:
        filters.append('atempo=0.5')
    filters.append('apad')
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-copyts', '-i', str(silent), '-protocol_whitelist', 'file',
            '-format_whitelist', 'mov,matroska,webm', '-threads', '2', '-i', str(source), '-map', '0:v:0',
            '-map', '1:a:0', '-c:v', 'copy', '-af', ','.join(filters), '-c:a', 'aac', '-b:a', '192k',
            '-t', str(duration), '-movflags', '+faststart', str(dest)]
    deadline = time.monotonic() + 120
    with subprocess.Popen(args) as proc:
        try:
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    raise labworker.JobError('Audio processing timed out')
                if job.cancelled.wait(.2):
                    raise labworker.Cancelled()
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode:
            raise labworker.JobError('Could not encode audio')


class Worker:
    name = 'rife'
    kinds = [{'id': KIND, 'title': 'RIFE · interpolate', 'form': 'rife', 'output': 'video',
              'max_runtime_s': 3600, 'inputs': [{'field': 'video', 'media': ['video'], 'min': 1, 'max': 1}],
              'params': {'type': 'object', 'additionalProperties': False, 'properties': {
                  'factor': {'type': 'integer', 'default': 2, 'oneOf': [{'const': n, 'title': f'{n}×'} for n in (2, 4)]},
                  'slow_motion': {'type': 'boolean', 'default': False,
                                  'description': 'Keep the original frame rate and slow down video and audio.'},
              }}}]

    def available(self):
        return {KIND: None if WEIGHTS.is_file() else f'Missing {WEIGHTS}'}

    def validate(self, job):
        if set(job.inputs) != {'video'} or len(job.inputs['video']) != 1:
            raise ValueError('Provide one video')
        if job.inputs['video'][0]['path'].stat().st_size > MAX_BYTES:
            raise ValueError('Video exceeds 256 MiB')
        if job.params.keys() - {'factor', 'slow_motion'}:
            raise ValueError('Unknown RIFE setting')
        if job.params.get('factor', 2) not in (2, 4) or not isinstance(job.params.get('slow_motion', False), bool):
            raise ValueError('Use factor 2 or 4 and a boolean slow_motion')

    def run(self, job, progress):
        check_cancel(job)
        self.validate(job)
        if reason := self.available()[KIND]:
            raise labworker.JobError(reason)
        import av
        source = job.inputs['video'][0]['path']
        factor = int(job.params.get('factor', 2))
        slow = job.params.get('slow_motion', False)
        result = job.out_dir / 'interpolated.mp4'
        with tempfile.TemporaryDirectory(dir=job.out_dir) as tmp:
            video = Path(tmp) / 'video.mp4'
            try:
                start, meta = render(job, progress, source, video, factor, slow)
            except av.FFmpegError as exc:
                raise labworker.JobError(f'Video processing failed: {exc.strerror}') from exc
            if meta['audio']:
                progress(0, 1, 'Encode audio')
                mux_audio(job, source, video, Path(tmp) / result.name, start, meta['duration'], factor if slow else 1)
                video = Path(tmp) / result.name
            check_cancel(job)
            video.replace(result)
        return [result.name], meta


if __name__ == '__main__':
    labworker.main(Worker())
