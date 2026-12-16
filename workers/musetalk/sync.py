"""Offline MuseTalk 1.5 inference for one speaker."""
import json
from pathlib import Path
import subprocess
import tempfile
import time

import labworker

KIND = 'musetalk.lipsync'
MODELS = Path('/models')
FILES = ('musetalk.json', 'unet.pth', 'yunet.onnx', 'vae/config.json', 'vae/diffusion_pytorch_model.safetensors',
         'whisper/config.json', 'whisper/preprocessor_config.json', 'whisper/model.safetensors')


def check_cancel(job):
    if job.cancelled.is_set():
        raise labworker.Cancelled()


def ffmpeg(job, *args):
    deadline = time.monotonic() + 120
    with subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', *args]) as proc:
        try:
            while proc.poll() is None:
                if job.cancelled.wait(.1):
                    raise labworker.Cancelled()
                if time.monotonic() > deadline:
                    raise labworker.JobError('Audio processing timed out')
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode:
            raise labworker.JobError('Could not decode or encode the speech track')


def predictor(job, speech, duration):
    import cv2
    import numpy as np
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import WhisperFeatureExtractor, WhisperModel

    detector = cv2.FaceDetectorYN.create(str(MODELS / 'yunet.onnx'), '', (320, 320), .8)
    local = dict(local_files_only=True, use_safetensors=True, torch_dtype=torch.float16)
    extractor = WhisperFeatureExtractor.from_pretrained(MODELS / 'whisper', local_files_only=True)
    encoder = WhisperModel.from_pretrained(MODELS / 'whisper', **local).encoder.eval().cuda()
    import soundfile
    samples, rate = soundfile.read(speech, dtype='float32')
    samples = samples[:round(duration * rate)]
    inputs = extractor(samples, sampling_rate=rate, return_tensors='pt').input_features
    with torch.inference_mode():
        states = encoder(inputs.cuda().half(), output_hidden_states=True).hidden_states
        # Whisper tiny: 50 steps/s, 5 hidden states per step. Pad two 25 fps frames each side.
        features = torch.stack(states, dim=2)[0, :len(samples) // 320]
        features = torch.nn.functional.pad(features, (0, 0, 0, 0, 4, 6))
    del encoder
    check_cancel(job)
    vae = AutoencoderKL.from_pretrained(MODELS / 'vae', **local).eval().cuda()
    model = UNet2DConditionModel.from_config(json.loads((MODELS / 'musetalk.json').read_text()))
    model.load_state_dict(torch.load(MODELS / 'unet.pth', map_location='cpu', weights_only=True))
    model.eval().half().cuda()
    angles = torch.arange(50)[:, None] * (10000 ** (-torch.arange(0, 384, 2) / 384))
    position = torch.stack((angles.sin(), angles.cos()), dim=-1).reshape(1, 50, 384).half().cuda()
    timestep = torch.zeros(1, dtype=torch.long, device='cuda')
    scale = vae.config.scaling_factor

    @torch.inference_mode()
    def predict(frame, seconds):
        height, width = frame.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(frame)
        if faces is None or len(faces) != 1:
            raise labworker.JobError(f'Need one visible face at {float(seconds):.2f} s')
        face = faces[0]
        x, y, w, h = face[:4].round().astype(int)
        if min(w, h) < 80 or min(x, y) < 0 or x+w > width or y+h > height:
            raise labworker.JobError('Keep the whole face in view and at least 80 pixels wide and tall')
        roi = frame[y:y+h, x:x+w]
        crop = cv2.resize(roi, (256, 256), interpolation=cv2.INTER_LANCZOS4)
        rgb = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).cuda().half() / 127.5 - 1
        pair = torch.stack((rgb, rgb))
        pair[0, :, 128:] = -1
        latent = vae.encode(pair).latent_dist.mode().reshape(1, 8, 32, 32) * scale
        i = int(seconds * 50)
        prompt = features[i:i+10].reshape(1, 50, 384) + position
        result = model(latent, timestep, encoder_hidden_states=prompt).sample
        image = vae.decode(result / scale).sample[0].permute(1, 2, 0)
        bgr = ((image + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()[:, :, ::-1]
        # YuNet landmarks 3 and 4 are the mouth corners. Feather the patch into the original.
        mx, my = face[10:14].reshape(2, 2).mean(axis=0)
        mask = np.zeros((256, 256), dtype=np.float32)
        center = (int(256*(mx-x)/w), int(256*(my-y)/h))
        cv2.ellipse(mask, center, (82, 44), 0, 0, 360, 1, -1)
        alpha = cv2.resize(cv2.GaussianBlur(mask, (0, 0), 10), (w, h))[:, :, None]
        roi[:] = alpha * cv2.resize(bgr, (w, h)) + (1-alpha) * roi
        return frame

    return predict


def render(job, progress, speech, silent):
    import av
    options = {'protocol_whitelist': 'file', 'format_whitelist': 'mov,matroska,webm'}
    with av.open(str(job.inputs['video'][0]['path']), options=options) as clip, av.open(str(silent), 'w') as out:
        if not clip.streams.video:
            raise labworker.JobError('Missing video track')
        video = clip.streams.video[0]
        w, h, fps = video.width, video.height, video.average_rate
        if video.sample_aspect_ratio not in (None, 1):
            raise labworker.JobError("Use a video with square pixels")
        if not fps or not 15 <= fps <= 60 or video.frames > 30 * fps:
            raise labworker.JobError('Use a constant 15–60 fps video up to 30 seconds')
        if min(w, h) < 80 or max(w, h) > 1920 or w*h > 1920*1080 or w%2 or h%2:
            raise labworker.JobError('Use even dimensions up to 1080p or portrait equivalent')
        video.thread_count = 2
        video.codec_context.options = {'max_pixels': str(1920 * 1088)}
        track = out.add_stream('libx264', rate=fps)
        track.width, track.height, track.pix_fmt = w, h, 'yuv420p'
        track.options = {'preset': 'veryfast', 'crf': '17'}
        progress(0, 1, 'Load MuseTalk')
        predict = predictor(job, speech, video.frames / fps if video.frames else 30)
        count = 0
        for count, frame in enumerate(clip.decode(video=0), 1):
            check_cancel(job)
            if count > 30 * fps or frame.rotation or frame.pts is None or (frame.width, frame.height) != (w, h):
                raise labworker.JobError('Use up to 30 seconds with valid timestamps, fixed size and no rotation tag')
            if count == 1:
                start = frame.pts
            seconds = (count - 1) / fps
            if abs(((frame.pts - start) * frame.time_base - seconds) * fps) > .1:
                raise labworker.JobError('Convert variable frame rate video to constant frame rate first')
            image = predict(frame.to_ndarray(format='bgr24'), seconds)
            out.mux(track.encode(av.VideoFrame.from_ndarray(image, format='bgr24')))
            progress(count, max(count, video.frames or int(30*fps)), 'Lip sync')
        if count < 2 or (video.frames and video.frames != count):
            raise labworker.JobError('Need a complete video with at least two frames')
        out.mux(track.encode())
        return dict(width=w, height=h, fps=float(fps), frame_count=count, duration=float(count / fps), audio=True)


class Worker:
    name = 'musetalk'
    kinds = [{'id': KIND, 'title': 'MuseTalk · lip sync', 'form': 'musetalk', 'output': 'video',
              'max_runtime_s': 3600, 'inputs': [{'field': k, 'media': [k], 'min': 1, 'max': 1} for k in ('video', 'audio')],
              'params': {'type': 'object', 'additionalProperties': False, 'properties': {}}}]

    def available(self):
        for name in FILES:
            if not (MODELS / name).is_file():
                return {KIND: f'Missing {MODELS / name}'}
        import torch
        return {KIND: None if torch.cuda.is_available() else 'MuseTalk requires CUDA'}

    def validate(self, job):
        if job.params or set(job.inputs) != {'video', 'audio'} or any(len(v) != 1 for v in job.inputs.values()):
            raise ValueError('Provide one video, one speech track and no settings')
        if any(v[0]['path'].stat().st_size > 256 << 20 for v in job.inputs.values()):
            raise ValueError('Each input must be at most 256 MiB')

    def run(self, job, progress):
        check_cancel(job)
        self.validate(job)
        if reason := self.available()[KIND]:
            raise labworker.JobError(reason)
        import av
        with tempfile.TemporaryDirectory(dir=job.out_dir) as tmp:
            audio, speech, silent, result = [Path(tmp) / name for name in ('audio.wav', 'speech.wav', 'silent.mp4', 'sync.mp4')]
            progress(0, 1, 'Decode speech')
            ffmpeg(job, '-protocol_whitelist', 'file', '-format_whitelist', 'wav,mp3,flac,ogg,mov,matroska,webm,aac',
                   '-i', job.inputs['audio'][0]['path'], '-map', '0:a:0', '-ac', '1', '-ar', '48000', '-t', '30', audio)
            if audio.stat().st_size < 1024:
                raise labworker.JobError('Speech track is empty')
            ffmpeg(job, '-i', audio, '-af', 'apad', '-ar', '16000', '-t', '30', speech)
            try:
                meta = render(job, progress, speech, silent)
            except av.FFmpegError as exc:
                raise labworker.JobError(f'Video processing failed: {exc.strerror}') from exc
            progress(0, 1, 'Encode speech')
            ffmpeg(job, '-i', silent, '-i', audio, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac',
                   '-af', 'apad', '-b:a', '128k', '-t', str(meta['duration']), '-movflags', '+faststart', result)
            check_cancel(job)
            result.replace(job.out_dir / result.name)
        return [result.name], meta


if __name__ == '__main__':
    labworker.main(Worker())
