"""Wan2.2 Animate: transfer a single performance to a character image."""
import gc
import json
import tempfile
from pathlib import Path

import labworker

KIND = 'wananimate.animate'
MODELS = Path('/models')
POSE = 'process_checkpoint/pose2d/vitpose_h_wholebody.onnx'
FPS = 16
PARAMS = {
    'prompt': {'type': 'string', 'maxLength': 1000, 'default': 'A person performing natural movements.'},
    'steps': {'type': 'integer', 'minimum': 1, 'maximum': 30, 'default': 20},
    'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2147483647, 'default': 42},
}


def check(job):
    if job.cancelled.is_set():
        raise labworker.Cancelled()


def decode(job):
    import av
    frames = []
    options = {'protocol_whitelist': 'file', 'format_whitelist': 'mov,matroska,webm'}
    with av.open(str(job.inputs['video'][0]['path']), options=options) as clip:
        if not clip.streams.video:
            raise labworker.JobError('No video stream')
        stream = clip.streams.video[0]
        stream.thread_count = 2
        stream.codec_context.options = {'max_pixels': str(1920 * 1088)}
        rate = stream.average_rate
        if not rate or not 8 <= rate <= 60:
            raise labworker.JobError('Use constant-rate video at 8–60 fps')
        for i, frame in enumerate(clip.decode(stream)):
            check(job)
            if i == 0:
                start = frame.pts
            if (frame.pts is None or abs((frame.pts - start) * stream.time_base * rate - i) > .5
                    or i >= 2 * rate):
                raise labworker.JobError('Use a constant-rate clip up to 2 seconds')
            if (min(frame.width, frame.height) < 128 or max(frame.width, frame.height) > 1920
                    or frame.width * frame.height > 1920 * 1080):
                raise labworker.JobError('Use video up to 1080p with both sides at least 128 px')
            while len(frames) < 2 * FPS and len(frames) * rate < (i + 1) * FPS:
                frames.append(frame.to_ndarray(format='rgb24'))
    if len(frames) < 5:
        raise labworker.JobError('Video too short. Use at least 0.32 seconds')
    return frames


def encode(job, frames, path):
    import av
    with av.open(str(path), 'w', format='mp4', options={'movflags': '+faststart'}) as output:
        stream = output.add_stream('libx264', rate=FPS)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = 'yuv420p'
        for image in frames:
            check(job)
            output.mux(stream.encode(av.VideoFrame.from_image(image)))
        output.mux(stream.encode())


def condition(job, progress, image, frames):
    import numpy as np
    from PIL import Image
    from pose2d import Pose2d
    from utils import get_face_bboxes
    from retarget_pose import get_retarget_pose
    from human_visualization import draw_aapose_by_meta_new

    # Wan's detector-free path uses the full frame as the single person box.
    pose = Pose2d(str(MODELS / POSE), device='cpu')
    reference = np.asarray(image)
    motion, faces = [], []
    try:
        target = pose([reference])[0]
        for i, frame in enumerate(frames):
            check(job)
            progress(i, len(frames), 'Extract pose and face')
            meta = pose([frame])[0]
            motion.append(meta)
            points = meta['keypoints_face'][:, :2]
            x1, x2, y1, y2 = get_face_bboxes(points, 1.3, frame.shape[:2])
            if min(x2 - x1, y2 - y1) < 4:
                raise labworker.JobError('Use a clip with a visible face')
            faces.append(Image.fromarray(frame[y1:y2, x1:x2]).resize((512, 512)))
        poses = get_retarget_pose(motion[0].copy(), target, motion, None, None)
        skeletons = [Image.fromarray(draw_aapose_by_meta_new(np.zeros_like(reference), p)) for p in poses]
    except (ArithmeticError, ValueError, IndexError, UnboundLocalError) as exc:
        raise labworker.JobError('Cannot match poses. Use one centered person in both inputs') from exc
    return skeletons, faces


def generate(job, progress, image, poses, faces, prompt, steps, seed):
    import torch
    from diffusers import WanAnimatePipeline

    progress(0, steps, 'Load Wan Animate')
    pipe = WanAnimatePipeline.from_pretrained(str(MODELS), local_files_only=True,
                                             torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    check(job)
    # Even in BF16 the transformer alone exceeds VRAM. Never move it as a whole.
    pipe.transformer.enable_group_offload(onload_device=torch.device('cuda'), offload_type='block_level',
                                          num_blocks_per_group=2, use_stream=False)
    pipe.image_encoder.to('cuda')
    pipe.vae.to('cuda', dtype=torch.float32)
    pipe.vae.enable_tiling()

    def step_end(pipe, index, timestep, kwargs):
        check(job)
        progress(index + 1, steps, 'Animate')
        return kwargs

    with torch.no_grad():
        pipe.text_encoder.to('cuda')
        embeds, _ = pipe.encode_prompt(prompt, do_classifier_free_guidance=False, max_sequence_length=512)
        # This pipeline is per-job. Release T5 instead of copying 11 GB back to host RAM.
        pipe.text_encoder = None
        check(job)
        # One temporal segment, 4k+1 frames. Diffusers pads and trims the tail.
        return pipe(image=image, pose_video=poses, face_video=faces, mode='animate', prompt_embeds=embeds,
                    width=image.width, height=image.height, segment_frame_length=4 * ((len(poses) + 2) // 4) + 1,
                    guidance_scale=1.0, motion_encode_batch_size=1, num_inference_steps=steps,
                    generator=torch.Generator('cuda').manual_seed(seed), callback_on_step_end=step_end,
                    output_type='pil').frames[0]


class Worker:
    name = 'wananimate'
    kinds = [{'id': KIND, 'title': 'Wan Animate · movement transfer', 'form': 'wananimate', 'output': 'video',
              'max_runtime_s': 3600,
              'inputs': [{'field': key, 'media': [key], 'min': 1, 'max': 1} for key in ('image', 'video')],
              'params': {'type': 'object', 'additionalProperties': False, 'properties': PARAMS}}]

    def available(self):
        try:
            files = json.loads((MODELS / 'files.json').read_text())
            for key in ('model_index.json', POSE + '/end2end.onnx'):
                if key not in files:
                    return {KIND: f'Missing {key}'}
            for key, size in files.items():
                if (MODELS / key).stat().st_size != size:
                    return {KIND: f'Incomplete {key}'}
        except (OSError, ValueError) as exc:
            return {KIND: f'Run wananimate/download.sh: {exc}'}
        return {KIND: None}

    def validate(self, job):
        if set(job.inputs) != {'image', 'video'} or any(len(v) != 1 for v in job.inputs.values()):
            raise ValueError('Provide one character image and one motion video')
        for key, limit in [('image', 32), ('video', 128)]:
            if job.inputs[key][0]['path'].stat().st_size > limit << 20:
                raise ValueError(f'{key} exceeds {limit} MiB')
        if job.params.keys() - PARAMS.keys():
            raise ValueError('Unknown Wan Animate setting')
        for key, value in job.params.items():
            spec = PARAMS[key]
            if key == 'prompt':
                if not isinstance(value, str) or len(value) > spec['maxLength']:
                    raise ValueError('Use a prompt up to 1000 characters')
            elif type(value) is not int or not spec['minimum'] <= value <= spec['maximum']:
                raise ValueError(f'Invalid {key}')

    def run(self, job, progress):
        check(job)
        self.validate(job)
        if reason := self.available()[KIND]:
            raise labworker.JobError(reason)
        import av
        import torch
        from PIL import Image, ImageOps

        params = {k: job.params.get(k, spec['default']) for k, spec in PARAMS.items()}
        try:
            with Image.open(job.inputs['image'][0]['path']) as source:
                if source.width * source.height > 24000000:
                    raise labworker.JobError('Use a character image up to 24 MP')
                image = ImageOps.exif_transpose(source).convert('RGB')
                size = min([(384, 640), (512, 512), (640, 384)],
                           key=lambda s: abs(s[0] / s[1] - image.width / image.height))
                image = ImageOps.pad(image, size)
            frames = decode(job)
        except (av.FFmpegError, OSError, Image.DecompressionBombError) as exc:
            raise labworker.JobError('Cannot read character image or motion video') from exc
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise labworker.JobError('Wan Animate requires a CUDA GPU with BF16 support')
        poses, faces = condition(job, progress, image, frames)
        del frames
        check(job)
        try:
            result = generate(job, progress, image, poses, faces, **params)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        progress(0, 1, 'Encode MP4')
        with tempfile.TemporaryDirectory(dir=job.out_dir) as tmp:
            path = Path(tmp) / 'animation.mp4'
            encode(job, result, path)
            check(job)
            path.replace(job.out_dir / path.name)
        return [path.name], dict(width=image.width, height=image.height, fps=FPS, frames=len(result),
                                 duration=len(result) / FPS, seed=params['seed'])


if __name__ == '__main__':
    labworker.main(Worker())
