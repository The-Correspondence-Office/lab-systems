"""MMAudio video-to-audio and text-to-audio worker."""
import secrets
import subprocess
import tempfile
import wave
from dataclasses import replace
from pathlib import Path

import labworker


FILES = ('weights/mmaudio_large_44k_v2.pth', 'ext_weights/v1-44.pth',
         'ext_weights/synchformer_state_dict.pth', 'clip/open_clip_config.json',
         'clip/open_clip_pytorch_model.bin', 'bigvgan/config.json', 'bigvgan/bigvgan_generator.pt')
PROPERTIES = {
    'prompt': {'type': 'string', 'pattern': r'\S', 'maxLength': 500},
    'duration': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'default': 8},
    'seed': {'type': 'integer', 'minimum': -1, 'maximum': 2**31-1, 'default': -1},
}


def kind(task, title, inputs):
    return {'id': 'mmaudio.' + task, 'title': 'MMAudio · ' + title, 'form': 'mmaudio',
            'output': 'audio', 'inputs': inputs, 'max_runtime_s': 1200,
            'params': {'type': 'object', 'additionalProperties': False,
                       'required': ['prompt'], 'properties': PROPERTIES}}


def preview_clip(source, folder, duration):
    # Upstream stacks all sampled frames at the original resolution.
    path = Path(folder) / 'preview.mp4'
    try:
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-protocol_whitelist', 'file',
                        '-i', source, '-t', str(duration), '-an', '-vf',
                        'fps=25,scale=640:640:force_original_aspect_ratio=decrease:force_divisible_by=2',
                        '-pix_fmt', 'yuv420p', '-preset', 'veryfast', '-crf', '16', path],
                       timeout=90, check=True)
    except subprocess.SubprocessError as exc:
        raise labworker.JobError('Cannot read the video.') from exc
    return path


def load(models):
    import torch
    from mmaudio.model.networks import get_my_mmaudio
    from mmaudio.model.utils.features_utils import FeaturesUtils

    if not torch.cuda.is_available():
        raise labworker.JobError('MMAudio needs a CUDA GPU.')
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    net = get_my_mmaudio('large_44k_v2').to('cuda', dtype).eval()
    net.load_weights(torch.load(models / FILES[0], map_location='cpu', weights_only=True))
    features = FeaturesUtils(tod_vae_ckpt=models / FILES[1], synchformer_ckpt=models / FILES[2],
                             mode='44k', need_vae_encoder=False)
    return net, features.to('cuda', dtype).eval()


class Worker:
    name = 'mmaudio'
    kinds = [kind('foley', 'Foley', [{'field': 'video', 'media': ['video'], 'min': 1, 'max': 1}]),
             kind('sound', 'Sound', [])]

    def __init__(self, models):
        self.models = models
        self.model = None

    def available(self):
        missing = [name for name in FILES if not (self.models / name).is_file()]
        return {k['id']: 'Missing: ' + ', '.join(missing) if missing else None for k in self.kinds}

    def validate(self, job):
        if job.kind == 'mmaudio.foley':
            if set(job.inputs) != {'video'} or len(job.inputs['video']) != 1:
                raise ValueError('Select one video.')
        elif job.inputs:
            raise ValueError('Sound takes text only.')
        prompt = job.params.get('prompt')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > PROPERTIES['prompt']['maxLength']:
            raise ValueError('Describe the sound in 1 to 500 characters.')
        for name in ('duration', 'seed'):
            spec = PROPERTIES[name]
            value = job.params.setdefault(name, spec['default'])
            if type(value) is not int or not spec['minimum'] <= value <= spec['maximum']:
                raise ValueError(f'Invalid {name}.')
        problem = self.available()[job.kind]
        if problem:
            raise ValueError(problem)

    def generate(self, job, seed, progress):
        import torch
        from mmaudio.eval_utils import generate, load_video
        from mmaudio.model.flow_matching import FlowMatching
        from mmaudio.model.sequence_config import CONFIG_44K

        duration = job.params['duration']
        clip = sync = None
        if job.kind == 'mmaudio.foley':
            progress(0, 3, 'Reading video')
            try:
                with tempfile.TemporaryDirectory(dir=job.out_dir) as tmp:
                    path = preview_clip(job.inputs['video'][0]['path'], tmp, duration)
                    video = load_video(path, duration, load_all_frames=False)
            except (ValueError, IndexError, OSError, TypeError, RuntimeError) as exc:
                raise labworker.JobError('Cannot read the video.') from exc
            duration = video.duration_sec
            if duration < 0.64:  # Synchformer needs 16 frames at 25 fps.
                raise labworker.JobError('Select a video at least one second long.')
            clip, sync = video.clip_frames.unsqueeze(0), video.sync_frames.unsqueeze(0)

        if job.cancelled.is_set():
            raise labworker.Cancelled()
        with torch.inference_mode():
            if self.model is None:
                progress(1, 3, 'Loading MMAudio')
                self.model = load(self.models)
            if job.cancelled.is_set():
                raise labworker.Cancelled()
            net, features = self.model
            seq = replace(CONFIG_44K, duration=duration)
            net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len)
            progress(2, 3, 'Generating sound')
            audio = generate(clip, sync, [job.params['prompt']], negative_text=[''],
                             feature_utils=features, net=net, fm=FlowMatching(num_steps=25),
                             rng=torch.Generator(device='cuda').manual_seed(seed), cfg_strength=4.5)
            samples = audio[0, 0, :round(duration * seq.sampling_rate)].float().cpu()
            if not samples.numel() or not torch.isfinite(samples).all():
                raise labworker.JobError('MMAudio returned invalid audio.')
            pcm = (samples.clamp(-1, 1) * 32767).round().short().numpy().tobytes()
            return pcm, seq.sampling_rate

    def run(self, job, progress):
        if job.cancelled.is_set():
            raise labworker.Cancelled()
        seed = job.params['seed']
        if seed == -1:
            seed = secrets.randbits(31)
        pcm, rate = self.generate(job, seed, progress)
        if job.cancelled.is_set():
            raise labworker.Cancelled()
        progress(3, 3, 'Writing WAV')
        with wave.open(str(job.out_dir / 'sound.wav'), 'wb') as output:
            output.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            output.writeframes(pcm)
        return ['sound.wav'], {'seed': seed}


if __name__ == '__main__':
    labworker.main(Worker(Path('/models')))
