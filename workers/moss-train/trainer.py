"""Narrow SDTrainer hooks. Heavy imports only in child_main, never in the HTTP worker."""
from __future__ import annotations

import json
import os
import shutil
import signal
import sys
from pathlib import Path

import checkpoints as ck
from contract import REVISION, local_path, read_json, sha256


class TrainingStopped(Exception):
    pass


class TrainingStepFailed(Exception):
    """Not RuntimeError: the pinned loop swallows CUDA OOMs and advances its counter."""


class SubjectWeight:
    """Pinned SDTrainer catches multiplication errors. Check it used our weight."""
    def __init__(self, run, item, digest):
        import torch
        from PIL import Image
        path = local_path(run, f'masks/{Path(item.path).stem}.png')
        if sha256(path) != digest:
            raise ValueError('staged subject mask changed')
        with Image.open(path) as source:
            mask = source
            if item.flip_x:
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if item.flip_y:
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.resize((item.scale_to_width, item.scale_to_height), Image.Resampling.BICUBIC)
            x, y, w, h = item.crop_x, item.crop_y, item.crop_width, item.crop_height
            mask = mask.crop((x, y, x + w, y + h))
        # MOSS packs the VAE into 128 channels per 16x16 pixel cell.
        pixels = torch.frombuffer(bytearray(mask.tobytes()), dtype=torch.uint8).view(1, 1, h, w)
        coverage = torch.nn.functional.avg_pool2d(pixels.float(), 16)
        if w % 16 or h % 16 or not coverage.any():
            raise ValueError('invalid or empty subject mask after bucket crop')
        self.weight = coverage / coverage.mean()
        self.applied = False

    def __rmul__(self, loss):
        if loss.shape != (1, 128, *self.weight.shape[-2:]):
            raise ValueError('unexpected MOSS loss layout')
        weighted = loss * self.weight.to(loss.device)
        self.applied = True
        return weighted


def make_trainer(base, run: Path, fingerprint: str, save_every: int, total: int, stopped, emit,
                 restore_optimizer=None, preview=None, masks=None):
    resume = ck.latest(run, fingerprint)

    class HeadlessMossTrainer(base):
        def get_latest_save_path(self, *args, **kwargs):
            # No ctime-based upstream discovery. Exactly the verified pair, or a fresh network.
            return str(resume['path'] / 'adapter.safetensors') if resume else None

        def check_stop(self):
            if stopped():
                raise TrainingStopped()

        def hook_before_model_load(self):
            self.check_stop()
            emit({'type': 'stage', 'stage': 'loading models'})
            super().hook_before_model_load()

        def before_dataset_load(self):
            self.check_stop()
            # Native optimizer load swallows errors; load our matched pair strictly instead.
            if resume:
                if restore_optimizer is None:
                    raise ValueError('optimizer restore handler required')
                restore_optimizer(self, resume['path'] / 'optimizer.pt')
            emit({'type': 'stage', 'stage': 'caching dataset'})
            super().before_dataset_load()
            self.check_stop()

        def cache_sample_prompts(self):
            if preview:
                # SDTrainer calls this while the encoder is still present, before unload.
                preview.cache(self)
            else:
                super().cache_sample_prompts()

        def hook_before_train_loop(self):
            self.check_stop()
            super().hook_before_train_loop()
            self.check_stop()
            if preview:
                emit({'type': 'stage', 'stage': 'generating previews'})
                preview.ensure(self, 0)
                if resume and (resume['step'] % save_every == 0 or resume['step'] == total):
                    preview.ensure(self, resume['step'], resume)
            self.check_stop()
            emit({'type': 'stage', 'stage': 'training'})

        def calculate_loss(self, *args, **kwargs):
            if not masks:
                return super().calculate_loss(*args, **kwargs)
            item, = kwargs['batch'].file_items
            digest = masks[Path(item.path).name]
            if digest is None:
                return super().calculate_loss(*args, **kwargs)
            weight = SubjectWeight(run, item, digest)
            kwargs['mask_multiplier'] = weight
            loss = super().calculate_loss(*args, **kwargs)
            if not weight.applied:
                raise TrainingStepFailed('MOSS did not apply the subject mask to spatial loss')
            return loss

        def hook_train_loop(self, batch):
            try:
                return super().hook_train_loop(batch)
            except RuntimeError as exc:
                if type(exc).__name__ == 'OutOfMemoryError' or 'out of memory' in str(exc).lower():
                    raise TrainingStepFailed(f'training out of memory: {exc}') from exc
                raise

        def save(self, step=None):
            completed = self.step_num
            if completed <= 0:
                return
            current = ck.latest(run, fingerprint)
            if current and current['step'] == completed:
                return current
            def writer(folder):
                previous = self.save_root
                try:
                    self.save_root = str(folder)
                    # Upstream catches optimizer save errors. A fresh empty directory plus
                    # publish's pair validation makes such a failure fatal, not resumable.
                    super(HeadlessMossTrainer, self).save(completed)
                    shutil.move(folder / f'{self.job.name}_{completed:09d}.safetensors',
                                folder / 'adapter.safetensors')
                finally:
                    self.save_root = previous
            saved = ck.publish(run, fingerprint, completed, writer)
            emit({'type': 'checkpoint', 'step': completed})
            return saved

        def end_step_hook(self):
            # Pinned upstream advances step_num BEFORE calling this hook.
            completed = self.step_num
            emit({'type': 'progress', 'step': completed, 'total': total})
            scheduled = completed % save_every == 0 or completed == total
            saved = self.save(completed) if scheduled or stopped() else None
            self.check_stop()
            if preview and scheduled:
                emit({'type': 'stage', 'stage': 'generating previews'})
                preview.ensure(self, completed, saved)
                self.check_stop()
                emit({'type': 'stage', 'stage': 'training'})

    return HeadlessMossTrainer


def child_main(config_file: Path, run: Path, *, model_setup=None,
               process_type='lab_moss', preview_type=None) -> int:
    event_fd = int(os.environ['LAB_EVENT_FD'])
    def emit(event):
        os.write(event_fd, (json.dumps(event, separators=(',', ':')) + '\n').encode())
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    state = read_json(run / 'run.json')
    root = Path(os.environ.get('AI_TOOLKIT_ROOT', '/opt/ai-toolkit'))
    if (root / 'LAB_REVISION').read_text().strip() != REVISION:
        raise ValueError('AI Toolkit revision does not match the pinned adapter')
    sys.path.insert(0, str(root))
    # These flags are also set by the supervisor before any toolkit imports.
    from supervisor import OFFLINE_ENV
    os.environ.update(OFFLINE_ENV)
    try:
        if stop:
            raise TrainingStopped()
        import torch
        import numpy as np
        import random
        seed = state['config']['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
        if model_setup is None:
            import importlib
            moss = importlib.import_module('extensions_built_in.diffusion_models.moss_image.moss_image')
            bundle = Path(state['assets']['bundle'])
            # MOSS's existing local redirection and identity remain unchanged.
            moss.SFT_REPO = str(bundle)
            moss.QWEN35_9B_REPO = str(bundle / 'qwen')
            resolver = importlib.import_module('toolkit.util.get_model')
            resolver.get_all_models = lambda: [moss.MossImageModel]
        else:
            model_setup(state)
        def restore(trainer, path):
            trainer.optimizer.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        preview = None
        if state['config'].get('preview_prompts'):
            if preview_type is None:
                from sampling import ToolkitPreview
                preview_type = ToolkitPreview
            preview = preview_type(run, state['fingerprint'], state['config'])
        cls = make_trainer(SDTrainer, run, state['fingerprint'], state['config']['save_every'],
                           state['config']['steps'], lambda: stop, emit, restore, preview,
                           masks=state.get('subject_masks'))
        # Avoid ExtensionJob's import-every-extension discovery (UI/audio/download side effects).
        from jobs.BaseJob import BaseJob
        job = BaseJob(read_json(config_file))
        job.device = 'cuda:0'
        job.load_processes({process_type: cls})
        job.process[0].run()
        job.cleanup()
        if stop:
            raise TrainingStopped()
        final = ck.latest(run, state['fingerprint'])
        if not final or final['step'] != state['config']['steps']:
            raise ValueError('trainer did not publish a final checkpoint')
        import previews
        if not previews.ready(run, state['fingerprint'], state['config']):
            raise ValueError('trainer did not publish required previews')
        emit({'type': 'complete', 'step': final['step']})
        return 0
    except TrainingStopped:
        emit({'type': 'cancelled'})
        return 0
    except Exception as exc:
        emit({'type': 'error', 'message': f'{type(exc).__name__}: {exc}'[:2000]})
        raise


if __name__ == '__main__':
    raise SystemExit(child_main(Path(sys.argv[1]), Path(sys.argv[2])))
