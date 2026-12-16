import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import checkpoints as ck
from trainer import TrainingStopped, make_trainer


class FakeBase:
    def __init__(self):
        self.step_num = 0
        self.save_root = 'unused'
        self.job = SimpleNamespace(name='lab_1')
        self.calls = []

    def save(self, step=None):
        self.calls.append(('save', step))
        root = Path(self.save_root)
        (root / f'lab_1_{step:09d}.safetensors').write_bytes(b'lora')
        (root / 'optimizer.pt').write_bytes(b'optimizer')

    def hook_before_model_load(self):
        self.calls.append('model')

    def before_dataset_load(self):
        self.calls.append('dataset')

    def hook_before_train_loop(self):
        self.calls.append('loop')


class TrainerHooksTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.stop = False
        self.events = []
        cls = make_trainer(FakeBase, self.run, 'f' * 64, 2, 5, lambda: self.stop, self.events.append)
        self.trainer = cls()

    def test_interval_save_uses_completed_step_and_final_is_idempotent(self):
        for step in range(1, 6):
            self.trainer.step_num = step
            self.trainer.end_step_hook()
        self.trainer.save()
        self.assertEqual([('save', 2), ('save', 4), ('save', 5)], self.trainer.calls)
        self.assertEqual(5, ck.latest(self.run, 'f' * 64)['step'])
        self.assertEqual([1, 2, 3, 4, 5], [e['step'] for e in self.events if e['type'] == 'progress'])

    def test_stop_saves_only_at_safe_completed_boundary(self):
        self.trainer.step_num = 3
        self.stop = True
        with self.assertRaises(TrainingStopped):
            self.trainer.end_step_hook()
        self.assertEqual(3, ck.latest(self.run, 'f' * 64)['step'])

    def test_prep_cancel_exits_without_saving_untrained_checkpoint(self):
        self.stop = True
        for hook in ('hook_before_model_load', 'before_dataset_load', 'hook_before_train_loop'):
            with self.subTest(hook=hook), self.assertRaises(TrainingStopped):
                getattr(self.trainer, hook)()
        self.assertIsNone(ck.latest(self.run, 'f' * 64))

    def test_no_native_automatic_resume(self):
        (self.run / 'unmatched.safetensors').write_bytes(b'wrong')
        self.assertIsNone(self.trainer.get_latest_save_path())

    def test_resume_uses_verified_adapter_and_strict_optimizer_restore(self):
        from test_checkpoints import writer
        ck.publish(self.run, 'f' * 64, 2, writer)
        restored = []
        def restore(trainer, path):
            restored.append(path)
            raise ValueError('incompatible optimizer')
        cls = make_trainer(FakeBase, self.run, 'f' * 64, 2, 5, lambda: False,
                           self.events.append, restore)
        trainer = cls()
        self.assertEqual(str(ck.latest(self.run, 'f' * 64)['path'] / 'adapter.safetensors'),
                         trainer.get_latest_save_path())
        with self.assertRaisesRegex(ValueError, 'incompatible optimizer'):
            trainer.before_dataset_load()
        self.assertEqual(1, len(restored))
        self.assertNotIn('dataset', trainer.calls)


class PreviewBase(FakeBase):
    def hook_before_train_loop(self):
        self.calls.append('before-cache')
        self.cache_sample_prompts()
        self.calls.append('unload-encoder')

    def hook_train_loop(self, batch):
        raise RuntimeError('CUDA out of memory. Tried to allocate')


class FakePreview:
    def __init__(self):
        self.calls = []

    def cache(self, trainer):
        trainer.calls.append('cache')

    def ensure(self, trainer, step, checkpoint=None):
        trainer.check_stop()
        self.calls.append((step, checkpoint['step'] if checkpoint else None))
        if checkpoint:
            assert ck.latest(self.run, 'f' * 64)['step'] == step


class PreviewHooksTests(unittest.TestCase):
    setUp = TrainerHooksTests.setUp

    def trainer_with_previews(self):
        preview = FakePreview()
        preview.run = self.run
        cls = make_trainer(PreviewBase, self.run, 'f' * 64, 2, 5, lambda: self.stop,
                           self.events.append, preview=preview)
        return cls(), preview

    def test_cache_before_unload_baseline_then_only_saved_interval_and_final(self):
        trainer, preview = self.trainer_with_previews()
        trainer.hook_before_train_loop()
        self.assertEqual(['before-cache', 'cache', 'unload-encoder'], trainer.calls)
        for step in range(1, 6):
            trainer.step_num = step
            trainer.end_step_hook()
        self.assertEqual([(0, None), (2, 2), (4, 4), (5, 5)], preview.calls)
        self.assertEqual(5, trainer.save()['step'])

    def test_resume_recovers_latest_missing_preview_before_any_training(self):
        from test_checkpoints import writer
        for step in (2, 5):
            ck.publish(self.run, 'f' * 64, step, writer)
            trainer, preview = self.trainer_with_previews()
            trainer.hook_before_train_loop()
            self.assertEqual([(0, None), (step, step)], preview.calls)

    def test_cancel_preserves_matched_save_and_never_samples_noninterval(self):
        trainer, preview = self.trainer_with_previews()
        for step in (2, 3):
            trainer.step_num = step
            self.stop = True
            with self.assertRaises(TrainingStopped):
                trainer.end_step_hook()
            self.assertEqual(step, ck.latest(self.run, 'f' * 64)['step'])
        self.assertEqual([], preview.calls)

    def test_cancellation_during_preview_preserves_checkpoint_and_aborts_hook(self):
        trainer, preview = self.trainer_with_previews()
        def cancel(*args):
            self.stop = True
            trainer.check_stop()
        preview.ensure = cancel
        trainer.step_num = 2
        with self.assertRaises(TrainingStopped):
            trainer.end_step_hook()
        self.assertEqual(2, ck.latest(self.run, 'f' * 64)['step'])

    def test_training_oom_fails_before_upstream_can_advance_completed_counter(self):
        trainer, _ = self.trainer_with_previews()
        try:
            trainer.hook_train_loop(None)
        except Exception as exc:
            self.assertNotIsInstance(exc, RuntimeError)
            self.assertIn('out of memory', str(exc).lower())
        else:
            self.fail('OOM was swallowed')
        self.assertIsNone(ck.latest(self.run, 'f' * 64))


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('PIL'), 'CPU torch and Pillow required')
class SubjectLossTests(unittest.TestCase):
    def test_mask_changes_loss_and_gradient_after_bucket_crop(self):
        class LossBase:
            def calculate_loss(self, noise_pred, mask_multiplier, **kwargs):
                return (noise_pred.square() * mask_multiplier).mean()
        self.check_loss(LossBase)

    def test_pinned_moss_loss(self):
        # Exercise the real reduction and target without CUDA module initialization.
        import ast
        import os
        import torch
        root = Path(os.environ.get('AI_TOOLKIT_ROOT', '/tmp/lab-ai-toolkit-upstream')) / 'extensions_built_in'
        if not root.exists():
            self.skipTest('pinned upstream checkout not installed')

        def method(path, name):
            fn = next(n for n in ast.walk(ast.parse((root / path).read_text()))
                      if isinstance(n, ast.FunctionDef) and n.name == name)
            scope = {'torch': torch, 'DTO': SimpleNamespace, 'get_torch_dtype': lambda _: torch.float32}
            exec('from __future__ import annotations\n' + ast.unparse(fn), scope)
            return scope[name]

        class Config:
            target_noise_multiplier = pred_scaler = 1.
            def __getattr__(self, name):
                return None

        class Moss:
            is_flow_matching = True
            prediction_type = 'epsilon'
            get_loss_target = method('diffusion_models/moss_image/moss_image.py', 'get_loss_target')

            def scale_loss(self, loss):
                return loss

        class Pinned:
            calculate_loss = method('sd_trainer/SDTrainer.py', 'calculate_loss')
            sd = Moss()
            device_torch = 'cpu'
            dfe = adapter = None
            train_config = Config()
        self.check_loss(Pinned)

    def check_loss(self, base):
        import torch
        from PIL import Image
        from contract import sha256

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / 'masks').mkdir()
            path = run / 'masks/a.png'
            mask = Image.new('L', (48, 16))
            mask.paste(255, (16, 0, 32, 16))
            mask.save(path)
            file = SimpleNamespace(path='a.jpg', scale_to_width=48, scale_to_height=16,
                                   crop_x=16, crop_y=0, crop_width=32, crop_height=16,
                                   flip_x=False, flip_y=False)
            cls = make_trainer(base, run, 'f' * 64, 2, 5, lambda: False, print,
                               masks={'a.jpg': sha256(path), 'b.jpg': None})
            pred = torch.tensor([2., 9.]).repeat(1, 128, 1, 1).requires_grad_()
            trainer = cls()
            noise = torch.zeros_like(pred)
            batch = SimpleNamespace(file_items=[file], mask_tensor=None, get_is_reg_list=lambda: [False],
                                    loss_multiplier_list=[1], latents=noise)

            def loss():
                return trainer.calculate_loss(noise_pred=pred, batch=batch, mask_multiplier=1., noise=noise,
                                              noisy_latents=noise, timesteps=torch.tensor([1]))
            result = loss()
            result.backward()
            self.assertEqual(result.item(), 4.)
            self.assertEqual(pred.grad[..., 1].abs().sum().item(), 0.)
            self.assertGreater(pred.grad[..., 0].sum().item(), 0.)
            file.path = 'b.jpg'
            self.assertEqual(loss().item(), 42.5)
            file.path = 'a.jpg'
            path.unlink()
            with self.assertRaises(OSError):
                loss()
