"""CPU tests of the child sampler; torch is optional, never needed by the worker manifest."""
import importlib.util
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import checkpoints as ck
from contract import validate_params
from trainer import TrainingStopped
from test_previews import png

HAS_TORCH = all(importlib.util.find_spec(name) for name in ('torch', 'numpy', 'safetensors'))
if HAS_TORCH:
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

import sampling


@unittest.skipUnless(HAS_TORCH, 'optional CPU torch sampler tests')
class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.config = validate_params({'name': 'test', 'dataset': 'a' * 32, 'resolution': 512,
            'steps': 4, 'save_every': 2, 'preview_steps': 2, 'trigger': 'TAG',
            'preview_prompts': ['literal --w 64 --m 7 --ctrl /private --seed 1', 'TAG present']})
        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([1.234567]))
                self.multiplier = 0.75
                self.is_active = False
                self.can_merge_in = False
                self.is_merged_in = False
                self.loads = []
            def load_weights(self, path):
                self.loads.append(path)
                self.load_state_dict(load_file(path))
            def get_state_dict(self, dtype):
                return {k: v.detach().cpu().to(dtype) for k, v in self.state_dict().items()}
        self.network = Network()
        self.optimizer = torch.optim.Adam(self.network.parameters())
        self.network.weight.sum().backward()
        self.optimizer.step()
        self.network.weight.grad = torch.tensor([0.37])
        saved = self.network.get_state_dict(dtype=torch.bfloat16)
        def writer(folder):
            save_file(saved, folder / 'adapter.safetensors')
            torch.save(self.optimizer.state_dict(), folder / 'optimizer.pt')
        self.checkpoint = ck.publish(self.run, 'f' * 64, 2, writer)
        self.saved = saved['weight'].float().clone()
        self.sd = self.fake_sd()
        self.stop = False
        def check_stop():
            if self.stop:
                raise TrainingStopped()
        self.trainer = SimpleNamespace(sd=self.sd, check_stop=check_stop,
                                      ensure_params_requires_grad=self.ensure_grad)
        class Config:
            def __init__(self, **kwargs):
                assert kwargs['prompt'] == '', 'never parse literal user flags'
                self.__dict__.update(kwargs)
                self.ctrl_img = None
        runtime = SimpleNamespace(torch=torch, np=np, config=Config, unwrap=lambda x: x,
            load_file=load_file)
        self.preview = sampling.ToolkitPreview(self.run, 'f' * 64, self.config, runtime=runtime)

    def ensure_grad(self, force):
        self.assertTrue(force)
        self.network.weight.requires_grad_(True)

    def fake_sd(self):
        outer = self
        class SD:
            def __init__(self):
                self.network = outer.network
                self.sample_step_hook = 'original-hook'
                self.sample_prompts_cache = None
                self.max_text_length = 4096
                self.encoded = []
                self.generated = []
                self.cache_seen = []
                self.device_state = None
                self.restores = 0
                self.unwrapped = 0
                self.fail = False
                self.cancel = False
                self.encoder_loaded = True
            def _chat(self, prompt):
                return '<chat>' + prompt
            def tokenizer(self, prompt, **kwargs):
                assert kwargs['truncation'] is False
                return {'input_ids': list(range(len(prompt)))}
            def encode_prompt(self, prompt):
                assert self.encoder_loaded
                self.encoded.append(prompt)
                torch.rand(1)
                return torch.tensor([len(prompt)], dtype=torch.float32)
            def _install_sample_step_hooks(self, pipeline):
                def unwrap():
                    self.unwrapped += 1
                return unwrap
            def restore_device_state(self):
                self.restores += 1
                self.device_state = None
            def generate_images(self, configs):
                self.network.eval()
                self.device_state = {'before': 'generate'}
                unwrap = self._install_sample_step_hooks(None)
                for index, config in enumerate(configs):
                    # Like Toolkit: the prompt cache is read by image position.
                    self.cache_seen.append(self.sample_prompts_cache[index]['conditional'].item())
                    self.network.multiplier = config.network_multiplier
                    self.network.is_active = True
                    self.network.weight.requires_grad_(False)
                    random.random(); np.random.random(); torch.rand(1)
                    self.generated.append((config, self.network.weight.detach().clone()))
                    if self.cancel:
                        outer.stop = True
                    self.sample_step_hook(0, config.num_inference_steps, None)
                    if self.fail:
                        raise RuntimeError('generation failed')
                    Path(config.output_path).write_bytes(png(config.width, config.height))
                unwrap()
                self.restore_device_state()
        return SD()

    def rng_state(self):
        return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()

    def assert_rng_equal(self, before):
        after = self.rng_state()
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[1][0], after[1][0])
        self.assertTrue(np.array_equal(before[1][1], after[1][1]))
        self.assertEqual(before[1][2:], after[1][2:])
        self.assertTrue(torch.equal(before[2], after[2]))

    def test_literal_flags_cached_before_encoder_unload_and_baseline_no_lora_after_resume(self):
        rng = self.rng_state()
        self.preview.cache(self.trainer)
        self.assert_rng_equal(rng)
        self.assertEqual(['TAG, literal --w 64 --m 7 --ctrl /private --seed 1', '', 'TAG present', ''], self.sd.encoded)
        self.sd.encoder_loaded = False
        for pair in self.sd.sample_prompts_cache:
            self.assertEqual({'conditional', 'unconditional'}, set(pair))
            self.assertEqual('cpu', pair['conditional'].device.type)
        self.preview.ensure(self.trainer, 0)
        self.assert_rng_equal(rng)
        self.assertEqual([], self.network.loads)
        for index, (config, weight) in enumerate(self.sd.generated):
            self.assertEqual((512, 512, 2, 3, 0), (config.width, config.height,
                config.num_inference_steps, config.guidance_scale, config.network_multiplier))
            self.assertEqual(self.sd.encoded[index * 2], config.prompt)
            self.assertEqual(config.prompt, config.prompt_2)
            self.assertIsNone(config.ctrl_img)
            self.assertEqual(index + 42, config.seed)
        self.assertEqual('original-hook', self.sd.sample_step_hook)
        self.assertEqual(0.75, self.network.multiplier)
        self.assertFalse(self.network.is_active)

    def test_checkpoint_renders_each_prompt_per_strength_with_its_own_cached_prompt(self):
        self.config = self.preview.config = validate_params({**self.config, 'preview_strengths': [1, 1.4], 'preview_aspect': '3:4'})
        self.preview.cache(self.trainer)
        cache = self.sd.sample_prompts_cache
        first, second = self.sd.encoded[0], self.sd.encoded[2]
        self.preview.ensure(self.trainer, 2, self.checkpoint)
        self.assertEqual([(first, 1, 448, 592), (first, 1.4, 448, 592), (second, 1, 448, 592), (second, 1.4, 448, 592)],
                         [(c.prompt, c.network_multiplier, c.width, c.height) for c, _ in self.sd.generated])
        self.assertEqual([len(first), len(first), len(second), len(second)], self.sd.cache_seen)
        self.assertIs(cache, self.sd.sample_prompts_cache)

    def test_checkpoint_loads_serialized_bf16_then_restores_live_parameters_optimizer_grad_modes_rng(self):
        self.preview.cache(self.trainer)
        param = self.network.weight
        weight = param.detach().clone()
        grad = param.grad.clone()
        optimizer_state = self.optimizer.state_dict()['state'][0]
        original_moment = optimizer_state['exp_avg'].clone()
        rng = self.rng_state()
        self.preview.ensure(self.trainer, 2, self.checkpoint)
        self.assert_rng_equal(rng)
        self.assertEqual([str(self.checkpoint['path'] / 'adapter.safetensors')], self.network.loads)
        self.assertTrue(all(torch.equal(self.saved, w) for config, w in self.sd.generated))
        self.assertTrue(all(config.network_multiplier == 1 for config, w in self.sd.generated))
        self.assertIs(param, self.network.weight)
        self.assertTrue(torch.equal(weight, param.detach()))
        self.assertTrue(torch.equal(grad, param.grad))
        self.assertTrue(torch.equal(original_moment, optimizer_state['exp_avg']))
        self.assertTrue(param.requires_grad)
        self.assertTrue(self.network.training)
        self.assertFalse(self.network.is_active)
        self.assertEqual(0.75, self.network.multiplier)
        self.assertEqual('original-hook', self.sd.sample_step_hook)
        self.assertEqual(1, self.sd.unwrapped)
        self.assertIsNone(self.sd.device_state)
        self.preview.ensure(self.trainer, 2, self.checkpoint)
        self.assertEqual(2, len(self.sd.generated))

    def test_failure_and_cancellation_cleanup_without_partial_publication_or_checkpoint_loss(self):
        self.preview.cache(self.trainer)
        cache = self.sd.sample_prompts_cache
        for cancel in (False, True):
            self.stop = False
            self.sd.fail = not cancel
            self.sd.cancel = cancel
            weight = self.network.weight.detach().clone()
            rng = self.rng_state()
            with self.subTest(cancel=cancel), self.assertRaises(TrainingStopped if cancel else RuntimeError):
                self.preview.ensure(self.trainer, 2, self.checkpoint)
            self.assert_rng_equal(rng)
            self.assertTrue(torch.equal(weight, self.network.weight.detach()))
            self.assertFalse(self.network.is_active)
            self.assertEqual(0.75, self.network.multiplier)
            self.assertTrue(self.network.training)
            self.assertTrue(self.network.weight.requires_grad)
            self.assertIs(cache, self.sd.sample_prompts_cache)
            self.assertEqual('original-hook', self.sd.sample_step_hook)
            self.assertIsNone(self.sd.device_state)
            self.assertFalse((self.run / 'previews/000000002').exists())
            self.assertFalse(list((self.run / 'previews').glob('.partial-*')))
            self.assertEqual(2, ck.latest(self.run, 'f' * 64)['step'])
        self.assertEqual(2, self.sd.unwrapped)

    def test_loader_extra_keys_and_silent_mismatch_fail_closed_restore_live_weights(self):
        self.preview.cache(self.trainer)
        weight = self.network.weight.detach().clone()
        for load in (lambda path: {'unmatched': torch.ones(1)}, lambda path: None):
            self.network.load_weights = load
            with self.assertRaisesRegex(ValueError, 'adapter'):
                self.preview.ensure(self.trainer, 2, self.checkpoint)
            self.assertTrue(torch.equal(weight, self.network.weight.detach()))
        self.assertEqual([], self.sd.generated)

    def test_token_cap_includes_chat_template_and_trigger_and_checks_cancel_per_encode(self):
        self.sd.max_text_length = 30
        with self.assertRaisesRegex(ValueError, 'token'):
            self.preview.cache(self.trainer)
        self.assertEqual([], self.sd.encoded)
        self.sd.max_text_length = 4096
        encode = self.sd.encode_prompt
        def cancel(prompt):
            result = encode(prompt)
            self.stop = True
            return result
        self.sd.encode_prompt = cancel
        with self.assertRaises(TrainingStopped):
            self.preview.cache(self.trainer)
        self.assertEqual(1, len(self.sd.encoded))

    def test_never_merge_quantized_network(self):
        self.preview.cache(self.trainer)
        for attribute in ('can_merge_in', 'is_merged_in'):
            setattr(self.network, attribute, True)
            with self.assertRaisesRegex(ValueError, 'merge'):
                self.preview.ensure(self.trainer, 0)
            setattr(self.network, attribute, False)
        self.assertEqual([], self.sd.generated)

    def test_exact_pinned_config_class_cannot_parse_flags_or_emit_thumbnail_sidecars(self):
        import ast
        import os
        import time
        import previews
        path = Path(os.environ.get('AI_TOOLKIT_ROOT', '/tmp/lab-ai-toolkit-upstream')) / 'toolkit/config_modules.py'
        if not path.exists():
            self.skipTest('pinned upstream checkout not installed')
        # Execute the exact class, not the CUDA-initializing Toolkit module imports.
        node = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.ClassDef) and node.name == 'GenerateImageConfig')
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
        namespace = {'ImgExt': 'jpg', 'os': os, 'random': random, 'time': time}
        exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
        self.preview.rt.config = namespace['GenerateImageConfig']
        stage = self.run / 'test-stage'
        stage.mkdir()
        configs = self.preview.image_configs(self.trainer, stage, previews.settings(self.config, 0))
        class Image:
            def save(self, stream, format):
                assert format == 'PNG'
                stream.write(png())
        for index, config in enumerate(configs):
            self.assertEqual(self.config['preview_prompts'][index] if index else 'TAG, ' + self.config['preview_prompts'][index], config.prompt)
            self.assertEqual((512, 512, 0, index + 42), (config.width, config.height, config.network_multiplier, config.seed))
            self.assertIsNone(config.ctrl_img)
            self.assertIsNone(config.adapter_image_path)
            config.save_image_atomic(Image(), index)
            self.assertEqual(str(stage / f'{index}.png'), config.get_image_path(index))
        self.assertEqual({'0.png', '1.png'}, {file.name for file in stage.iterdir()})
