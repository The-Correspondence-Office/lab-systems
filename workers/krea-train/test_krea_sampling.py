"""Krea uses MOSS's atomic sampler and state preservation, with native prompt checks."""
import unittest
import math
from types import SimpleNamespace
from unittest.mock import Mock

import test_sampling as moss_tests
from test_krea_model import template, upstream_namespace
from krea_sampling import KreaToolkitPreview


@unittest.skipUnless(moss_tests.HAS_TORCH, 'optional CPU torch sampler tests')
class KreaSamplingTests(moss_tests.SamplingTests):
    def setUp(self):
        super().setUp()
        self.config['base'] = 'krea2'
        self.sd.max_text_length = 512
        self.template = template()
        self.tokenized = []
        def tokenize(text=None, **kwargs):
            self.assertFalse(kwargs.get('truncation', False))
            self.tokenized.append(text[0])
            # Approximate one character/token but count the actual fixed prefix as 34.
            prefix = self.template.PROMPT_TEMPLATE_ENCODE_PREFIX
            length = 34 + len(text[0][len(prefix):]) if text[0].startswith(prefix) else 4
            return {'input_ids': [list(range(length))]}
        self.sd.tokenizer = self.sd.processor = tokenize
        self.preview = KreaToolkitPreview(self.run, 'f' * 64, self.config,
                                         runtime=self.preview.rt, template=self.template)

    def test_literal_flags_cached_before_encoder_unload_and_baseline_no_lora_after_resume(self):
        self.config['preview_steps'] = 0
        rng = self.rng_state()
        self.preview.cache(self.trainer)
        self.assert_rng_equal(rng)
        self.assertEqual(['TAG, literal --w 64 --m 7 --ctrl /private --seed 1', '', 'TAG present', ''], self.sd.encoded)
        self.assertEqual(self.template.PROMPT_TEMPLATE_ENCODE_PREFIX + self.sd.encoded[0], self.tokenized[0])
        self.assertEqual(self.template.PROMPT_TEMPLATE_ENCODE_SUFFIX, self.tokenized[1])
        self.sd.encoder_loaded = False
        self.preview.ensure(self.trainer, 0)
        self.assert_rng_equal(rng)
        self.assertEqual([], self.network.loads)
        for config, weight in self.sd.generated:
            self.assertEqual((52, 4.5, 0), (config.num_inference_steps, config.guidance_scale, config.network_multiplier))
        self.assertEqual(0.75, self.network.multiplier)
        self.assertFalse(self.network.is_active)

    def test_token_cap_includes_chat_template_and_trigger_and_checks_cancel_per_encode(self):
        # Include suffix in the conditioning budget, not just raw prompt characters.
        self.preview.validate_prompt(self.sd, 'x' * 508)
        with self.assertRaisesRegex(ValueError, 'token'):
            self.preview.validate_prompt(self.sd, 'x' * 509)
        self.sd.max_text_length = 30
        with self.assertRaisesRegex(ValueError, 'token'):
            self.preview.cache(self.trainer)
        self.assertEqual([], self.sd.encoded)
        self.sd.max_text_length = 512
        encode = self.sd.encode_prompt
        def cancel(prompt):
            result = encode(prompt)
            self.stop = True
            return result
        self.sd.encode_prompt = cancel
        with self.assertRaises(moss_tests.TrainingStopped):
            self.preview.cache(self.trainer)
        self.assertEqual(1, len(self.sd.encoded))

    def test_native_cfg_subtracts_one_and_no_second_model_is_loaded(self):
        ns = upstream_namespace('extensions_built_in/diffusion_models/krea2/krea2.py', {'Krea2Model'},
            {'QwenImageVAEHolderMixin': type('VAE', (), {}), 'BaseModel': type('Base', (), {}),
             'torch': moss_tests.torch})
        # This native class also references module constants in its class body.
        # The method itself only needs the provided torch namespace.
        native = ns['Krea2Model']
        sd = SimpleNamespace(model=SimpleNamespace(device=moss_tests.torch.device('cpu'), to=Mock()),
                             device_torch='cpu', get_bucket_divisibility=lambda: 16, is_edit=False)
        cfg = SimpleNamespace(width=512, height=512, guidance_scale=4.5,
                              num_inference_steps=52, latents=None)
        pipeline = Mock(return_value=['image'])
        self.assertEqual('image', native.generate_single_image(sd, pipeline, cfg, 'positive', 'negative', 'rng', {}))
        self.assertEqual(3.5, pipeline.call_args.kwargs['guidance_scale'])
        self.assertEqual('negative', pipeline.call_args.kwargs['unconditional_embeds'])

    def test_raw_resolution_schedule_mu_at_512_and_euler_steps(self):
        import math
        torch = moss_tests.torch
        ns = upstream_namespace('extensions_built_in/diffusion_models/krea2/src/pipeline.py',
                                 {'timesteps'}, {'torch': torch, 'math': math})
        steps = ns['timesteps'](1024, 52, 256, 6400, y1=.5, y2=1.15)
        self.assertEqual(53, len(steps))
        self.assertAlmostEqual(.58125, .5 + (1024-256) * (1.15-.5)/(6400-256))
        self.assertAlmostEqual(math.exp(.58125)/(math.exp(.58125)+1), steps[26], places=6)
        self.assertEqual((1, 0), (steps[0], steps[-1]))

    def test_actual_native_euler_loop_uses_encoded_negative_and_checks_every_denoise(self):
        torch = moss_tests.torch
        calls, hooks, decoded = [], [], []
        def predict(transformer, latents, t, features, mask, **kwargs):
            calls.append(float(features[0]))
            return torch.full_like(latents, float(features[0]))
        ns = upstream_namespace('extensions_built_in/diffusion_models/krea2/src/pipeline.py',
            {'timesteps', 'Krea2Pipeline'}, {'torch': torch, 'math': math,
             'pad_text_features': lambda features, *args: (features[0], None),
             'predict_velocity': predict, 'Image': SimpleNamespace(fromarray=lambda a: a)})
        def decode(latents, **kwargs):
            decoded.append(latents.clone())
            return latents
        model = SimpleNamespace(device_torch='cpu', torch_dtype=torch.float32, patch_size=2,
            vae_scale_factor=8, kv_cache=False, sample_step_hook=True,
            transformer=SimpleNamespace(config=SimpleNamespace(channels=3)),
            model_config=SimpleNamespace(model_kwargs={'schedule_y1': .5, 'schedule_y2': 1.15,
                'schedule_min_res': 256, 'schedule_max_res': 1280}),
            decode_latents=decode, _emit_sample_step=lambda x0, i, n: hooks.append((i, n)))
        pipeline = ns['Krea2Pipeline'](model)
        kwargs = dict(conditional_embeds=SimpleNamespace(text_embeds=[torch.tensor([2.])]),
            unconditional_embeds=SimpleNamespace(text_embeds=[torch.tensor([1.])]),
            height=512, width=512, num_inference_steps=3, guidance_scale=3.5,
            latents=torch.zeros(1, 3, 64, 64))
        pipeline(**kwargs)
        self.assertEqual([2., 1.] * 3, calls)
        self.assertEqual([(0, 3), (1, 3), (2, 3)], hooks)
        self.assertTrue(torch.allclose(decoded[0], torch.full_like(decoded[0], -5.5)))
        def cancel(*args):
            raise moss_tests.TrainingStopped()
        model._emit_sample_step = cancel
        with self.assertRaises(moss_tests.TrainingStopped):
            pipeline(**kwargs)
        self.assertEqual(1, len(decoded))
        self.assertEqual([2., 1.] * 4, calls)

    def test_actual_native_advanced_embedding_cache_survives_encoder_unload(self):
        torch = moss_tests.torch
        cls = upstream_namespace('toolkit/advanced_prompt_embeds.py', {'AdvancedPromptEmbeds'},
                                 {'torch': torch})['AdvancedPromptEmbeds']
        encoded = []
        def encode(prompt):
            self.assertTrue(self.sd.encoder_loaded)
            encoded.append(prompt)
            return cls(text_embeds=[torch.ones(4, 12 * 2)])
        self.sd.encode_prompt = encode
        self.preview.cache(self.trainer)
        self.assertEqual(4, len(encoded))
        self.sd.encoder_loaded = False
        self.preview.ensure(self.trainer, 0)
        for pair in self.sd.sample_prompts_cache:
            for value in pair.values():
                self.assertEqual((4, 24), value.text_embeds[0].shape)
                self.assertEqual('cpu', value.text_embeds[0].device.type)
