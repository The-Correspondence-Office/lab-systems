import copy
from pathlib import Path
import unittest

import contract as c
import previews
import test_contract


class PreviewConfigTests(unittest.TestCase):
    def test_old_exact_identity_fixture_and_disabled_nonzero_steps(self):
        params = c.validate_params({'name': 'legacy', 'dataset': 'a' * 32})
        self.assertEqual([], params['preview_prompts'])
        self.assertEqual(0, params['preview_steps'])
        config = c.normalized_config(params)
        self.assertNotIn('preview_prompts', config)
        self.assertNotIn('preview_steps', config)
        identity = {'config': config, 'dataset': 'a' * 32, 'snapshot_sha256': 'b' * 64,
                    'assets': {}, 'toolkit_revision': c.REVISION, 'adapter_version': 1,
                    'network': 'lora', 'optimizer': 'adamw', 'lr_scheduler': 'constant'}
        self.assertEqual('98875a86f6ddf900bb9ec7c52939387b65c63d5620c9ea59959605cc08972535',
                         c.fingerprint(identity))
        self.assertEqual(12, c.normalized_config({**params, 'preview_steps': 12})['preview_steps'])

    def test_bounded_prompts_steps_and_checkpoint_count(self):
        base = {'name': 'run', 'dataset': 'a' * 32}
        for prompts in ([], ['hi'], ['🙂' * 2000] * 4, ['a\r\nb\t --w 64']):
            c.validate_params({**base, 'preview_prompts': prompts})
        for prompts in (None, 'hello', [''], [' \t\n'], ['x'] * 5, [1], ['x' * 2001],
                        ['bad\x00'], ['bad\x7f'], ['bad\ud800']):
            with self.subTest(prompts=repr(prompts)), self.assertRaises(ValueError):
                c.validate_params({**base, 'preview_prompts': prompts})
        for steps in (0, 1, 50, 100):
            c.validate_params({**base, 'preview_steps': steps})
        for steps in (-1, 101, True, 1.5, None):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                c.validate_params({**base, 'preview_steps': steps})
        c.validate_params({**base, 'steps': 20000, 'save_every': 1})
        c.validate_params({**base, 'steps': 100, 'save_every': 1, 'preview_prompts': ['hi']})
        with self.assertRaisesRegex(ValueError, '100'):
            c.validate_params({**base, 'steps': 101, 'save_every': 1, 'preview_prompts': ['hi']})


class PreviewSnapshotTests(unittest.TestCase):
    setUp = test_contract.SnapshotTests.setUp
    save = test_contract.SnapshotTests.save

    def test_legacy_and_new_snapshot_config_and_raw_hash(self):
        before = c.load_snapshot(self.root, self.id)
        self.assertEqual('07d00c0c01bf87b5966fdc7085300bde751cfeb9d2a8a59d16a7257657ba60c4', before['sha256'])
        self.assertNotIn('preview_prompts', before['config'])
        self.manifest['config']['preview_prompts'] = []
        self.manifest['config']['preview_steps'] = 0
        self.save()
        explicit = c.load_snapshot(self.root, self.id)
        self.assertEqual(before['config'], explicit['config'])
        self.assertNotEqual(before['sha256'], explicit['sha256'])
        self.manifest['config'].update(preview_prompts=['literal --w 64'], preview_steps=10)
        self.save()
        self.assertEqual(['literal --w 64'], c.load_snapshot(self.root, self.id)['config']['preview_prompts'])
        original = copy.deepcopy(self.manifest)
        for change in ({'preview_prompts': ['']}, {'preview_steps': 101},
                       {'steps': 20000, 'save_every': 1}):
            self.manifest = copy.deepcopy(original)
            self.manifest['config'].update(change)
            self.save()
            with self.assertRaises(ValueError):
                c.load_snapshot(self.root, self.id)


class AlphaConfigTests(unittest.TestCase):
    base = {'name': 'run', 'dataset': 'a' * 32}

    def test_omitted_alpha_keeps_legacy_identity_and_equals_rank(self):
        params = c.validate_params(self.base)
        self.assertNotIn('alpha', c.normalized_config(params))
        network = c.toolkit_config(params, Path('/r/x'), {'transformer': 't', 'text_encoder': 'e', 'vae': 'v'})['config']['process'][0]['network']
        self.assertEqual(params['rank'], network['linear_alpha'])

    def test_explicit_alpha_reaches_toolkit_and_identity(self):
        params = c.validate_params({**self.base, 'rank': 32, 'alpha': 16})
        self.assertEqual(16, c.normalized_config(params)['alpha'])
        network = c.toolkit_config(params, Path('/r/x'), {'transformer': 't', 'text_encoder': 'e', 'vae': 'v'})['config']['process'][0]['network']
        self.assertEqual((32, 16), (network['linear'], network['linear_alpha']))
        for alpha in (-1, 129, 1.5, True):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                c.validate_params({**self.base, 'alpha': alpha})


class CaptionDropoutTests(unittest.TestCase):
    base = {'name': 'run', 'dataset': 'a' * 32}
    paths = {'transformer': 't', 'text_encoder': 'e', 'vae': 'v'}

    def dataset(self, params):
        return c.toolkit_config(params, Path('/r/x'), self.paths)['config']['process'][0]['datasets'][0]

    def test_omitted_rate_keeps_legacy_identity_and_zero_dropout(self):
        params = c.validate_params(self.base)
        self.assertNotIn('caption_dropout', c.normalized_config(params))
        self.assertEqual(0, self.dataset(params)['caption_dropout_rate'])

    def test_rate_reaches_toolkit_and_identity(self):
        params = c.validate_params({**self.base, 'caption_dropout': 0.05})
        self.assertEqual(0.05, c.normalized_config(params)['caption_dropout'])
        self.assertEqual(0.05, self.dataset(params)['caption_dropout_rate'])
        for rate in (-0.1, 0.31, True, 'x'):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                c.validate_params({**self.base, 'caption_dropout': rate})


class PreviewFidelityTests(unittest.TestCase):
    base = {'name': 'run', 'dataset': 'a' * 32, 'preview_prompts': ['a cat', 'tok dog'], 'trigger': 'tok',
            'steps': 4, 'save_every': 2, 'resolution': 512, 'seed': 7}

    def test_bounds_and_legacy_identity(self):
        for extra in ({'preview_cfg': 0}, {'preview_cfg': 10}, {'preview_strengths': [1, 1.4]},
                      {'preview_strengths': [0.5, 1, 2]}, {'preview_aspect': '3:4'},
                      {'preview_strengths': [1, 1.4], 'steps': 100, 'save_every': 2}):
            c.validate_params({**self.base, **extra})
        for extra in ({'preview_cfg': 0.5}, {'preview_cfg': 10.5}, {'preview_strengths': [0]},
                      {'preview_strengths': [2.5]}, {'preview_strengths': [1, 1]}, {'preview_strengths': [0.5, 1, 1.5, 2]},
                      {'preview_strengths': ['1']}, {'preview_aspect': '1:1'}, {'preview_aspect': '5:4'},
                      {'preview_strengths': [1, 1.4], 'steps': 101, 'save_every': 1}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                c.validate_params({**self.base, **extra})
        config = c.normalized_config(c.validate_params(self.base))
        self.assertFalse({'preview_cfg', 'preview_strengths', 'preview_aspect'} & set(config))

    def test_preview_size_matches_backend_table(self):
        for aspect, resolution, size in (('', 1024, (1024, 1024)), ('3:4', 1024, (880, 1184)), ('9:16', 1024, (768, 1360)),
                                         ('2:3', 1024, (832, 1248)), ('16:9', 512, (688, 384))):
            self.assertEqual(size, previews.preview_size({'resolution': resolution, 'preview_aspect': aspect}))

    def test_checkpoint_sets_render_each_prompt_per_strength(self):
        config = c.validate_params({**self.base, 'preview_cfg': 2, 'preview_strengths': [1, 1.4], 'preview_aspect': '3:4'})
        baseline, checkpoint = previews.settings(config, 0), previews.settings(config, 2)
        self.assertEqual((448, 592, 2, 0), (baseline['width'], baseline['height'], baseline['guidance_scale'], baseline['lora_strength']))
        self.assertEqual([0, 0], [i['lora_strength'] for i in baseline['images']])
        self.assertEqual([(7, 1, '0.png'), (7, 1.4, '1.png'), (8, 1, '2.png'), (8, 1.4, '3.png')],
                         [(i['seed'], i['lora_strength'], i['file']) for i in checkpoint['images']])
        self.assertEqual(1, checkpoint['lora_strength'])
        legacy = previews.settings(c.validate_params(self.base), 2)
        self.assertNotIn('lora_strength', legacy['images'][0])

    def test_prompt_indexes_follow_image_order(self):
        config = c.validate_params({**self.base, 'preview_strengths': [1, 1.4]})
        self.assertEqual([0, 1], previews.prompt_indexes(config, 0))
        self.assertEqual([0, 0, 1, 1], previews.prompt_indexes(config, 2))
        self.assertEqual([0, 1], previews.prompt_indexes(c.validate_params(self.base), 2))


class AdvertisedSchemaTests(unittest.TestCase):
    def test_params_schema_uses_only_json_schema_types(self):
        # The backend compiles PARAMS as JSON Schema when the worker registers.
        types = {'array', 'boolean', 'integer', 'null', 'number', 'object', 'string'}
        def walk(node):
            if isinstance(node, dict):
                if 'type' in node and isinstance(node['type'], str):
                    self.assertIn(node['type'], types, node)
                for value in node.values():
                    walk(value)
        walk(c.PARAMS)
