"""Krea contract tests: no downloads, model allocation, or CUDA required."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import krea_contract as k
import contract as shared
import previews


class ContractTests(unittest.TestCase):
    def test_raw_only_strict_defaults_and_preview_settings(self):
        config = k.validate_params({'name': 'test', 'dataset': 'a' * 32, 'preview_prompts': ['cat']})
        self.assertEqual('krea2', config['base'])
        self.assertEqual((52, 4.5, 0), tuple(previews.settings(config, 0)[key]
                         for key in ('inference_steps', 'guidance_scale', 'lora_strength')))
        self.assertEqual(1, previews.settings(config, 1000)['lora_strength'])
        for base in ('sft', 'base', 'flux', 'krea', 'turbo', 'krea2-turbo'):
            with self.subTest(base=base), self.assertRaises(ValueError):
                k.validate_params({**config, 'base': base})
        for extra in ({'model_kwargs': {}}, {'steps': True}, {'preview_prompts': ['']},
                      {'steps': 101, 'save_every': 1}, {'preview_steps': 101}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                k.validate_params({**config, **extra})
        moss = shared.validate_params({'name': 'old', 'dataset': 'a' * 32, 'preview_prompts': ['cat']})
        self.assertEqual((50, 3), tuple(previews.settings(moss, 0)[key]
                                      for key in ('inference_steps', 'guidance_scale')))

    def test_manifest_is_stdlib_only(self):
        result = subprocess.run([sys.executable, '-c',
            'import json,sys,labworker; from krea_train_worker import KreaTrainWorker; '
            'print(json.dumps(labworker.manifest(KreaTrainWorker))); '
            'assert not any(m in sys.modules for m in ("torch","toolkit","krea_model","sampling"))'],
            env=os.environ, capture_output=True, text=True, check=True)
        manifest = json.loads(result.stdout)
        self.assertEqual('krea-train', manifest['worker'])
        self.assertEqual(('krea.train', 'lora', []), tuple(manifest['kinds'][0][key]
                         for key in ('id', 'output', 'inputs')))
        self.assertEqual(['krea2'], manifest['kinds'][0]['params']['properties']['base']['enum'])

    def test_direct_child_enforces_offline_before_any_heavy_import(self):
        subprocess.run([sys.executable, '-c',
            'import os,sys; os.environ["HF_HUB_OFFLINE"]="0"; import krea_trainer; '
            'from supervisor import OFFLINE_ENV; '
            'assert all(os.environ[k]==v for k,v in OFFLINE_ENV.items()); '
            'assert not any(m in sys.modules for m in ("torch","numpy","toolkit","diffusers"))'],
            capture_output=True, text=True, check=True)

    def test_fixed_native_toolkit_config(self):
        params = k.validate_params({'name': 'test', 'dataset': 'a' * 32})
        paths = dict(transformer='/models/raw', text_encoder='/models/te', vae='/models/vae',
                     bundle='/models/krea2-training')
        process = k.toolkit_config(params, Path('/run/1'), paths, 3)['config']['process'][0]
        self.assertEqual('lab_krea', process['type'])
        self.assertEqual({'type': 'lora', 'linear': 16, 'linear_alpha': 16}, process['network'])
        train = process['train']
        self.assertEqual(('linear', 1, 'bf16', 3), tuple(train[key] for key in
                         ('timestep_type', 'batch_size', 'dtype', 'start_step')))
        for key in ('gradient_checkpointing', 'cache_text_embeddings', 'unload_text_encoder', 'disable_sampling'):
            self.assertTrue(train[key])
        self.assertFalse(train['train_text_encoder'])
        self.assertTrue(process['datasets'][0]['cache_latents_to_disk'])
        model = process['model']
        self.assertEqual(('krea2', 'convrot8', 'float8_e4m3fn'),
                         tuple(model[key] for key in ('arch', 'qtype', 'qtype_te')))
        self.assertNotIn('te_name_or_path', model)
        self.assertNotIn('assistant_lora_path', model)
        self.assertEqual({'text_encoder_path': '/models/te', 'vae_path': '/models/vae',
                          'schedule_y1': .5, 'schedule_y2': 1.15,
                          'schedule_min_res': 256, 'schedule_max_res': 1280}, model['model_kwargs'])
        self.assertEqual('krea2-native-comfy-convrot-v1', k.LOADER_IDENTITY)


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.weights = {key: (name, 4, shared.fingerprint(key))
                        for key, (name, size, digest) in k.WEIGHTS.items()}
        self.metadata = {name: (4, '') for name in k.METADATA}
        for key, (name, _, _) in self.weights.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'data')
            self.weights[key] = (name, 4, shared.sha256(path))
        self.bundle = self.root / 'krea2-training'
        self.files = {}
        for name in (*self.metadata, *k.LICENSE_FILES):
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'meta')
            record = {'size': 4, 'sha256': shared.sha256(path)}
            self.files[name] = record
            if name in self.metadata:
                self.metadata[name] = (4, record['sha256'])
        self.lock = {'sources': copy.deepcopy(k.SOURCES), 'files': self.files}
        self.save()
        for name, value in (('WEIGHTS', self.weights), ('METADATA', self.metadata)):
            p = patch.object(k, name, value)
            p.start()
            self.addCleanup(p.stop)

    def save(self):
        (self.bundle / 'manifest.json').write_text(json.dumps(self.lock))

    def test_identity_is_explicit_and_weight_hash_is_verified_not_only_length(self):
        paths = k.assets(self.root, 'krea2')
        self.assertEqual(k.LOADER_IDENTITY, paths['loader'])
        self.assertEqual({'transformer', 'text_encoder', 'vae'}, set(paths['weights']))
        self.assertEqual(self.weights['transformer'][2], paths['weights']['transformer']['sha256'])
        k.verify_weights(paths)
        (self.root / self.weights['transformer'][0]).write_bytes(b'DATA')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            k.verify_weights(k.assets(self.root, 'krea2'))

    def test_pins_metadata_licenses_and_paths_fail_closed(self):
        for mutate in (lambda: self.lock['sources']['weights'].update(revision='main'),
                       lambda: self.lock['files'].pop('qwen3vl/config.json'),
                       lambda: self.lock['files'].pop(k.LICENSE_FILES[0]),
                       lambda: self.lock['files'].update({'../escape': {'size': 4, 'sha256': 'f'*64}}),
                       lambda: self.lock['files']['qwen3vl/config.json'].update(sha256='f'*64)):
            original = copy.deepcopy(self.lock)
            mutate(); self.save()
            with self.assertRaises(ValueError):
                k.assets(self.root, 'krea2')
            self.lock = original
        self.save()
        path = self.bundle / 'qwen3vl/config.json'
        path.write_bytes(b'META')
        with self.assertRaises(ValueError):
            k.assets(self.root, 'krea2')
        path.unlink(); path.symlink_to(self.root / self.weights['vae'][0])
        with self.assertRaisesRegex(ValueError, 'symlink'):
            k.assets(self.root, 'krea2')

    def test_http_asset_checks_do_not_stream_twenty_gigabytes_per_poll(self):
        digest = shared.sha256
        reads = []
        def checked(path):
            reads.append(path)
            return digest(path)
        with patch.object(shared, 'sha256', side_effect=checked):
            paths = k.assets(self.root, 'krea2')
            self.assertTrue(all(path.is_relative_to(self.bundle.resolve()) for path in reads))
            reads.clear()
            k.verify_weights(paths)
            self.assertEqual(3, len(reads))
