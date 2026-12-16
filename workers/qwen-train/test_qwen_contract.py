"""Qwen-Image 2.1 contract tests: no downloads, model allocation, or CUDA required."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import qwen_contract as q
import contract as shared
import previews


class ContractTests(unittest.TestCase):
    def test_base_only_and_official_preview_defaults(self):
        config = q.validate_params({'name': 'test', 'dataset': 'a' * 32, 'preview_prompts': ['cat']})
        self.assertEqual('qwen2', config['base'])
        self.assertEqual((40, 1, 0), tuple(previews.settings(config, 0)[key]
                         for key in ('inference_steps', 'guidance_scale', 'lora_strength')))
        for base in ('sft', 'krea2', 'qwen2-turbo', 'turbo'):
            with self.subTest(base=base), self.assertRaises(ValueError):
                q.validate_params({**config, 'base': base})

    def test_manifest_is_stdlib_only(self):
        result = subprocess.run([sys.executable, '-c',
            'import json,sys,labworker; from qwen_train_worker import QwenTrainWorker; '
            'print(json.dumps(labworker.manifest(QwenTrainWorker))); '
            'assert not any(m in sys.modules for m in ("torch","toolkit","qwen_model","sampling"))'],
            env=os.environ, capture_output=True, text=True, check=True)
        kind = json.loads(result.stdout)['kinds'][0]
        self.assertEqual(('qwen.train', 'Qwen-Image 2.1 · train LoRA', 'lora', []),
                         tuple(kind[key] for key in ('id', 'title', 'output', 'inputs')))
        self.assertEqual(['qwen2'], kind['params']['properties']['base']['enum'])

    def test_direct_child_enforces_offline_before_any_heavy_import(self):
        subprocess.run([sys.executable, '-c',
            'import os,sys; os.environ["HF_HUB_OFFLINE"]="0"; import qwen_trainer; '
            'from supervisor import OFFLINE_ENV; '
            'assert all(os.environ[k]==v for k,v in OFFLINE_ENV.items()); '
            'assert not any(m in sys.modules for m in ("torch","numpy","toolkit","diffusers"))'],
            capture_output=True, text=True, check=True)

    def test_toolkit_config_keeps_shipped_int8_and_base_schedule(self):
        params = q.validate_params({'name': 'test', 'dataset': 'a' * 32})
        paths = dict(transformer='/models/dit', text_encoder='/models/te', vae='/models/vae')
        process = q.toolkit_config(params, Path('/run/1'), paths, 3)['config']['process'][0]
        self.assertEqual('lab_qwen', process['type'])
        self.assertEqual({'type': 'lora', 'linear': 16, 'linear_alpha': 16}, process['network'])
        self.assertEqual(('shift', 3), (process['train']['timestep_type'], process['train']['start_step']))
        self.assertEqual({'name_or_path': '/models/dit', 'arch': 'qwen_image_2',
                          'quantize': True, 'qtype': 'convrot8', 'quantize_te': True, 'qtype_te': 'convrot8',
                          'low_vram': True, 'compile': False,
                          'model_kwargs': {'turbo': False, 'rgba': False,
                                           'text_encoder_path': '/models/te', 'vae_path': '/models/vae'}},
                         process['model'])


class AssetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        weights, metadata, files = {}, {}, {}
        for key, (name, _, _) in q.WEIGHTS.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(key.encode())
            weights[key] = (name, path.stat().st_size, shared.sha256(path))
        self.bundle = self.root / 'qwen2-training'
        for name in (*q.METADATA, *q.LICENSE_FILES):
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            files[name] = {'size': path.stat().st_size, 'sha256': shared.sha256(path)}
            if name in q.METADATA:
                metadata[name] = (files[name]['size'], files[name]['sha256'])
        self.lock = {'sources': copy.deepcopy(q.SOURCES), 'files': files}
        self.save()
        for name, value in (('WEIGHTS', weights), ('METADATA', metadata)):
            patcher = patch.object(q, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def save(self):
        (self.bundle / 'manifest.json').write_text(json.dumps(self.lock))

    def test_lengths_and_bundle_on_poll_full_weight_hashes_on_prepare(self):
        paths = q.assets(self.root, 'qwen2')
        self.assertEqual((q.LOADER_IDENTITY, str(self.bundle.resolve())), (paths['loader'], paths['bundle']))
        self.assertEqual({'transformer', 'text_encoder', 'vae'}, set(paths['weights']))
        q.verify_weights(paths)
        Path(paths['vae']).write_bytes(b'VAE')
        paths = q.assets(self.root, 'qwen2')  # same length: the poll check still passes
        with self.assertRaisesRegex(ValueError, 'checksum'):
            q.verify_weights(paths)

    def test_pins_metadata_and_licenses_fail_closed(self):
        for mutate in (lambda lock: lock['sources']['qwen-image-2.1'].update(revision='main'),
                       lambda lock: lock['files'].pop('processor/tokenizer.json'),
                       lambda lock: lock['files'].pop(q.LICENSE_FILES[0]),
                       lambda lock: lock['files']['vae/config.json'].update(sha256='f' * 64)):
            with self.subTest(mutate=mutate):
                original = copy.deepcopy(self.lock)
                mutate(self.lock)
                self.save()
                with self.assertRaises(ValueError):
                    q.assets(self.root, 'qwen2')
                self.lock = original
                self.save()
        (self.bundle / 'processor/tokenizer.json').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            q.assets(self.root, 'qwen2')
        with self.assertRaises(ValueError):
            q.assets(self.root, 'krea2')


if __name__ == '__main__':
    unittest.main()
