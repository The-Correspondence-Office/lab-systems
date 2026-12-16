"""Z-Image contract tests: no downloads, model allocation, or CUDA required."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import zimage_contract as z
import contract as shared
import previews


class ContractTests(unittest.TestCase):
    def test_turbo_only_and_turbo_preview_defaults(self):
        config = z.validate_params({'name': 'test', 'dataset': 'a' * 32, 'preview_prompts': ['cat']})
        self.assertEqual('zimage', config['base'])
        self.assertEqual((8, 1, 0), tuple(previews.settings(config, 0)[key]
                         for key in ('inference_steps', 'guidance_scale', 'lora_strength')))
        for base in ('sft', 'krea2', 'zimage-base', 'turbo'):
            with self.subTest(base=base), self.assertRaises(ValueError):
                z.validate_params({**config, 'base': base})

    def test_manifest_is_stdlib_only(self):
        result = subprocess.run([sys.executable, '-c',
            'import json,sys,labworker; from zimage_train_worker import ZImageTrainWorker; '
            'print(json.dumps(labworker.manifest(ZImageTrainWorker))); '
            'assert not any(m in sys.modules for m in ("torch","toolkit","zimage_model","sampling"))'],
            env=os.environ, capture_output=True, text=True, check=True)
        manifest = json.loads(result.stdout)
        self.assertEqual('zimage-train', manifest['worker'])
        self.assertEqual(('zimage.train', 'lora', []), tuple(manifest['kinds'][0][key]
                         for key in ('id', 'output', 'inputs')))
        self.assertEqual(['zimage'], manifest['kinds'][0]['params']['properties']['base']['enum'])

    def test_direct_child_enforces_offline_before_any_heavy_import(self):
        subprocess.run([sys.executable, '-c',
            'import os,sys; os.environ["HF_HUB_OFFLINE"]="0"; import zimage_trainer; '
            'from supervisor import OFFLINE_ENV; '
            'assert all(os.environ[k]==v for k,v in OFFLINE_ENV.items()); '
            'assert not any(m in sys.modules for m in ("torch","numpy","toolkit","diffusers"))'],
            capture_output=True, text=True, check=True)

    def test_toolkit_config_merges_adapter_and_keeps_everything_local(self):
        params = z.validate_params({'name': 'test', 'dataset': 'a' * 32})
        paths = dict(transformer='/models/dit', text_encoder='/models/te', vae='/models/vae',
                     adapter='/models/adapter', bundle='/models/zimage-training')
        process = z.toolkit_config(params, Path('/run/1'), paths, 3)['config']['process'][0]
        self.assertEqual('lab_zimage', process['type'])
        self.assertEqual({'type': 'lora', 'linear': 16, 'linear_alpha': 16}, process['network'])
        self.assertEqual(('weighted', 3), (process['train']['timestep_type'], process['train']['start_step']))
        self.assertEqual({'name_or_path': '/models/dit', 'extras_name_or_path': '/models/zimage-training',
                          'assistant_lora_path': '/models/adapter', 'arch': 'zimage',
                          'quantize': True, 'qtype': 'convrot8', 'quantize_te': False,
                          'low_vram': True, 'compile': False, 'model_kwargs': {'use_comfy_weights': False}},
                         process['model'])


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.weights, self.metadata, files = {}, {}, {}
        for key, (name, _, _) in z.WEIGHTS.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'data')
            self.weights[key] = (name, 4, shared.sha256(path))
        self.bundle = self.root / 'zimage-training'
        for name in (*z.METADATA, *z.LICENSE_FILES):
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'meta')
            files[name] = {'size': 4, 'sha256': shared.sha256(path)}
            if name in z.METADATA:
                self.metadata[name] = (4, files[name]['sha256'])
        self.lock = {'sources': copy.deepcopy(z.SOURCES), 'files': files}
        self.save()
        for name, value in (('WEIGHTS', self.weights), ('METADATA', self.metadata)):
            p = patch.object(z, name, value)
            p.start()
            self.addCleanup(p.stop)

    def save(self):
        (self.bundle / 'manifest.json').write_text(json.dumps(self.lock))

    def test_adapter_is_a_pinned_weight_and_hashes_are_checked_at_prepare(self):
        paths = z.assets(self.root, 'zimage')
        self.assertEqual({'transformer', 'text_encoder', 'vae', 'adapter'}, set(paths['weights']))
        self.assertEqual(str(self.bundle.resolve()), paths['bundle'])
        z.verify_weights(paths)
        (self.root / self.weights['adapter'][0]).write_bytes(b'DATA')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            z.verify_weights(z.assets(self.root, 'zimage'))

    def test_bundle_pins_fail_closed(self):
        for mutate in (lambda: self.lock['sources']['z-image'].update(revision='main'),
                       lambda: self.lock['files'].pop('tokenizer/tokenizer.json'),
                       lambda: self.lock['files'].pop(z.LICENSE_FILES[0]),
                       lambda: self.lock['files']['vae/config.json'].update(sha256='f' * 64)):
            original = copy.deepcopy(self.lock)
            mutate(); self.save()
            with self.assertRaises(ValueError):
                z.assets(self.root, 'zimage')
            self.lock = original
        self.save()
        (self.bundle / 'tokenizer/merges.txt').write_bytes(b'META')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            z.assets(self.root, 'zimage')
