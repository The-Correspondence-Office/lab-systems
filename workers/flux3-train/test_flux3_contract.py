"""FLUX.3 contract tests: no downloads, model allocation, or CUDA required."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import flux3_contract as f
import contract as shared


class ContractTests(unittest.TestCase):
    def test_klein_base_only(self):
        config = f.validate_params({'name': 'test', 'dataset': 'a' * 32})
        self.assertEqual('flux3', config['base'])
        for base in ('sft', 'base', 'krea2', 'flux3-distilled'):
            with self.subTest(base=base), self.assertRaises(ValueError):
                f.validate_params({**config, 'base': base})

    def test_manifest_is_stdlib_only(self):
        result = subprocess.run([sys.executable, '-c',
            'import json,sys,labworker; from flux3_train_worker import Flux3TrainWorker; '
            'print(json.dumps(labworker.manifest(Flux3TrainWorker))); '
            'assert not any(m in sys.modules for m in ("torch","toolkit","flux3_model","sampling"))'],
            env=os.environ, capture_output=True, text=True, check=True)
        manifest = json.loads(result.stdout)
        self.assertEqual('flux3-train', manifest['worker'])
        kind = manifest['kinds'][0]
        self.assertEqual(('flux3.train', 'FLUX.3 Klein · train LoRA', 'lora', []),
                         tuple(kind[key] for key in ('id', 'title', 'output', 'inputs')))
        self.assertEqual(['flux3'], kind['params']['properties']['base']['enum'])

    def test_direct_child_enforces_offline_before_any_heavy_import(self):
        subprocess.run([sys.executable, '-c',
            'import os,sys; os.environ["HF_HUB_OFFLINE"]="0"; import flux3_trainer; '
            'from supervisor import OFFLINE_ENV; '
            'assert all(os.environ[k]==v for k,v in OFFLINE_ENV.items()); '
            'assert not any(m in sys.modules for m in ("torch","numpy","toolkit","diffusers"))'],
            capture_output=True, text=True, check=True)

    def test_native_toolkit_config(self):
        params = f.validate_params({'name': 'test', 'dataset': 'a' * 32})
        paths = dict(transformer='/models/dit', text_encoder='/models/te', vae='/models/vae',
                     bundle='/models/flux3-training')
        process = f.toolkit_config(params, Path('/run/1'), paths, 3)['config']['process'][0]
        self.assertEqual('lab_flux3', process['type'])
        self.assertEqual({'type': 'lora', 'linear': 16, 'linear_alpha': 16}, process['network'])
        self.assertEqual(('shift', 3), (process['train']['timestep_type'], process['train']['start_step']))
        self.assertEqual({'name_or_path': '/models/dit', 'te_name_or_path': '/models/te', 'arch': 'flux3',
                          'quantize': True, 'qtype': 'convrot8', 'quantize_te': True, 'qtype_te': 'convrot8',
                          'low_vram': True, 'compile': False, 'model_kwargs': {'ae_path': '/models/vae'}},
                         process['model'])


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.weights, self.metadata, files = {}, {}, {}
        for key, (name, _, _) in f.WEIGHTS.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(key.encode())
            self.weights[key] = (name, path.stat().st_size, shared.sha256(path))
        self.bundle = self.root / 'flux3-training'
        for name in (*f.METADATA, *f.LICENSE_FILES):
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'meta')
            files[name] = {'size': 4, 'sha256': shared.sha256(path)}
            if name in f.METADATA:
                self.metadata[name] = (4, files[name]['sha256'])
        self.lock = {'sources': copy.deepcopy(f.SOURCES), 'files': files}
        self.save()
        for name, value in (('WEIGHTS', self.weights), ('METADATA', self.metadata)):
            p = patch.object(f, name, value)
            p.start()
            self.addCleanup(p.stop)

    def save(self):
        (self.bundle / 'manifest.json').write_text(json.dumps(self.lock))

    def test_assets_check_bundle_and_only_preparation_hashes_weights(self):
        paths = f.assets(self.root, 'flux3')
        self.assertEqual(f.LOADER_IDENTITY, paths['loader'])
        self.assertEqual(str(self.bundle.resolve()), paths['bundle'])
        f.verify_weights(paths)
        (self.root / self.weights['transformer'][0]).write_bytes(b'TRANSFORMEr')
        paths = f.assets(self.root, 'flux3')  # same size: availability does not stream weights
        with self.assertRaisesRegex(ValueError, 'checksum'):
            f.verify_weights(paths)

    def test_bundle_pins_fail_closed(self):
        for mutate in (lambda: self.lock['sources']['qwen3vl'].update(revision='main'),
                       lambda: self.lock['files'].pop('qwen3vl/chat_template.json'),
                       lambda: self.lock['files'].pop(f.LICENSE_FILES[0]),
                       lambda: self.lock['files']['qwen3vl/config.json'].update(sha256='f' * 64)):
            original = copy.deepcopy(self.lock)
            mutate(); self.save()
            with self.assertRaises(ValueError):
                f.assets(self.root, 'flux3')
            self.lock = original
        self.save()
        (self.bundle / 'qwen3vl/config.json').write_bytes(b'META')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            f.assets(self.root, 'flux3')
