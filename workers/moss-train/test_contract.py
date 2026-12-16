import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import contract as c


class ConfigTests(unittest.TestCase):
    def test_defaults_and_strict_validation(self):
        config = c.validate_params({'name': 'test', 'base': 'sft', 'dataset': 'a' * 32})
        self.assertEqual((1000, 16, 1e-4, 768, 250, 42, '', 0),
                         tuple(config[k] for k in ('steps', 'rank', 'learning_rate', 'resolution',
                                                   'save_every', 'seed', 'trigger', 'resume_from')))
        for key, values in {'name': ['', 'x' * 81, None], 'base': ['turbo', []],
                            'trigger': ['a\nb', 'a\rb', 'x' * 81], 'steps': [0, 20001, True, 1.5],
                            'rank': [3, 128], 'resolution': [513], 'save_every': [0, 1001],
                            'seed': [-1, 2**31], 'learning_rate': [float('nan'), float('inf'), 0, 0.01, True],
                            'dataset': ['../evil', '/tmp', '', None], 'resume_from': [-1, True, '1']}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    c.validate_params({**config, key: value})
        with self.assertRaises(ValueError):
            c.validate_params({**config, 'yaml': 'anything'})

    def test_cpu_manifest_has_no_torch_or_toolkit_import(self):
        result = subprocess.run([sys.executable, '-c',
            'import sys, moss_train_worker as m, labworker; import json; '
            'print(json.dumps(labworker.manifest(m.MossTrainWorker))); '
            'assert "torch" not in sys.modules; assert "toolkit" not in sys.modules; '
            'assert "sampling" not in sys.modules'],
            capture_output=True, text=True, check=True)
        kind = json.loads(result.stdout)['kinds'][0]
        self.assertEqual(('moss.train', 'lora', []), (kind['id'], kind['output'], kind['inputs']))
        self.assertFalse(kind['params']['additionalProperties'])
        self.assertEqual(set(c.CONFIG_KEYS) | {'dataset', 'resume_from'}, set(kind['params']['properties']))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.id = 'a' * 32
        self.snap = self.root / 'snapshots' / self.id
        (self.snap / 'images').mkdir(parents=True)
        (self.snap / 'images' / ('b' * 32 + '.png')).write_bytes(b'image')
        (self.snap / 'images' / ('b' * 32 + '.txt')).write_text('a caption')
        self.manifest = {
            'id': self.id, 'dataset': 'c' * 32, 'name': 'Snapshot', 'instructions': '',
            'revision': 1, 'created': 1700000000000, 'config': {'name': 'A run', 'base': 'sft'},
            'images': [{'id': 'b' * 32, 'name': 'Original name.png', 'caption': 'a caption',
                        'tags': [], 'width': 1, 'height': 1, 'size': 5, 'mime': 'image/png',
                        'file': 'images/' + 'b' * 32 + '.png', 'caption_file': 'images/' + 'b' * 32 + '.txt'}],
        }
        self.save()

    def save(self):
        (self.snap / 'manifest.json').write_text(json.dumps(self.manifest))

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'Pillow required')
    def test_subject_mask_staged_outside_dataset(self):
        from PIL import Image
        item = self.manifest['images'][0]
        Image.new('RGB', (1, 1)).save(self.snap / item['file'])
        item['size'] = (self.snap / item['file']).stat().st_size
        (self.snap / 'masks').mkdir()
        mask = self.snap / 'masks' / (item['id'] + '.png')
        Image.new('L', (1, 1), 255).save(mask)
        item['mask'] = {'sha256': c.sha256(mask), 'size': mask.stat().st_size}
        self.save()
        target = self.root / 'runs/1/dataset'
        c.stage_snapshot(c.load_snapshot(self.root, self.id), target)
        self.assertEqual(mask.read_bytes(), (target.parent / 'masks' / mask.name).read_bytes())
        for base in ('flux3', 'krea2', 'qwen2', 'zimage'):
            with self.assertRaisesRegex(ValueError, 'require MOSS'):
                c.load_snapshot(self.root, self.id, validate_config=lambda p: {**c.validate_params(p), 'base': base})
        Image.new('L', (1, 1), 0).save(mask)
        with self.assertRaises(ValueError):
            c.load_snapshot(self.root, self.id)

    def test_snapshot_content_fingerprint_and_staging(self):
        snap = c.load_snapshot(self.root, self.id)
        target = self.root / 'runs/1/dataset'
        c.stage_snapshot(snap, target)
        self.assertEqual('a caption', (target / ('b' * 32 + '.txt')).read_text())
        self.assertFalse((target / ('b' * 32 + '.png')).is_symlink())
        before = snap['sha256']
        (self.snap / 'images' / ('b' * 32 + '.png')).write_bytes(b'other')
        self.assertNotEqual(before, c.load_snapshot(self.root, self.id)['sha256'])

    def test_staging_rejects_corrupt_copy_before_publication(self):
        from unittest.mock import patch
        snapshot = c.load_snapshot(self.root, self.id)
        target = self.root / 'runs/1/dataset'
        def corrupt_copy(source, destination):
            Path(destination).write_bytes(b'truncated')
        with patch.object(c.shutil, 'copyfile', side_effect=corrupt_copy):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                c.stage_snapshot(snapshot, target)
        self.assertEqual([], list(target.iterdir()))
        c.stage_snapshot(snapshot, target)
        self.assertEqual(b'image', (target / ('b' * 32 + '.png')).read_bytes())

    def test_staging_removes_abandoned_temporary_copy_on_retry(self):
        snapshot = c.load_snapshot(self.root, self.id)
        target = self.root / 'runs/1/dataset'
        target.mkdir(parents=True)
        abandoned = target / '.lab-stage-abandoned.tmp'
        abandoned.write_bytes(b'interrupted copy')
        c.stage_snapshot(snapshot, target)
        self.assertFalse(abandoned.exists())
        self.assertEqual({'b' * 32 + '.png', 'b' * 32 + '.txt'}, {p.name for p in target.iterdir()})

    def test_missing_caption_mismatch_traversal_duplicates_symlinks(self):
        original = copy.deepcopy(self.manifest)
        bad = [[], original['images'] * 2,
               [{**original['images'][0], 'file': '/etc/passwd'}],
               [{**original['images'][0], 'file': 'images/../../file.png'}],
               [{**original['images'][0], 'caption': 'not caption'}]]
        for images in bad:
            self.manifest['images'] = images
            self.save()
            with self.subTest(images=images), self.assertRaises(ValueError):
                c.load_snapshot(self.root, self.id)
        self.manifest = original
        self.save()
        image = self.snap / original['images'][0]['file']
        image.unlink()
        image.symlink_to('/etc/hosts')
        with self.assertRaises(ValueError):
            c.load_snapshot(self.root, self.id)


    def test_backend_snapshot_schema_rejects_bad_metadata_and_caption_paths(self):
        for change in ({'caption_file': '/etc/passwd'}, {'caption_file': 'images/' + 'c' * 32 + '.txt'},
                       {'size': 4}, {'width': True}, {'height': 0}, {'mime': 'image/jpeg'},
                       {'mime': []}, {'tags': ['x' * 65]}, {'tags': ['x'] * 33}, {'url': '/arbitrary'}):
            original = self.manifest['images'][0].copy()
            self.manifest['images'][0].update(change)
            self.save()
            with self.subTest(change=change), self.assertRaises(ValueError):
                c.load_snapshot(self.root, self.id)
            self.manifest['images'][0] = original
        for key, value in (('dataset', '../source'), ('revision', True), ('created', 'now'),
                           ('config', {'name': 'A run', 'path': '/arbitrary'}), ('images', None)):
            before = copy.deepcopy(self.manifest)
            self.manifest[key] = value
            self.save()
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.load_snapshot(self.root, self.id)
            self.manifest = before

    def test_caption_bytes_preserve_crlf_unicode_and_empty_text(self):
        for caption in ('caf\u00e9\r\nsecond line', ''):
            self.manifest['images'][0]['caption'] = caption
            (self.snap / self.manifest['images'][0]['caption_file']).write_bytes(caption.encode())
            self.save()
            snapshot = c.load_snapshot(self.root, self.id)
            self.assertEqual(self.id, snapshot['id'])


class AssetTests(unittest.TestCase):
    def test_exact_weights_and_pinned_offline_bundle_no_discovery_fallback(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {key: (name, 4) for key, (name, size) in c.ASSET_FILES.items()}
            for name, _ in files.values():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'data')
            bundle = root / 'moss-training'
            hashes = {}
            for name in c.BUNDLE_FILES:
                path = bundle / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('asset')
                hashes[name] = c.sha256(path)
            lock = {'sources': {'tokenizer': {'repo': 'OpenMOSS-Team/MOSS-Image-SFT', 'revision': '1' * 40},
                                'qwen': {'repo': 'Qwen/Qwen3.5-9B', 'revision': '2' * 40}}, 'files': hashes}
            manifest = bundle / 'manifest.json'
            manifest.write_text(json.dumps(lock))
            with patch.object(c, 'ASSET_FILES', files):
                result = c.assets(root, 'sft')
                self.assertEqual(str((root / files['sft'][0]).resolve()), result['transformer'])
                self.assertNotIn('_attn', result['transformer'])
                (bundle / c.BUNDLE_FILES[0]).write_text('corrupt')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    c.assets(root, 'sft')
                manifest.unlink()
                with self.assertRaises(ValueError):
                    c.assets(root, 'sft')

    def test_unpinned_auxiliary_source_is_rejected_before_child_start(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {key: (key + '.safetensors', 1) for key in c.ASSET_FILES}
            for name, _ in files.values():
                (root / name).write_bytes(b'x')
            (root / 'moss-training').mkdir()
            (root / 'moss-training/manifest.json').write_text(json.dumps({
                'sources': {'tokenizer': {'repo': 'OpenMOSS-Team/MOSS-Image-SFT', 'revision': 'main'}}}))
            with patch.object(c, 'ASSET_FILES', files), self.assertRaisesRegex(ValueError, 'pinned offline'):
                c.assets(root, 'sft')
