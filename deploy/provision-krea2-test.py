"""CPU-only tests: python3 deploy/provision-krea2-test.py -v."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name('provision-krea2.py')
spec = importlib.util.spec_from_file_location('provision_krea2', SCRIPT)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def record(data=b'weights', **extra):
    return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(), **extra}


def catalog():
    return {
        'schema_version': 1, 'loader': 'krea2-native-comfy-convrot-v1',
        'toolkit_revision': '14f8f95090689b585093e5aaf48bc1e2e0a67ea4',
        'runtime': {'image_id': 'sha256:' + '5bad9447fbc6eb45e08d7a3806ed921a5d6697504a86b61304065a1a161e4799',
                    'digest': 'sha256:45109e191df4bedce943e6be325fa90e520a87343366fa28fa08d377e96cf798',
                    'lock_sha256': '7d0de2d3abe61a85f0349e4e6974b326997d535151979d7e5d087892f49ef911'},
        'sources': {'weights': {'repo': 'official/repo', 'revision': 'a'*40}},
        'weights': {'diffusion_models/raw': record(url='https://example.test/raw'),
                    'text_encoders/reused': record(reuse_only=True)},
        'bundle': {'qwen3vl/config.json': record(b'config', content='config'),
                   **{name: record(b'license', content='license') for name in p.LICENSE_FILES}},
    }


class FilesystemTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.dest = self.root / 'weights'
        self.asset = record(url='https://example.test/weights')
        self.calls = []

    def download(self, asset, target):
        self.calls.append(target)
        target.write_bytes(b'weights')

    def test_verified_existing_is_hashed_and_never_downloaded(self):
        self.dest.write_bytes(b'weights')
        with patch.object(p, 'sha256', wraps=p.sha256) as hashed:
            self.assertEqual('verified-existing', p.ensure_asset(self.dest, self.asset, self.download))
        hashed.assert_called_once_with(self.dest)
        self.assertFalse(self.calls)

    def test_wrong_same_size_existing_is_replaced_only_after_full_verification(self):
        self.dest.write_bytes(b'WEIGHTS')
        def download(asset, target):
            self.assertEqual(b'WEIGHTS', self.dest.read_bytes())
            self.assertEqual(self.dest.parent, target.parent)
            self.assertNotEqual(self.dest, target)
            target.write_bytes(b'weights')
        self.assertEqual('published', p.ensure_asset(self.dest, self.asset, download))
        self.assertEqual(b'weights', self.dest.read_bytes())
        self.assertEqual([self.dest], list(self.root.iterdir()))
        self.assertEqual(0o644, self.dest.stat().st_mode & 0o777)

    def test_corrupt_short_lfs_and_interrupted_download_never_publish(self):
        self.dest.write_bytes(b'previous')
        for data in (b'WEIGHTS', b'x', b'version https://git-lfs.github.com/spec/v1\n'):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ValueError, 'checksum|size'):
                    p.ensure_asset(self.dest, self.asset, lambda a, t: t.write_bytes(data))
                self.assertEqual(b'previous', self.dest.read_bytes())
                self.assertEqual([self.dest], list(self.root.iterdir()))
        def interrupted(asset, target):
            target.write_bytes(b'par')
            raise OSError('interrupted')
        with self.assertRaises(OSError):
            p.ensure_asset(self.dest, self.asset, interrupted)
        self.assertEqual([self.dest], list(self.root.iterdir()))

    def test_missing_download_does_not_expose_partial_file(self):
        def download(asset, target):
            self.assertFalse(self.dest.exists())
            target.write_bytes(b'weights')
        p.ensure_asset(self.dest, self.asset, download)
        self.assertTrue(p.verified(self.dest, self.asset))

    def test_reuse_only_never_redownloads_or_replaces_bad_existing(self):
        self.asset['reuse_only'] = True
        for data in (None, b'WEIGHTS', b'short'):
            self.dest.unlink(missing_ok=True)
            if data is not None:
                self.dest.write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'reuse'):
                p.ensure_asset(self.dest, self.asset, self.download)
            self.assertFalse(self.calls)
            if data:
                self.assertEqual(data, self.dest.read_bytes())
        self.dest.write_bytes(b'weights')
        self.assertEqual('verified-existing', p.ensure_asset(self.dest, self.asset, self.download))

    def test_symlink_file_and_parent_fail_closed(self):
        outside = self.root / 'outside'
        outside.write_bytes(b'weights')
        self.dest.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            p.ensure_asset(self.dest, self.asset, self.download)
        self.dest.unlink()
        (self.root / 'link').symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            p.local_path(self.root, 'link/outside')
        for name in ('../escape', '/absolute', 'a/../escape', './weights', ''):
            with self.subTest(name=name), self.assertRaises(ValueError):
                p.local_path(self.root, name)

    def test_verify_only_mismatch_never_downloads(self):
        with self.assertRaisesRegex(ValueError, 'checksum|missing|size'):
            p.ensure_asset(self.dest, self.asset, self.download, verify_only=True)
        self.assertFalse(self.calls)
        self.assertFalse(list(self.root.iterdir()))

    def test_failed_atomic_rename_cleans_stage_and_preserves_previous_file(self):
        self.dest.write_bytes(b'previous')
        with patch.object(p.os, 'replace', side_effect=OSError('rename failed')):
            with self.assertRaises(OSError):
                p.ensure_asset(self.dest, self.asset, self.download)
        self.assertEqual(b'previous', self.dest.read_bytes())
        self.assertEqual([self.dest], list(self.root.iterdir()))

    def test_local_lock_rejects_concurrent_provisioner(self):
        with p.provisioning_lock(self.root):
            with self.assertRaisesRegex(ValueError, 'another Krea2 provisioner'):
                with p.provisioning_lock(self.root):
                    self.fail('second provisioner obtained the lock')
        with p.provisioning_lock(self.root):
            pass  # The first lock was released, including after the nested failure.

    def test_inline_content_still_uses_full_verification(self):
        p.ensure_asset(self.dest, record(content='weights'), self.download)
        self.assertFalse(self.calls)
        self.assertEqual(b'weights', self.dest.read_bytes())
        with self.assertRaises(ValueError):
            p.ensure_asset(self.dest, record(b'not it', content='bad'), self.download)
        self.assertEqual(b'weights', self.dest.read_bytes())


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.cat = catalog()
        self.bundle = self.root / 'krea2-training'

    def test_documents_are_pure_compatible_and_cover_full_provenance(self):
        before = copy.deepcopy(self.cat)
        docs = p.bundle_documents(self.cat)
        manifest = json.loads(docs['manifest.json'])
        provenance = json.loads(docs['provenance.json'])
        self.assertEqual({'sources', 'files'}, set(manifest))
        self.assertEqual(self.cat['sources'], manifest['sources'])
        self.assertEqual({'qwen3vl/config.json', *p.LICENSE_FILES}, set(manifest['files']))
        self.assertEqual({'size', 'sha256'}, set(manifest['files'][p.LICENSE_FILES[0]]))
        self.assertEqual(self.cat['weights'], provenance['weights'])
        self.assertEqual(self.cat['runtime'], provenance['runtime'])
        self.assertEqual(self.cat['loader'], provenance['loader'])
        self.assertEqual(self.cat['toolkit_revision'], provenance['toolkit_revision'])
        self.assertEqual(record(docs['manifest.json']), provenance['manifest'])
        self.assertEqual(before, self.cat)
        self.assertEqual(docs, p.bundle_documents(self.cat))

    def test_bundle_publishes_only_complete_directory_and_repeat_verifies(self):
        def download(asset, target):
            self.fail('inline fixture should not need network')
        self.assertEqual('published', p.ensure_bundle(self.root, self.cat, download))
        self.assertTrue((self.bundle / 'manifest.json').is_file())
        self.assertEqual('verified-existing', p.ensure_bundle(self.root, self.cat, download))
        self.assertEqual('verified-existing', p.ensure_bundle(self.root, self.cat, download, verify_only=True))
        self.assertEqual([self.bundle], list(self.root.iterdir()))

    def test_bundle_directories_are_traversable_even_under_restrictive_umask(self):
        self.cat['bundle']['qwen-image/vae/config.json'] = record(b'vae', content='vae')
        previous = os.umask(0o077)
        try:
            p.ensure_bundle(self.root, self.cat)
        finally:
            os.umask(previous)
        for path in (self.bundle, *self.bundle.rglob('*')):
            with self.subTest(path=path):
                self.assertEqual(0o755 if path.is_dir() else 0o644, path.stat().st_mode & 0o777)

    def test_bad_bundle_does_not_replace_existing_or_create_partial_published_tree(self):
        self.cat['bundle']['qwen3vl/config.json']['sha256'] = '0'*64
        with self.assertRaises(ValueError):
            p.ensure_bundle(self.root, self.cat)
        self.assertFalse(self.bundle.exists())
        self.assertFalse(list(self.root.iterdir()))
        self.cat = catalog()
        p.ensure_bundle(self.root, self.cat)
        (self.bundle / 'qwen3vl/config.json').write_text('broken')
        with self.assertRaisesRegex(ValueError, 'existing|checksum|size'):
            p.ensure_bundle(self.root, self.cat)
        self.assertEqual('broken', (self.bundle / 'qwen3vl/config.json').read_text())
        self.assertEqual([self.bundle], list(self.root.iterdir()))

    def test_bundle_verify_only_is_read_only_even_when_absent(self):
        with self.assertRaises(ValueError):
            p.ensure_bundle(self.root, self.cat, verify_only=True)
        self.assertFalse(list(self.root.iterdir()))

    def test_network_failure_cleans_bundle_stage_and_keeps_final_absent(self):
        self.cat['bundle']['qwen3vl/config.json'] = record(url='https://example.test/config')
        def fail(asset, target):
            self.assertFalse(self.bundle.exists())
            raise OSError('network unavailable')
        with self.assertRaises(OSError):
            p.ensure_bundle(self.root, self.cat, fail)
        self.assertFalse(list(self.root.iterdir()))


class CatalogAndCLITests(unittest.TestCase):
    def test_pinned_catalog_exact_weights_metadata_sources_licenses(self):
        cat = p.load_catalog(SCRIPT.with_suffix('.json'))
        self.assertEqual('krea2-native-comfy-convrot-v1', cat['loader'])
        self.assertEqual('1171f4dc7e325bf3734586942e737872506c73e1', cat['sources']['weights']['revision'])
        self.assertEqual(4, len(cat['weights']))
        for variant, digest in [('raw', '5585a4a38c4bcfb6fde2d480a4aa6edf7f665721ebde56d30662c35a45f5fa5c'),
                                ('turbo', '8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1')]:
            asset = cat['weights'][f'diffusion_models/krea2_{variant}_int8_convrot.safetensors']
            self.assertEqual((13492686496, digest), (asset['size'], asset['sha256']))
            self.assertIn('/resolve/' + cat['sources']['weights']['revision'] + '/', asset['url'])
        self.assertTrue(cat['weights']['text_encoders/qwen3vl_4b_fp8_scaled.safetensors']['reuse_only'])
        self.assertTrue(cat['weights']['vae/qwen_image_vae.safetensors']['reuse_only'])
        for name in p.LICENSE_FILES:
            self.assertIn(name, cat['bundle'])
        self.assertEqual(137711, cat['bundle']['licenses/krea2-LICENSE']['size'])
        self.assertIn('license: apache-2.0', next(a['content'] for n, a in cat['bundle'].items() if 'qwen3vl-README' in n))
        self.assertTrue(any('AUP' in name for name in cat['bundle']))
        self.assertTrue(any('Notice' in name for name in cat['bundle']))
        self.assertEqual(6, len([n for n in cat['bundle'] if not n.startswith('licenses/')]))
        manifest = json.loads(p.bundle_documents(cat)['manifest.json'])
        self.assertEqual(9, len(manifest['files']))

    def test_cli_requires_explicit_approval_before_mutation_or_download(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'not-created'
            result = subprocess.run([sys.executable, str(SCRIPT), '--models-root', str(root)],
                                    capture_output=True, text=True)
            self.assertNotEqual(0, result.returncode)
            self.assertIn('--accept-krea-community-license', result.stderr)
            self.assertFalse(root.exists())

    def test_apache_license_copies_are_identical_and_pinned(self):
        cat = p.load_catalog(SCRIPT.with_suffix('.json'))
        apache = [a for name, a in cat['bundle'].items()
                  if name in ('licenses/qwen-image-LICENSE', 'licenses/qwen3vl-LICENSE')
                  or name.startswith('licenses/Apache-2.0-')]
        self.assertEqual(3, len(apache))
        self.assertEqual(1, len({a['content'] for a in apache}))
        self.assertEqual({'832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'},
                         {a['sha256'] for a in apache})

    def test_catalog_pins_reused_weights_all_metadata_and_frozen_runtime(self):
        cat = p.load_catalog(SCRIPT.with_suffix('.json'))
        expected = {
            'text_encoders/qwen3vl_4b_fp8_scaled.safetensors': (5242467968, '54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094'),
            'vae/qwen_image_vae.safetensors': (253806246, 'a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f'),
            'qwen3vl/config.json': (1505, 'edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d'),
            'qwen3vl/tokenizer.json': (7032403, 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'),
            'qwen3vl/tokenizer_config.json': (10868, 'c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399'),
            'qwen3vl/vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
            'qwen3vl/merges.txt': (1671839, '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
            'qwen-image/vae/config.json': (730, 'e4e61b7553f930e9eabf8935f0a77e6d004cc3ee67a601a56ef03cc41ccada68'),
        }
        assets = {**cat['weights'], **cat['bundle']}
        for name, pinned in expected.items():
            with self.subTest(name=name):
                self.assertEqual(pinned, (assets[name]['size'], assets[name]['sha256']))
        self.assertEqual('ebb281ec70b05090aa6165b016eac8ec08e71b17', cat['sources']['qwen3vl']['revision'])
        self.assertEqual('75e0b4be04f60ec59a75f475837eced720f823b6', cat['sources']['qwen-image']['revision'])
        self.assertEqual(catalog()['runtime'], cat['runtime'])
        self.assertEqual(catalog()['toolkit_revision'], cat['toolkit_revision'])

    def test_cli_verify_only_requires_no_approval_and_makes_no_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve() / 'not-created'
            result = subprocess.run([sys.executable, str(SCRIPT), '--models-root', str(root), '--verify-only'],
                                    capture_output=True, text=True)
            self.assertNotEqual(0, result.returncode)
            self.assertIn('reuse-only asset', result.stderr)
            self.assertNotIn('--accept-krea-community-license', result.stderr)
            self.assertFalse(root.exists())

    def test_download_uses_https_no_curl_config_or_credentials_and_bounded_retries(self):
        with patch.object(p.subprocess, 'run') as run:
            p.download_https({'url': 'https://example.test/file', 'size': 17}, Path('/tmp/stage'))
        args = run.call_args.args[0]
        self.assertEqual(['curl', '--disable'], args[:2])
        for flag in ('--fail', '--location', '--proto', '--proto-redir', '--max-filesize', '--retry'):
            self.assertIn(flag, args)
        self.assertNotIn('--netrc', args)
        with self.assertRaises(ValueError):
            p.download_https({'url': 'http://example.test/file', 'size': 17}, Path('/tmp/stage'))


if __name__ == '__main__':
    unittest.main()
