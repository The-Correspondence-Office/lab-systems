import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import checkpoints as ck
import previews as p
from contract import sha256, validate_params
from test_checkpoints import writer as checkpoint_writer


def png(width=512, height=512):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress((b'\x00' + b'\x00' * width * 3) * height)) + chunk(b'IEND', b''))


class PreviewSetsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / 'runs/1'
        self.fp = 'f' * 64
        self.config = validate_params({'name': 'test', 'dataset': 'a' * 32, 'trigger': 'TrIg',
                                      'preview_prompts': ['a cat --w 64', 'already TRIGgered'],
                                      'seed': 2147483647, 'resolution': 512, 'steps': 5, 'save_every': 2})
        self.checkpoint = ck.publish(self.run, self.fp, 2, checkpoint_writer)

    def writer(self, folder, manifest):
        for item in manifest['images']:
            (folder / item['file']).write_bytes(png())

    def publish(self, step=0):
        return p.publish(self.run, self.fp, self.config, step, self.writer,
                         self.checkpoint if step else None)

    def test_exact_pairing_public_manifest_and_private_identity(self):
        baseline = self.publish()
        trained = self.publish(2)
        root = self.run / 'previews'
        manifest = json.loads((root / '000000000/manifest.json').read_text())
        self.assertEqual({'step', 'width', 'height', 'inference_steps', 'guidance_scale',
                          'lora_strength', 'images'}, set(manifest))
        self.assertEqual((512, 512, 50, 3, 0), tuple(manifest[k] for k in (
            'width', 'height', 'inference_steps', 'guidance_scale', 'lora_strength')))
        self.assertEqual(['TrIg, a cat --w 64', 'already TRIGgered'], [i['prompt'] for i in manifest['images']])
        self.assertEqual([2147483647, 0], [i['seed'] for i in manifest['images']])
        self.assertEqual(manifest['images'], trained['images'])
        self.assertEqual(1, trained['lora_strength'])
        self.assertEqual({'fingerprint': self.fp, 'adapter_sha256': ''},
                         json.loads((root / '000000000/identity.json').read_text()))
        self.assertEqual(self.checkpoint['files']['adapter.safetensors'],
                         json.loads((root / '000000002/identity.json').read_text())['adapter_sha256'])
        self.assertEqual({'prompt', 'seed', 'file', 'sha256'}, set(manifest['images'][0]))
        self.assertEqual({'000000000', '000000002'}, {f.name for f in root.iterdir()})
        self.assertEqual(baseline, self.publish())
        with patch.object(self, 'writer', side_effect=AssertionError('must reuse')):
            self.publish()

    def test_interrupted_stage_cleanup_and_cancellation_before_publish(self):
        def fail(folder, manifest):
            (folder / '0.png').write_bytes(png())
            self.assertFalse((self.run / 'previews/000000000').exists())
            raise RuntimeError('cancelled')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            p.publish(self.run, self.fp, self.config, 0, fail)
        root = self.run / 'previews'
        self.assertEqual([], list(root.iterdir()))
        stage = root / '.partial-abandoned'
        stage.mkdir()
        (stage / '0.png').write_bytes(b'partial')
        self.publish()
        self.assertFalse(stage.exists())
        with patch.object(p.os, 'rename', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                self.publish(2)
        self.assertFalse((root / '000000002').exists())
        self.assertFalse(list(root.glob('.partial-*')))
        self.publish(2)

    def test_integrity_immutability_settings_and_identity_rejection(self):
        self.publish()
        root = self.run / 'previews/000000000'
        for name in ('0.png', 'manifest.json', 'identity.json'):
            path = root / name
            old = path.read_bytes()
            path.write_bytes(b'corrupted')
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.publish()
            path.write_bytes(old)
        with self.assertRaises(ValueError):
            p.verify(self.run, 'e' * 64, self.config, 0)
        with self.assertRaises(ValueError):
            p.verify(self.run, self.fp, {**self.config, 'preview_steps': 1}, 0)
        self.publish(2)
        with self.assertRaises(ValueError):
            p.verify(self.run, self.fp, self.config, 2, '0' * 64)
        image = root / '0.png'
        image.unlink()
        image.symlink_to(root / '1.png')
        with self.assertRaises(ValueError):
            self.publish()

    def test_bad_boundaries_pngs_extra_files_and_quotas(self):
        for step in (1, 3, 6, True, -1):
            with self.subTest(step=step), self.assertRaises(ValueError):
                p.publish(self.run, self.fp, self.config, step, self.writer, self.checkpoint)
        with self.assertRaises(ValueError):
            p.publish(self.run, self.fp, self.config, 2, self.writer)
        for bad in (b'not png', png(768, 512), png()[:-12]):
            def bad_writer(folder, manifest):
                for item in manifest['images']:
                    (folder / item['file']).write_bytes(bad)
            with self.subTest(bad=len(bad)), self.assertRaises(ValueError):
                p.publish(self.run, self.fp, self.config, 0, bad_writer)
        with patch.object(p, 'MAX_PNG_BYTES', 20), self.assertRaises(ValueError):
            self.publish()
        with patch.object(p, 'MAX_TOTAL_BYTES', 20), self.assertRaises(ValueError):
            self.publish()
        with patch.object(p, 'MAX_SETS', 0), self.assertRaises(ValueError):
            self.publish()
        def extra(folder, manifest):
            self.writer(folder, manifest)
            (folder / 'oops.txt').write_text('unbounded')
        with self.assertRaises(ValueError):
            p.publish(self.run, self.fp, self.config, 0, extra)

    def test_resume_copies_published_eligible_sets_no_links_and_verifies(self):
        self.publish()
        self.publish(2)
        target = self.run.parent / '2'
        p.copy_resume(self.run, target, self.fp, self.config, self.fp, self.config, self.checkpoint['step'])
        for step in (0, 2):
            self.assertEqual(p.verify(self.run, self.fp, self.config, step),
                             p.verify(target, self.fp, self.config, step))
            source = self.run / f'previews/{step:09d}/0.png'
            copied = target / f'previews/{step:09d}/0.png'
            self.assertNotEqual(source.stat().st_ino, copied.stat().st_ino)
            self.assertFalse(copied.is_symlink())
        (self.run / 'previews/000000002/0.png').write_bytes(png(768, 768))
        with self.assertRaises(ValueError):
            p.copy_resume(self.run, self.run.parent / '3', self.fp, self.config, self.fp, self.config, 2)
        self.assertIsNotNone(p.verify(target, self.fp, self.config, 2))

    def test_resume_copy_rechecks_bytes_and_ready_needs_baseline_and_final(self):
        self.assertFalse(p.ready(self.run, self.fp, self.config))
        self.publish()
        self.checkpoint = ck.publish(self.run, self.fp, 5, checkpoint_writer)
        self.publish(5)
        self.assertTrue(p.ready(self.run, self.fp, self.config))
        copyfile = p.shutil.copyfile
        def corrupt(source, target):
            copyfile(source, target)
            if str(target).endswith('.png'):
                Path(target).write_bytes(png(768, 768))
        with patch.object(p.shutil, 'copyfile', side_effect=corrupt), self.assertRaises(ValueError):
            p.copy_resume(self.run, self.run.parent / '2', self.fp, self.config, self.fp, self.config, 5)
        self.assertFalse(list((self.run.parent / '2/previews').glob('[0-9]*')))

    def test_python_lowercase_substring_pairing_matches_inference_for_unicode(self):
        cases = (
            ('İSTANBUL street', 'istanbul', 'istanbul, İSTANBUL street'),
            ('ΟΣ in frame', 'οσ', 'οσ, ΟΣ in frame'),
            ('ΟΣ in frame', 'ος', 'ΟΣ in frame'),
            ('Straße', 'strasse', 'strasse, Straße'),
            ('already TRIGgered', 'TrIg', 'already TRIGgered'),
            ('a cat', '', 'a cat'),
        )
        for prompt, trigger, expected in cases:
            with self.subTest(prompt=prompt, trigger=trigger):
                self.assertEqual(expected, p.effective_prompt(prompt, trigger))

    def test_resume_checks_provenance_against_available_historical_adapters(self):
        self.publish()
        self.publish(2)
        self.checkpoint = ck.publish(self.run, self.fp, 4, checkpoint_writer)
        self.publish(4)
        identity = self.run / 'previews/000000002/identity.json'
        data = json.loads(identity.read_text())
        data['adapter_sha256'] = '0' * 64
        identity.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'identity'):
            p.copy_resume(self.run, self.run.parent / '2', self.fp, self.config, self.fp, self.config, 4)

    def test_cancel_at_last_publication_boundary_never_publishes_set(self):
        checks = []
        def check_stop():
            checks.append(1)
            if len(checks) == 3:
                raise RuntimeError('cancelled before rename')
        with self.assertRaisesRegex(RuntimeError, 'cancelled before rename'):
            p.publish(self.run, self.fp, self.config, 2, self.writer, self.checkpoint, check_stop)
        self.assertFalse((self.run / 'previews/000000002').exists())
        self.assertEqual([], list((self.run / 'previews').iterdir()))
        self.assertEqual(2, ck.latest(self.run, self.fp)['step'])

    def test_maximum_unicode_prompts_fit_bounded_manifest_without_ascii_expansion(self):
        self.config['preview_prompts'] = ['🙂' * 2000] * 4
        result = self.publish()
        path = self.run / 'previews/000000000/manifest.json'
        self.assertLess(path.stat().st_size, p.MAX_JSON_BYTES)
        self.assertEqual(['TrIg, ' + '🙂' * 2000] * 4, [item['prompt'] for item in result['images']])


class PreviewFidelitySetsTests(unittest.TestCase):
    publish = PreviewSetsTests.publish

    def setUp(self):
        PreviewSetsTests.setUp(self)
        self.config = validate_params({**self.config, 'preview_strengths': [1, 1.4], 'preview_aspect': '3:4', 'preview_cfg': 2})

    def writer(self, folder, manifest):
        for item in manifest['images']:
            (folder / item['file']).write_bytes(png(manifest['width'], manifest['height']))

    def test_quota_counts_the_images_of_each_published_set(self):
        # Baseline: 2 prompts. Checkpoint: 2 prompts × 2 strengths. Exactly 6 images fit.
        with patch.object(p, 'MAX_IMAGES', 6):
            self.assertEqual(2, len(self.publish()['images']))
            published = self.publish(2)
        self.assertEqual([1, 1.4, 1, 1.4], [i['lora_strength'] for i in published['images']])
        self.assertTrue(p.verify(self.run, self.fp, self.config, 2))

    def test_maximum_unicode_prompts_at_three_strengths_fit_the_manifest_bound(self):
        self.config = validate_params({**self.config, 'preview_prompts': ['🙂' * 2000] * 4, 'trigger': 't' * 80,
                                       'preview_strengths': [0.5, 1, 1.5]})
        self.publish()
        self.publish(2)
        self.assertLess((self.run / 'previews/000000002/manifest.json').stat().st_size, p.MAX_JSON_BYTES)
