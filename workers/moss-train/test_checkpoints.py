import json
import tempfile
import unittest
from pathlib import Path

import checkpoints as ck


def writer(path):
    (path / 'adapter.safetensors').write_bytes(b'lora')
    (path / 'optimizer.pt').write_bytes(b'optimizer')


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / 'runs/1'
        self.run.mkdir(parents=True)
        self.fp = 'f' * 64

    def test_matched_immutable_pair_and_compatibility(self):
        ck.publish(self.run, self.fp, 2, writer)
        latest = ck.latest(self.run, self.fp)
        self.assertEqual(2, latest['step'])
        self.assertEqual(b'lora', (latest['path'] / 'adapter.safetensors').read_bytes())
        with self.assertRaisesRegex(ValueError, 'compatib'):
            ck.latest(self.run, '0' * 64)
        with self.assertRaises(ValueError):
            ck.publish(self.run, self.fp, 2, writer)
        (latest['path'] / 'optimizer.pt').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            ck.latest(self.run, self.fp)

    def test_failed_or_partial_save_preserves_last_completed_bundle(self):
        ck.publish(self.run, self.fp, 2, writer)
        for save in (lambda path: (path / 'adapter.safetensors').write_bytes(b'only lora'),
                     lambda path: (_ for _ in ()).throw(RuntimeError('save failed'))):
            with self.assertRaises((ValueError, RuntimeError)):
                ck.publish(self.run, self.fp, 3, save)
            self.assertEqual(2, ck.latest(self.run, self.fp)['step'])

    def test_explicit_resume_copies_not_links_and_never_changes_source(self):
        ck.publish(self.run, self.fp, 2, writer)
        target = self.run.parent / '2'
        target.mkdir()
        ck.copy_resume(self.run, target, self.fp, self.fp)
        before = ck.latest(self.run, self.fp)
        after = ck.latest(target, self.fp)
        self.assertEqual(before['step'], after['step'])
        (after['path'] / 'optimizer.pt').write_bytes(b'local change')
        self.assertEqual(b'optimizer', (before['path'] / 'optimizer.pt').read_bytes())

    def test_untrusted_latest_paths_and_symlinks_rejected(self):
        (self.run / 'latest.json').write_text(json.dumps({'bundle': '../1', 'step': 1}))
        with self.assertRaises(ValueError):
            ck.latest(self.run, self.fp)

    def test_unpublished_bundle_from_interrupted_atomic_publish_does_not_block_retry(self):
        ck.publish(self.run, self.fp, 2, writer)
        pointer = (self.run / 'latest.json').read_bytes()
        ck.publish(self.run, self.fp, 4, writer)
        # Simulate power loss between renaming a complete bundle and updating latest.
        (self.run / 'latest.json').write_bytes(pointer)
        ck.publish(self.run, self.fp, 4, writer)
        self.assertEqual(4, ck.latest(self.run, self.fp)['step'])
