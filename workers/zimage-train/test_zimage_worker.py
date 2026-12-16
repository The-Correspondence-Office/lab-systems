import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
import checkpoints as ck
import contract as shared
import zimage_contract as z
from zimage_train_worker import ZImageTrainWorker
import test_contract as moss_contract_tests
import test_worker as moss_worker_tests


class ZImageWorkerTests(unittest.TestCase):
    save = moss_contract_tests.SnapshotTests.save

    def setUp(self):
        moss_contract_tests.SnapshotTests.setUp(self)
        self.params = {'name': 'A run', 'dataset': self.id, 'base': 'zimage', 'steps': 3, 'save_every': 2,
                       'resolution': 512}
        self.manifest['config'] = z.normalized_config(z.validate_params(self.params))
        self.save()
        self.models = self.root / 'models'
        self.models.mkdir()
        for key in z.WEIGHTS:
            (self.models / key).write_bytes(key.encode())
        def assets(models, base):
            if base != 'zimage':
                raise ValueError('Turbo only')
            paths = {key: str(self.models / key) for key in z.WEIGHTS}
            paths['weights'] = {key: {'file': paths[key], 'size': Path(paths[key]).stat().st_size,
                                     'sha256': shared.sha256(Path(paths[key]))} for key in z.WEIGHTS}
            return {**paths, 'bundle': str(self.models), 'bundle_lock': {}, 'loader': z.LOADER_IDENTITY}
        p = patch.object(z, 'assets', side_effect=assets)
        p.start(); self.addCleanup(p.stop)
        self.worker = ZImageTrainWorker(self.root, self.models)
        self.job = labworker.Job(1, 'zimage.train', self.params, {}, self.root / 'out')

    def test_availability_rejects_other_kinds(self):
        self.assertEqual({'zimage.train': None}, self.worker.available())
        self.job.kind = 'krea.train'
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_prepare_pins_adapter_identity_and_writes_zimage_config(self):
        state = self.worker.prepare(self.job)
        self.assertEqual(z.LOADER_IDENTITY, state['assets']['loader'])
        process = shared.read_json(self.root / 'runs/1/trainer.json')['config']['process'][0]
        self.assertEqual(('lab_zimage', 'zimage', str(self.models / 'adapter')),
                         (process['type'], process['model']['arch'], process['model']['assistant_lora_path']))
        (self.models / 'adapter').write_bytes(b'ADAPTER')
        with self.assertRaisesRegex(ValueError, 'compatib'):
            self.worker.prepare(self.job)

    def test_fake_child_lifecycle_exports_one_adapter(self):
        moss_worker_tests.WorkerTests.fake_child(self)
        supervise = self.worker.supervise
        def check(command, *args):
            self.assertEqual('zimage_trainer.py', Path(command[1]).name)
            return supervise(command, *args)
        self.worker.supervise = check
        files, meta = self.worker.run(self.job, lambda *args: None)
        self.assertEqual(['final.safetensors'], files)
        self.assertEqual(('zimage', z.LOADER_IDENTITY), (meta['base'], meta['assets']['loader']))
        self.assertTrue(ck.latest(self.root / 'runs/1', meta['fingerprint']))
