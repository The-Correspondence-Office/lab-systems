import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
import checkpoints as ck
import contract as shared
import flux3_contract as f
from flux3_train_worker import Flux3TrainWorker
import test_contract as moss_contract_tests
import test_worker as moss_worker_tests
from test_checkpoints import writer


class Flux3WorkerTests(unittest.TestCase):
    save = moss_contract_tests.SnapshotTests.save

    def setUp(self):
        moss_contract_tests.SnapshotTests.setUp(self)
        self.params = {'name': 'A run', 'dataset': self.id, 'base': 'flux3', 'steps': 3, 'save_every': 2,
                       'resolution': 512}
        self.manifest['config'] = f.normalized_config(f.validate_params(self.params))
        self.save()
        self.models = self.root / 'models'
        self.models.mkdir()
        for name in ('dit', 'te', 'vae'):
            (self.models / name).write_bytes(name.encode())
        def assets(models, base):
            paths = {'transformer': str(self.models / 'dit'), 'text_encoder': str(self.models / 'te'),
                     'vae': str(self.models / 'vae'), 'bundle': str(self.models), 'bundle_lock': {},
                     'loader': f.LOADER_IDENTITY}
            paths['weights'] = {key: {'file': paths[key], 'size': Path(paths[key]).stat().st_size,
                                     'sha256': shared.sha256(Path(paths[key]))}
                                for key in ('transformer', 'text_encoder', 'vae')}
            return paths
        p = patch.object(f, 'assets', side_effect=assets)
        p.start(); self.addCleanup(p.stop)
        self.worker = Flux3TrainWorker(self.root, self.models)
        self.job = labworker.Job(1, 'flux3.train', self.params, {}, self.root / 'out')

    def test_availability_and_validation_reject_other_kinds(self):
        with patch.object(f, 'verify_weights') as verify:
            self.assertEqual({'flux3.train': None}, self.worker.available())
            self.worker.validate(self.job)
            verify.assert_not_called()
        self.job.kind = 'krea.train'
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_prepare_writes_native_config_and_rejects_changed_weights(self):
        state = self.worker.prepare(self.job)
        self.assertEqual(f.LOADER_IDENTITY, state['assets']['loader'])
        ck.publish(self.root / 'runs/1', state['fingerprint'], 2, writer)
        self.assertEqual(state, self.worker.prepare(self.job))
        process = shared.read_json(self.root / 'runs/1/trainer.json')['config']['process'][0]
        self.assertEqual(('lab_flux3', 2, 'flux3'),
                         (process['type'], process['train']['start_step'], process['model']['arch']))
        (self.models / 'dit').write_bytes(b'DIT')
        with self.assertRaisesRegex(ValueError, 'compatib'):
            self.worker.prepare(self.job)

    def test_fake_child_runs_our_trainer_and_exports_one_adapter(self):
        moss_worker_tests.WorkerTests.fake_child(self)
        supervise = self.worker.supervise
        def check(command, *args):
            self.assertEqual('flux3_trainer.py', Path(command[1]).name)
            return supervise(command, *args)
        self.worker.supervise = check
        files, meta = self.worker.run(self.job, lambda *args: None)
        self.assertEqual(['final.safetensors'], files)
        self.assertEqual(('flux3', f.LOADER_IDENTITY), (meta['base'], meta['assets']['loader']))
