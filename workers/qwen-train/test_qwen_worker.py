"""The shared MOSS lifecycle with the Qwen contract and child entry point."""
import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
import checkpoints as ck
import contract as shared
import qwen_contract as q
from qwen_train_worker import QwenTrainWorker
import test_contract as moss_contract_tests
import test_worker as moss_worker_tests
from test_checkpoints import writer


class QwenWorkerTests(unittest.TestCase):
    save = moss_contract_tests.SnapshotTests.save

    def setUp(self):
        moss_contract_tests.SnapshotTests.setUp(self)
        self.params = {'name': 'A run', 'dataset': self.id, 'base': 'qwen2', 'steps': 3, 'save_every': 2,
                       'resolution': 512}
        self.manifest['config'] = q.normalized_config(q.validate_params(self.params))
        self.save()
        self.models = self.root / 'models'
        self.models.mkdir()
        for name in ('dit', 'te', 'vae'):
            (self.models / name).write_bytes(name.encode())
        def assets(models, base):
            paths = {'transformer': str(self.models / 'dit'), 'text_encoder': str(self.models / 'te'),
                     'vae': str(self.models / 'vae'), 'bundle': str(self.models), 'bundle_lock': {},
                     'loader': q.LOADER_IDENTITY}
            paths['weights'] = {key: {'file': paths[key], 'size': Path(paths[key]).stat().st_size,
                                     'sha256': shared.sha256(Path(paths[key]))}
                                for key in ('transformer', 'text_encoder', 'vae')}
            return paths
        patcher = patch.object(q, 'assets', side_effect=assets)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.worker = QwenTrainWorker(self.root, self.models)
        self.job = labworker.Job(1, 'qwen.train', self.params, {}, self.root / 'out')

    def test_prepare_writes_the_qwen_toolkit_config_and_detects_changed_weights(self):
        state = self.worker.prepare(self.job)
        self.assertEqual(q.LOADER_IDENTITY, state['assets']['loader'])
        process = shared.read_json(self.root / 'runs/1/trainer.json')['config']['process'][0]
        self.assertEqual(('lab_qwen', 'qwen_image_2'), (process['type'], process['model']['arch']))
        ck.publish(self.root / 'runs/1', state['fingerprint'], 2, writer)
        (self.models / 'dit').write_bytes(b'DIT')
        with self.assertRaisesRegex(ValueError, 'compatib'):
            self.worker.prepare(self.job)

    def test_fake_child_runs_qwen_trainer_and_exports_one_adapter(self):
        moss_worker_tests.WorkerTests.fake_child(self)
        supervise = self.worker.supervise
        def check(command, *args):
            self.assertEqual('qwen_trainer.py', Path(command[1]).name)
            return supervise(command, *args)
        self.worker.supervise = check
        files, meta = self.worker.run(self.job, lambda *args: None)
        self.assertEqual(['final.safetensors'], files)
        self.assertEqual(('qwen2', q.LOADER_IDENTITY), (meta['base'], meta['assets']['loader']))


if __name__ == '__main__':
    unittest.main()
