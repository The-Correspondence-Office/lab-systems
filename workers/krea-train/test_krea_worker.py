import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
import checkpoints as ck
import contract as shared
import previews
import krea_contract as k
from krea_train_worker import KreaTrainWorker
import test_contract as moss_contract_tests
import test_worker as moss_worker_tests
from test_checkpoints import writer
from test_previews import png


class KreaWorkerTests(unittest.TestCase):
    save = moss_contract_tests.SnapshotTests.save

    def setUp(self):
        moss_contract_tests.SnapshotTests.setUp(self)
        self.params = {'name': 'A run', 'dataset': self.id, 'base': 'krea2', 'steps': 3, 'save_every': 2,
                       'resolution': 512}
        self.manifest['config'] = k.normalized_config(k.validate_params(self.params))
        self.save()
        self.models = self.root / 'models'
        self.models.mkdir()
        for name in ('dit', 'te', 'vae'):
            (self.models / name).write_bytes(name.encode())
        def assets(models, base):
            if base != 'krea2':
                raise ValueError('RAW only')
            paths = {'transformer': str(self.models / 'dit'), 'text_encoder': str(self.models / 'te'),
                     'vae': str(self.models / 'vae'), 'bundle': str(self.models), 'bundle_lock': {},
                     'loader': k.LOADER_IDENTITY}
            paths['weights'] = {key: {'file': paths[key], 'size': Path(paths[key]).stat().st_size,
                                     'sha256': shared.sha256(Path(paths[key]))}
                                for key in ('transformer', 'text_encoder', 'vae')}
            return paths
        p = patch.object(k, 'assets', side_effect=assets)
        p.start(); self.addCleanup(p.stop)
        self.worker = KreaTrainWorker(self.root, self.models)
        self.job = labworker.Job(1, 'krea.train', self.params, {}, self.root / 'out')

    def test_snapshot_content_fingerprint_and_staging(self):
        snapshot = k.load_snapshot(self.root, self.id)
        self.assertEqual('krea2', snapshot['config']['base'])
        shared.stage_snapshot(snapshot, self.root / 'staged')
        self.assertEqual('a caption', (self.root / 'staged' / ('b'*32 + '.txt')).read_text())
        with self.assertRaises(ValueError):
            shared.load_snapshot(self.root, self.id)

    def test_availability_and_validation_do_not_accept_moss_or_self_resume(self):
        with patch.object(k, 'verify_weights') as verify:
            self.assertEqual({'krea.train': None}, self.worker.available())
            self.worker.validate(self.job)
            verify.assert_not_called()
        for field, value in (('kind', 'moss.train'), ('inputs', {'image': []}),
                             ('params', {**self.params, 'resume_from': 1})):
            old = getattr(self.job, field)
            setattr(self.job, field, value)
            with self.assertRaises(ValueError):
                self.worker.validate(self.job)
            setattr(self.job, field, old)
        k.assets.side_effect = ValueError('missing official RAW')
        self.assertIn('missing official RAW', self.worker.available()['krea.train'])

    def test_prepare_exact_identity_requeue_and_model_content_incompatibility(self):
        state = self.worker.prepare(self.job)
        self.assertEqual(k.LOADER_IDENTITY, state['assets']['loader'])
        self.assertEqual(1, state['adapter_version'])
        self.assertNotIn('preview_prompts', state['config'])
        run = self.root / 'runs/1'
        ck.publish(run, state['fingerprint'], 2, writer)
        self.assertEqual(state, self.worker.prepare(self.job))
        process = shared.read_json(run / 'trainer.json')['config']['process'][0]
        self.assertEqual(('lab_krea', 2, 'krea2'),
                         (process['type'], process['train']['start_step'], process['model']['arch']))
        (self.models / 'dit').write_bytes(b'DIT')
        with self.assertRaisesRegex(ValueError, 'compatib'):
            self.worker.prepare(self.job)

    def test_real_fake_child_reuses_supervision_and_exports_one_adapter_and_native_meta(self):
        moss_worker_tests.WorkerTests.fake_child(self)
        supervise = self.worker.supervise
        def check(command, *args):
            self.assertEqual('krea_trainer.py', Path(command[1]).name)
            return supervise(command, *args)
        self.worker.supervise = check
        updates = []
        files, meta = self.worker.run(self.job, lambda *args: updates.append(args))
        self.assertEqual(['final.safetensors'], files)
        self.assertEqual(files, [p.name for p in self.job.out_dir.iterdir()])
        self.assertEqual(('krea2', k.LOADER_IDENTITY), (meta['base'], meta['assets']['loader']))
        self.assertIn((3, 3, 'training'), updates)

    def test_cancelled_child_saves_but_does_not_export(self):
        moss_worker_tests.WorkerTests.fake_child(self, cancelled=True)
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, lambda *args: None)
        self.assertTrue((self.root / 'runs/1/latest.json').exists())
        self.assertFalse(self.job.out_dir.exists())

    def test_resume_and_missing_final_previews_recover_and_then_do_not_spawn(self):
        self.job.params = {**self.params, 'preview_prompts': ['literal --w 64']}
        self.manifest['config'] = k.normalized_config(k.validate_params(self.job.params))
        self.save()
        state = self.worker.prepare(self.job)
        source = self.root / 'runs/1'
        checkpoint = ck.publish(source, state['fingerprint'], 3, writer)
        def images(stage, manifest):
            self.assertEqual((52, 4.5), (manifest['inference_steps'], manifest['guidance_scale']))
            (stage / '0.png').write_bytes(png(512, 512))
        previews.publish(source, state['fingerprint'], state['config'], 0, images)
        before = (source / 'latest.json').read_bytes()
        self.job.id = 2
        self.job.params = {**self.job.params, 'resume_from': 1}
        calls = []
        def runner(command, run, job, event, log):
            calls.append(command)
            checkpoint = ck.latest(run, state['fingerprint'])
            previews.publish(run, state['fingerprint'], state['config'], 3, images, checkpoint)
            event({'type': 'complete', 'step': 3})
            return 0
        self.worker.supervise = runner
        self.worker.run(self.job, lambda *args: None)
        self.assertEqual(1, len(calls))
        self.assertTrue((self.root / 'runs/2/previews/000000000/0.png').exists())
        self.assertEqual(before, (source / 'latest.json').read_bytes())
        self.assertFalse((source / 'previews/000000003').exists())
        (self.job.out_dir / 'final.safetensors').unlink()
        self.worker.run(self.job, lambda *args: None)
        self.assertEqual(1, len(calls))

    def test_success_without_previews_fails_closed(self):
        self.job.params = {**self.params, 'preview_prompts': ['cat']}
        self.manifest['config'] = k.normalized_config(k.validate_params(self.job.params))
        self.save()
        moss_worker_tests.WorkerTests.fake_child(self)
        with self.assertRaisesRegex(labworker.JobError, 'preview'):
            self.worker.run(self.job, lambda *args: None)
        self.assertFalse(self.job.out_dir.exists())
