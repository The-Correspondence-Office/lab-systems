import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
import checkpoints as ck
import contract as c
import moss_train_worker as mw
from supervisor import supervise
from test_checkpoints import writer
import test_contract


class WorkerTests(test_contract.SnapshotTests):
    def setUp(self):
        super().setUp()
        self.params = {'name': 'A run', 'base': 'sft', 'dataset': self.id, 'steps': 3, 'save_every': 2}
        self.manifest['config'] = {key: value for key, value in c.validate_params(self.params).items()
                                   if key in c.CONFIG_KEYS}
        self.save()
        self.models = self.root / 'models'
        self.models.mkdir()
        for filename in ('dit', 'text', 'vae'):
            (self.models / filename).write_bytes(filename.encode())
        paths = {'transformer': str(self.models / 'dit'), 'text_encoder': str(self.models / 'text'),
                 'vae': str(self.models / 'vae'), 'bundle': str(self.models), 'bundle_lock': {}, 'weights': {}}
        self.asset_patch = patch.object(mw, 'assets', return_value=paths)
        self.asset_patch.start()
        self.addCleanup(self.asset_patch.stop)
        self.worker = mw.MossTrainWorker(self.root, self.models)
        self.job = labworker.Job(1, 'moss.train', self.params, {}, self.root / 'work/1/out')

    def fake_child(self, cancelled=False, bad_exit=False):
        script = self.root / 'fake.py'
        script.write_text(f'''import sys,os,json
sys.path.insert(0,{str(Path(__file__).parent.resolve())!r})
import checkpoints as ck
from pathlib import Path
run=Path(sys.argv[-1]); state=json.loads((run/'run.json').read_text())
def writer(path):
    (path/'adapter.safetensors').write_bytes(b'lora')
    (path/'optimizer.pt').write_bytes(b'optimizer')
fd=int(os.environ['LAB_EVENT_FD'])
for step in (2,3):
    ck.publish(run,state['fingerprint'],step,writer)
    os.write(fd,(json.dumps({{'type':'progress','step':step,'total':3}})+'\\n').encode())
os.write(fd,b'{{"type":"{'cancelled' if cancelled else 'complete'}","step":3}}\\n')
raise SystemExit({5 if bad_exit else 0})
''')
        def runner(command, cwd, job, event, log, **kwargs):
            return supervise([sys.executable, str(script), str(cwd)], cwd, job, event, log, poll=.01)
        self.worker.supervise = runner

    def test_retry_rejects_corrupt_run_identity_with_original_fingerprint(self):
        state = self.worker.prepare(self.job)
        path = self.root / 'runs/1/run.json'
        for change in ({'subject_masks': {'unexpected.png': None}}, {'optimizer': 'other'}):
            with self.subTest(change=change):
                ck.atomic_json(path, {**state, **change})
                with self.assertRaisesRegex(ValueError, 'persistent run'):
                    self.worker.prepare(self.job)

    def test_prepare_retry_after_interrupted_snapshot_copy(self):
        copyfile = c.shutil.copyfile
        for job_id, suffix in enumerate(('.png', '.txt'), start=1):
            with self.subTest(suffix=suffix):
                self.job.id = job_id
                target = self.root / f'runs/{job_id}/dataset'
                def interrupted_copy(source, destination):
                    self.assertEqual(target.resolve(), Path(destination).parent.resolve())
                    if Path(source).suffix == suffix:
                        Path(destination).write_bytes(b'truncated')
                        raise OSError('interrupted copy')
                    return copyfile(source, destination)
                with patch.object(c.shutil, 'copyfile', side_effect=interrupted_copy):
                    with self.assertRaisesRegex(OSError, 'interrupted copy'):
                        self.worker.prepare(self.job)
                self.assertFalse((target / ('b' * 32 + suffix)).exists())
                self.assertEqual([], list(target.glob('.lab-stage-*.tmp')))
                state = self.worker.prepare(self.job)
                self.assertEqual(state, c.read_json(target.parent / 'run.json'))
                self.assertEqual(b'image', (target / ('b' * 32 + '.png')).read_bytes())
                self.assertEqual('a caption', (target / ('b' * 32 + '.txt')).read_text())

    def test_availability_accepts_either_verified_base(self):
        paths = mw.assets.return_value
        for available_bases in ({'sft'}, {'base'}, {'sft', 'base'}, set()):
            with self.subTest(available_bases=available_bases):
                def assets(models, base):
                    if base not in available_bases:
                        raise ValueError(f'missing training base: {base}')
                    return paths
                mw.assets.side_effect = assets
                reason = self.worker.available()['moss.train']
                self.assertEqual(bool(available_bases), reason is None)
                for selected in ('sft', 'base'):
                    self.job.params = {**self.params, 'base': selected}
                    self.manifest['config']['base'] = selected
                    self.save()
                    if selected in available_bases:
                        self.worker.validate(self.job)
                    else:
                        with self.assertRaisesRegex(ValueError, selected):
                            self.worker.validate(self.job)

    def test_availability_requires_shared_assets(self):
        for error in (ValueError('missing text encoder'), OSError('unreadable offline bundle')):
            with self.subTest(error=error):
                mw.assets.side_effect = error
                self.assertIn(str(error), self.worker.available()['moss.train'])
                with self.assertRaises(type(error)):
                    self.worker.validate(self.job)

    def test_fake_child_progress_one_final_output_and_registry_meta(self):
        self.fake_child()
        updates = []
        files, meta = self.worker.run(self.job, lambda *args: updates.append(args))
        self.assertEqual(['final.safetensors'], files)
        self.assertEqual(['final.safetensors'], [p.name for p in self.job.out_dir.iterdir()])
        self.assertEqual(b'lora', (self.job.out_dir / files[0]).read_bytes())
        self.assertEqual(('sft', 'A run', self.id), (meta['base'], meta['name'], meta['dataset']))
        self.assertEqual(c.validate_params(self.params)['rank'], meta['config']['rank'])
        self.assertIn((3, 3, 'training'), updates)
        self.assertTrue((self.root / 'runs/1/latest.json').is_file())
        self.assertFalse(list(self.snap.glob('**/optimizer.pt')))

    def test_failed_and_cancelled_child_never_export(self):
        for cancel, failed in ((True, False), (False, True)):
            self.job.id += 1
            self.fake_child(cancelled=cancel, bad_exit=failed)
            with self.subTest(cancel=cancel), self.assertRaises(labworker.Cancelled if cancel else labworker.JobError):
                self.worker.run(self.job, lambda *args: None)
            self.assertFalse((self.job.out_dir / 'final.safetensors').exists())
            self.assertTrue((self.root / f'runs/{self.job.id}/latest.json').is_file())

    def test_pre_cancelled_job_does_not_start_child(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, lambda *args: None)
        self.assertFalse((self.root / 'runs/1').exists())

    def test_requeue_uses_own_checkpoint_and_rejects_modified_config(self):
        state = self.worker.prepare(self.job)
        run = self.root / 'runs/1'
        ck.publish(run, state['fingerprint'], 2, writer)
        prepared = self.worker.prepare(self.job)
        config = c.read_json(run / 'trainer.json')
        self.assertEqual(2, config['config']['process'][0]['train']['start_step'])
        self.assertEqual(state['fingerprint'], prepared['fingerprint'])
        self.job.params = {**self.params, 'rank': 32}
        with self.assertRaisesRegex(ValueError, 'compatib'):
            self.worker.prepare(self.job)

    def test_explicit_resume_validates_pair_and_keeps_source_untouched(self):
        state = self.worker.prepare(self.job)
        ck.publish(self.root / 'runs/1', state['fingerprint'], 2, writer)
        before = (self.root / 'runs/1/latest.json').read_bytes()
        self.job.id = 2
        self.job.params = {**self.params, 'resume_from': 1}
        self.worker.prepare(self.job)
        self.assertEqual(2, ck.latest(self.root / 'runs/2', state['fingerprint'])['step'])
        self.assertEqual(before, (self.root / 'runs/1/latest.json').read_bytes())
        self.job.id = 3
        self.job.params = {**self.job.params, 'learning_rate': 2e-4}
        with self.assertRaises(ValueError):
            self.worker.prepare(self.job)

    def test_continue_to_more_steps_keeps_state_and_eligible_previews(self):
        import previews as p
        from test_previews import png
        self.enable_previews()
        state = self.worker.prepare(self.job)
        source = self.root / 'runs/1'
        def images(stage, manifest):
            (stage / '0.png').write_bytes(png(768, 768))
        p.publish(source, state['fingerprint'], state['config'], 0, images)
        for step in (2, 3):
            checkpoint = ck.publish(source, state['fingerprint'], step, writer)
            p.publish(source, state['fingerprint'], state['config'], step, images, checkpoint)
        self.job.id = 2
        self.job.params = {**self.job.params, 'steps': 6, 'resume_from': 1}
        self.worker.validate(self.job)
        extended = self.worker.prepare(self.job)
        target = self.root / 'runs/2'
        self.assertNotEqual(state['fingerprint'], extended['fingerprint'])
        self.assertEqual(3, ck.latest(target, extended['fingerprint'])['step'])
        self.assertEqual(3, c.read_json(target / 'trainer.json')['config']['process'][0]['train']['start_step'])
        # Step 3 was the old final step; with 6 steps and saves every 2 it has no preview slot.
        self.assertEqual([0, 2], p.inventory(target, extended['config'])[0])
        self.job.id = 3
        self.job.params = {**self.job.params, 'steps': 2}
        with self.assertRaises(ValueError):
            self.worker.prepare(self.job)

    def test_validate_rejects_ordinary_inputs_and_self_resume(self):
        self.worker.validate(self.job)
        self.job.inputs = {'image': []}
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)
        self.job.inputs = {}
        self.job.params = {**self.params, 'resume_from': 1}
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_config_is_fixed_headless_and_explicit_local_assets(self):
        state = self.worker.prepare(self.job)
        config = c.read_json(self.root / 'runs/1/trainer.json')
        process = config['config']['process'][0]
        self.assertEqual(0, process['save']['save_every'])
        self.assertTrue(process['train']['disable_sampling'])
        self.assertTrue(process['train']['skip_first_sample'])
        self.assertEqual(1, process['train']['gradient_accumulation'])
        self.assertNotIn('gradient_accumulation_steps', process['train'])
        self.assertEqual('convrot8', process['model']['qtype_te'])
        self.assertEqual('moss_image', process['model']['arch'])
        self.assertEqual(['layers.22.'], process['network']['network_kwargs']['ignore_if_contains'])
        self.assertTrue(process['model']['name_or_path'].startswith(str(self.models)))
        self.assertNotEqual(self.params['name'], config['config']['name'])
        self.assertEqual(str((self.root / 'runs/1/dataset').resolve()), process['datasets'][0]['folder_path'])

    def test_model_content_change_incompatible_even_same_size(self):
        self.worker.prepare(self.job)
        (self.models / 'dit').write_bytes(b'DIT')
        with self.assertRaises(ValueError):
            self.worker.prepare(self.job)

    def test_delayed_checkpoint_events_can_follow_newer_atomic_save(self):
        def runner(command, run, job, event, log):
            state = c.read_json(run / 'run.json')
            ck.publish(run, state['fingerprint'], 2, writer)
            ck.publish(run, state['fingerprint'], 3, writer)
            event({'type': 'checkpoint', 'step': 2})
            event({'type': 'checkpoint', 'step': 3})
            event({'type': 'complete', 'step': 3})
            return 0
        self.worker.supervise = runner
        self.assertEqual(['final.safetensors'], self.worker.run(self.job, lambda *args: None)[0])

    def enable_previews(self):
        self.job.params = {**self.params, 'preview_prompts': ['literal --w 64']}
        self.manifest['config'] = c.normalized_config(c.validate_params(self.job.params))
        self.save()

    def test_legacy_state_config_omits_empty_preview_fields(self):
        state = self.worker.prepare(self.job)
        self.assertNotIn('preview_prompts', state['config'])
        self.assertNotIn('preview_steps', state['config'])
        self.assertEqual(1, state['adapter_version'])

    def test_final_checkpoint_launches_child_for_missing_previews_and_then_reuses(self):
        import previews as p
        from test_previews import png
        self.enable_previews()
        state = self.worker.prepare(self.job)
        run = self.root / 'runs/1'
        final = ck.publish(run, state['fingerprint'], 3, writer)
        calls = []
        def runner(command, cwd, job, event, log):
            calls.append(command)
            def images(stage, manifest):
                for item in manifest['images']:
                    (stage / item['file']).write_bytes(png(768, 768))
            p.publish(run, state['fingerprint'], state['config'], 0, images)
            p.publish(run, state['fingerprint'], state['config'], 3, images, final)
            event({'type': 'complete', 'step': 3})
            return 0
        self.worker.supervise = runner
        self.worker.run(self.job, lambda *args: None)
        self.assertEqual(1, len(calls))
        (self.job.out_dir / 'final.safetensors').unlink()
        self.worker.run(self.job, lambda *args: None)
        self.assertEqual(1, len(calls))

    def test_success_event_without_required_previews_never_exports(self):
        self.enable_previews()
        self.fake_child()
        with self.assertRaisesRegex(labworker.JobError, 'preview'):
            self.worker.run(self.job, lambda *args: None)
        self.assertFalse((self.job.out_dir / 'final.safetensors').exists())

    def test_prepare_copies_verified_previews_even_after_interrupted_resume_copy(self):
        import previews as p
        from test_previews import png
        self.enable_previews()
        state = self.worker.prepare(self.job)
        source = self.root / 'runs/1'
        checkpoint = ck.publish(source, state['fingerprint'], 2, writer)
        def images(stage, manifest):
            (stage / '0.png').write_bytes(png(768, 768))
        p.publish(source, state['fingerprint'], state['config'], 0, images)
        p.publish(source, state['fingerprint'], state['config'], 2, images, checkpoint)
        self.job.id = 2
        self.job.params = {**self.job.params, 'resume_from': 1}
        copyfile = p.shutil.copyfile
        def interrupted(source, target):
            if str(target).endswith('.png'):
                raise OSError('interrupted')
            return copyfile(source, target)
        with patch.object(p.shutil, 'copyfile', side_effect=interrupted):
            with self.assertRaises(OSError):
                self.worker.prepare(self.job)
        self.assertEqual(2, ck.latest(self.root / 'runs/2', state['fingerprint'])['step'])
        self.worker.prepare(self.job)
        for step in (0, 2):
            self.assertEqual(p.verify(source, state['fingerprint'], state['config'], step),
                             p.verify(self.root / 'runs/2', state['fingerprint'], state['config'], step))
