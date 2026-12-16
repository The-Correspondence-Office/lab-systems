import json
import shutil
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile, ZIP_STORED

import labworker
import worker
import run


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.job = labworker.Job(1, worker.VIEWS, {}, {'video': [{'path': Path('source.mp4')}]}, Path('.'))

    def test_settings(self):
        self.job.params = dict(model='base', layer_pitches='-10, 15', views_per_layer=9)
        options = worker.options(self.job)
        self.assertFalse(options['enable_turbo'])
        self.assertEqual(options['layer_pitches'], [-10, 15])
        for bad in [dict(layer_pitches='46'), dict(views_per_layer=7), dict(checkpoint_path='user.pt')]:
            self.job.params = bad
            with self.assertRaises(ValueError):
                worker.Worker().validate(self.job)

    def test_slots(self):
        self.job.inputs['references'] = [{}] * 5
        with self.assertRaisesRegex(ValueError, 'references'):
            worker.Worker().validate(self.job)
        self.job.kind = worker.RECONSTRUCT
        self.job.inputs = {'views': [{}]}
        self.job.params = {'steps': 500, 'batch_size': 1}
        worker.Worker().validate(self.job)
        self.job.params['image_scale'] = 0.34
        with self.assertRaisesRegex(ValueError, 'image_scale'):
            worker.Worker().validate(self.job)
        self.job.params.clear()
        self.job.inputs['views'].append({})
        with self.assertRaises(ValueError):
            worker.Worker().validate(self.job)

    def test_cancel_stops_process_group(self):
        with tempfile.TemporaryDirectory() as tmp, patch('worker.subprocess.Popen') as popen, patch('worker.os.killpg') as kill:
            self.job.out_dir = Path(tmp) / 'out'
            proc = popen.return_value.__enter__.return_value
            proc.poll.return_value = None
            self.job.cancelled.set()
            with self.assertRaises(labworker.Cancelled):
                worker.Worker().run(self.job, lambda *args: None)
            kill.assert_called_once_with(proc.pid, worker.signal.SIGKILL)


try:
    from fdanyone import assets
except ImportError:
    assets = None


@unittest.skipUnless(assets, 'Add the 4DAnyone checkout to PYTHONPATH')
class UpstreamTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scene = self.root / 'scene.zip'

    def test_inference_receives_reference_paths(self):
        import inspect
        from inference import inference

        job = labworker.Job(1, worker.VIEWS, {'model': 'base'}, {}, self.root)
        with patch('run.missing', return_value=None), patch('inference.inference') as infer, patch('run.pack_views'):
            run.execute(self.root, job.kind, worker.options(job), ['source.mp4', 'ref.mp4'])
        args = inspect.signature(inference).bind(**infer.call_args.kwargs).arguments
        self.assertEqual(args['reference_video_paths'], ['ref.mp4'])
        self.assertFalse(args['enable_turbo'])

    def test_training_and_export(self):
        from fdanyone.reconstruction.settings import training_settings

        job = labworker.Job(1, worker.RECONSTRUCT, {'steps': 500, 'batch_size': 1}, {}, self.root)
        export = Mock()
        export.pack.return_value = {'frames': 121}
        with patch('run.missing', return_value=None), patch('run.stage_views'), \
                patch('fdanyone.reconstruction.pipeline.run', autospec=True) as train, \
                patch.dict('sys.modules', export4d=export):
            result = run.execute(self.root, job.kind, worker.options(job), ['views.zip'])
        settings = training_settings(train.call_args.args[2])
        self.assertEqual((settings['steps'], settings['batch_size']), (500, 1))
        export.pack.assert_called_once_with(train.call_args.args[1], self.scene)
        self.assertEqual(result, {'frames': 121})

    def test_separate_availability(self):
        for name in (*assets.MODEL_FILES, *(f'birefnet/{n}' for n in assets.BIREFNET_FILES)):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        for name in ('hmr4d/__init__.py', 'tools/demo/demo.py'):
            path = self.root / 'third_party/GVHMR' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with patch.object(run, 'MODELS', self.root), patch.object(run, 'ROOT', self.root):
            available = worker.Worker().available()
            self.assertIsNone(available[worker.RECONSTRUCT])
            self.assertIn('SMPLX_NEUTRAL.npz', available[worker.VIEWS])
            smpl = self.root / assets.SMPLX_MODEL
            smpl.parent.mkdir(parents=True)
            smpl.touch()
            self.assertIsNone(worker.Worker().available()[worker.VIEWS])
            (self.root / assets.BIREFNET_DIR / next(iter(assets.BIREFNET_FILES))).unlink()
            self.assertIsNone(worker.Worker().available()[worker.CAPTURE])

    def test_round_trip_without_source(self):
        import numpy as np
        from fdanyone.video import write_video
        from fdanyone.reconstruction.pipeline import source_identity
        from fdanyone.reconstruction.prepare import prepare

        source = self.root / 'original'
        fps = Fraction(30000, 1001)
        frames = [np.zeros((1280, 704, 3), np.uint8)] * 121
        video = write_video(iter(frames), source / 'videos/00.mp4', fps, preset='ultrafast')
        cameras = []
        for i in range(6):
            if i:
                shutil.copyfile(video, video.with_name(f'{i:02}.mp4'))
            cameras.append(dict(camera_id=i, K=np.eye(3).tolist(), camera_to_world=np.eye(4).tolist(),
                                video=f'videos/{i:02}.mp4', image_width=704, image_height=1280))
        (source / 'cameras.json').write_text(json.dumps(dict(camera_model='OPENCV', cameras=cameras)))
        output = dict(target_views=6, frames_per_video=121, width=704, height=1280, fps=str(fps))
        (source / 'metadata.json').write_text(json.dumps(dict(output=output, input={'filename': 'gone.mp4'})))
        (source / 'motion.pt').touch()
        meta = run.pack_views(source, self.scene)
        shutil.rmtree(source)
        with ZipFile(self.scene) as z:
            self.assertEqual(meta, dict(views=6, fps=float(fps), frame_count=121))
            self.assertTrue(all(i.compress_type == ZIP_STORED for i in z.infolist()))
            self.assertTrue(z.read('preview.jpg').startswith(b'\xff\xd8'))
            self.assertNotIn('motion.pt', z.namelist())
            self.assertIn('view_000.mp4', z.namelist())
        staged = self.root / 'staged'
        run.stage_views(self.scene, staged)
        self.assertTrue(source_identity(staged))
        with patch('fdanyone.reconstruction.prepare.make_masks'), patch('fdanyone.download.ensure_foreground_model'), \
                patch('fdanyone.reconstruction.data.TrainingData'):
            prepare(staged, self.root / 'training')
        self.assertTrue((self.root / 'training/images/05/000120.jpg').exists())
        with ZipFile(self.scene, 'a') as z:
            z.writestr('../latest.pt', 'not a checkpoint')
        with self.assertRaises(ValueError):
            run.stage_views(self.scene, self.root / 'bad')
        self.assertFalse((self.root / 'latest.pt').exists())


class ProgressTest(unittest.TestCase):
    def test_training_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'reconstruction').mkdir()
            (work / 'reconstruction/train.jsonl').write_text('{"step": 500}\n{"step": 600}\n')
            self.assertEqual(worker.training_progress(work, 100000), (600, 100000, 'Train 4D scene'))


if __name__ == '__main__':
    unittest.main()
