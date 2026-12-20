import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import labworker
import tatami_worker as t


class TatamiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.job = labworker.Job(1, 'tatami.material', {}, {'image': [{'path': root / 'in.png'}]}, root)
        self.comfy = Mock()
        self.comfy.stage.return_value = 'lab/1/in.png'
        self.worker = t.TatamiWorker(self.comfy, root)

    def test_input_contract(self):
        for params, inputs in [({}, {}), ({}, {'image': [{}] * 2}), ({}, {'image': [{'media': 'video'}]}),
                               ({'periodic': 1}, self.job.inputs), ({'prompt': 'x'}, self.job.inputs)]:
            self.job.params, self.job.inputs = params, inputs
            with self.assertRaises(ValueError):
                t.check(self.job)

    def test_missing_weights(self):
        self.assertIn('comfy_tatami_height', self.worker.available()[self.job.kind])

    def test_order_and_png_formats(self):
        maps = ['basecolor', 'normal', 'height', 'roughness', 'ao']
        self.comfy.run.return_value = [f'{name}_00001.png' for name in maps]
        for name in self.comfy.run.return_value:
            (self.job.out_dir / name).touch()
        files, _ = self.worker.run(self.job, None)
        self.assertEqual(files, [f'{name}.png' for name in maps])
        graph = self.comfy.run.call_args.args[1]
        saves = [n['inputs'] for n in graph.values() if n['class_type'] == 'SaveImageAdvanced']
        self.assertEqual([Path(s['filename_prefix']).name for s in saves], maps)
        self.assertEqual([s['format.bit_depth'] for s in saves], ['8-bit'] * 2 + ['16-bit'] + ['8-bit'] * 2)
        sources = [graph[s['images'][0]] for s in saves]
        self.assertEqual([n['inputs'].get('prediction', n['class_type']) for n in sources],
                         ['albedo', 'normals', 'depth', 'VAEDecode', 'VAEDecode'])

    def test_periodic_wraps_model_and_all_vaes(self):
        for periodic in (False, True):
            graph = t.workflow('in.png', 1, periodic)
            wraps = [n['inputs'] for n in graph.values() if n['class_type'].startswith('SeamlessTiling')]
            self.assertEqual(len(wraps), 4 if periodic else 0)
            self.assertTrue(all(w['tile_x'] and w['tile_y'] for w in wraps))

    def test_partial_run_fails_and_cleans_up(self):
        self.comfy.run.return_value = ['basecolor_00001.png']
        with self.assertRaises(labworker.JobError):
            self.worker.run(self.job, None)
        self.comfy.cleanup.assert_called_with(self.job)

    def test_each_prediction_uses_one_lora_on_the_same_velocity_model(self):
        graph = t.workflow('in.png', 1, True)
        loras = [n['inputs'] for n in graph.values() if n['class_type'] == 'LoraLoaderModelOnly']
        self.assertEqual(len({n['lora_name'] for n in loras}), 5)
        models = {n['model'][0] for n in loras}
        self.assertEqual(len(models), 1)
        self.assertEqual(graph[models.pop()]['inputs']['sampling'], 'img_to_img_velocity')
