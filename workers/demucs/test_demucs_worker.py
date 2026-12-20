import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import labworker
import demucs_worker as dw


class DemucsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.worker = dw.Demucs(root)
        self.source = root / 'input.wav'
        self.job = labworker.Job(1, 'demucs.separate', {}, {'source': [{'path': self.source}]}, root)

    def test_missing_model(self):
        self.assertIn(dw.WEIGHTS, self.worker.available()[self.job.kind])
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_validation(self):
        (self.job.out_dir / dw.WEIGHTS).touch()
        self.worker.validate(self.job)
        self.job.params['stem'] = 'guitar'
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)
        self.job.params.clear()
        self.job.inputs.clear()
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_cancel_before_decode(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, Mock())

    def test_opposite_phase(self):
        import torch
        mix = torch.tensor([[1., -1.], [-1., 1.]])
        model = torch.nn.Identity()
        model.segment, model.sources = 1, ['other']
        with patch('demucs.apply.apply_model', return_value=mix[None, None].clone()):
            self.assertTrue(dw.separate(model, mix, self.job, Mock())['other'].isfinite().all())

    def test_bad_media(self):
        self.source.write_bytes(b'not audio')
        with self.assertRaisesRegex(labworker.JobError, 'audio'):
            self.worker.run(self.job, Mock())

    def separate(self, stem):
        import numpy as np
        import soundfile as sf
        sf.write(self.source, np.sin(np.arange(8000)) / 8, 8000)
        self.job.params['stem'] = stem
        self.worker.model = Mock()
        with patch.object(self.worker, 'separate', side_effect=lambda model, mix, job, progress: {
                name: mix * gain for name, gain in zip(('vocals', 'bass', 'other', 'drums'), (.4, .3, .2, .1))}):
            names, _ = self.worker.run(self.job, Mock())
        return {name: sf.read(self.job.out_dir / name)[0] for name in names}

    def test_selected_and_complement(self):
        import numpy as np
        outputs = self.separate('bass')
        self.assertEqual(list(outputs), ['bass.wav', 'no_bass.wav'])
        np.testing.assert_allclose(outputs['bass.wav'] * 7, outputs['no_bass.wav'] * 3, atol=1e-6)

    def test_all_stems_are_stereo(self):
        outputs = self.separate('all')
        self.assertEqual(set(outputs), {'vocals.wav', 'bass.wav', 'other.wav', 'drums.wav'})
        for audio in outputs.values():
            self.assertEqual(audio.shape, (44100, 2))
