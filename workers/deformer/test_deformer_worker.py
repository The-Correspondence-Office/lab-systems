import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import labworker
from deformer_worker import DeFormer


class DeFormerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.worker = DeFormer(root)
        self.source = root / 'song.wav'
        self.job = labworker.Job(1, 'deformer.separate', {}, {'source': [{'path': self.source}]}, root)

    def test_missing_checkpoint(self):
        with self.assertRaisesRegex(ValueError, 'deformer_m.pt'):
            self.worker.validate(self.job)

    def separate(self, stem):
        import numpy as np
        import soundfile as sf
        import torch
        from deformer import Separator, SLOT_NAMES

        class Model(torch.nn.Module):
            cfg = SimpleNamespace(sources=SLOT_NAMES, segment_samples=44100, sample_rate=44100)

            def forward(self, chunks):
                return chunks[:, None].expand(-1, len(SLOT_NAMES), -1, -1) / len(SLOT_NAMES)

        model = Model()
        model.weight = torch.nn.Parameter(torch.zeros(1))
        self.worker.model = Separator(model)
        (self.job.out_dir / 'deformer_m.pt').touch()
        self.job.params['stem'] = stem
        self.worker.validate(self.job)
        sf.write(self.source, np.sin(np.arange(12000)) / 8, 8000)
        names, _ = self.worker.run(self.job, Mock())
        return {name: sf.read(self.job.out_dir / name)[0] for name in names}

    def test_guitar_and_remainder(self):
        import numpy as np
        files = self.separate('ac_guitar')
        self.assertEqual(list(files), ['ac_guitar.wav', 'no_ac_guitar.wav'])
        np.testing.assert_allclose(files['ac_guitar.wav'] * 11, files['no_ac_guitar.wav'], atol=1e-6)

    def test_all(self):
        from deformer import SLOT_NAMES
        files = self.separate('all')
        self.assertEqual(list(files), [name + '.wav' for name in SLOT_NAMES])
        self.assertEqual(files['strings.wav'].shape, (66150, 2))
