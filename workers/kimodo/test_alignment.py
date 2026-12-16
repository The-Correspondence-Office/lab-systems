import tempfile
import unittest
from pathlib import Path

import numpy as np

import alignment


class TestAlignment(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.x = rng.normal(size=(100, 3)) + 2
        q, _ = np.linalg.qr(rng.normal(size=(5, 3)))
        self.y = 2.5 * self.x @ q.T + np.arange(5)

    def test_rotation_scale_and_offset(self):
        scores, _ = alignment.evaluate(self.x, self.y)
        self.assertLess(scores['rotation']['rmse'], 1e-12)
        self.assertLess(scores['rotation']['cosine_error'], 1e-12)

    def test_ridge_handles_unequal_scales(self):
        scores, _ = alignment.evaluate(self.x, self.y * np.arange(5))
        self.assertLess(scores['ridge']['rmse'], 0.2)
        self.assertGreater(scores['rotation']['rmse'], 1)

    def test_holdout_does_not_change_fit(self):
        y = self.y.copy()
        y[np.random.default_rng(42).permutation(len(y))[:20]] += 5
        scores, maps = alignment.evaluate(self.x, y)
        _, clean = alignment.evaluate(self.x, self.y)
        for method in maps:
            self.assertAlmostEqual(scores[method]['rmse'], 5, delta=0.1)
            for key in ('weight', 'bias'):
                np.testing.assert_array_equal(maps[method][key], clean[method][key])

    def test_bad_pairs(self):
        for x in (self.x[:-1], self.x[:, 0], self.x * np.nan, self.x[:, :0]):
            with self.assertRaises(ValueError):
                alignment.evaluate(x, self.y)

    def test_linear_export(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.save(path / 'x.npy', self.x)
            np.save(path / 'y.npy', self.y)
            alignment.main([str(path / 'x.npy'), str(path / 'y.npy'), '--out', tmp])
            for method in ('rotation', 'ridge'):
                layer = torch.nn.Linear(3, 5)
                with np.load(path / f'{method}.npz') as data:
                    layer.load_state_dict({k: torch.from_numpy(data[k]) for k in data})
                pred = layer(torch.tensor(self.x, dtype=torch.float32)).detach().numpy()
                np.testing.assert_allclose(pred, self.y, atol=1e-5 if method == 'rotation' else 0.2)
