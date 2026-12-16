import unittest
import numpy as np
from export4d import records, cameras


class Export(unittest.TestCase):
    def test_moving_gaussian(self):
        row = records(np.array([[1, 2, 3]]), np.array([[2, 0, 0]]), [[0.5]], [[1]],
                      np.array([np.diag([1., 4., 9.])]), np.array([[0., .5, 1.]]), [[.5]])
        self.assertEqual(len(row), 52)
        data = np.frombuffer(row, '<f4', 11)
        np.testing.assert_allclose(data[:3] + (1 - data[6])*data[3:6], [2, 2, 3])
        np.testing.assert_allclose(data[7:], [1, 1, 2, 3])
        self.assertEqual(list(row[44:48]), [0, 128, 255, 128])

    def test_camera_in_training_coordinates(self):
        pose = np.eye(4)
        pose[2, 3] = 3
        frame = cameras([dict(w2c=pose, width=4, height=6, K=[])], .1)[0]
        self.assertAlmostEqual(frame['c2w'][2][3], -30)
