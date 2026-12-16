import unittest
import numpy as np
from capture import bvh


class MotionTest(unittest.TestCase):
    def test_bvh_with_root_travel_and_rotation(self):
        pose = np.zeros((2, 22, 3))
        pose[1, 0, 2] = np.pi / 2
        result = bvh(np.zeros((22, 3)), pose, np.array([[0,0,0],[1,0,0]]), 20)
        self.assertIn('Frames: 2', result)
        last = list(map(float, result.splitlines()[-1].split()))
        self.assertEqual(len(last), 69)
        self.assertEqual(last[:4], [100, 0, 0, 90])
