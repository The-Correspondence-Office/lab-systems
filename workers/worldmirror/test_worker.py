import unittest
from pathlib import Path
import labworker
from worker import Worker, sample_indices


class Reconstruction(unittest.TestCase):
    def test_video_covers_whole_clip_without_duplicate_frames(self):
        self.assertEqual(sample_indices(301, 30, 1, 3), [0, 150, 300])
        self.assertEqual(sample_indices(3, 1, 5, 8), [0, 1, 2])
        with self.assertRaises(ValueError):
            sample_indices(1, 30, 1, 3)

    def test_rejects_single_image(self):
        job = labworker.Job(1, 'worldmirror.images', {}, {'images': [{}]}, Path('.'))
        with self.assertRaisesRegex(ValueError, 'images'):
            Worker().validate(job)
