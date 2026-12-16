import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

import labworker
import mock_worker


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"]


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class MockWorkerTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.worker = mock_worker.MockWorker()

    def job(self, kind, params, inputs=None):
        out = self.work / "out"
        out.mkdir(exist_ok=True)
        return labworker.Job(1, kind, {**defaults(kind), **params}, inputs or {}, out)

    def run_job(self, job):
        steps = []
        names, meta = self.worker.run(job, lambda step, total, stage=None: steps.append((step, total)))
        return names, meta, steps

    def test_image_outputs_follow_size_count_and_seed(self):
        names, meta, steps = self.run_job(self.job("mock.image", {"prompt": "a", "seed": 3, "width": 96, "height": 64, "outputs": 2, "steps": 3}))
        self.assertEqual(2, len(names))
        self.assertEqual([(1, 3), (2, 3), (3, 3)], steps)
        stream = probe(self.work / "out" / names[0])[0]
        self.assertEqual((96, 64), (stream["width"], stream["height"]))
        self.assertEqual(3, meta["seed"])

    def test_image_with_an_input_uses_it(self):
        source = self.work / "in.png"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=32x32", "-frames:v", "1", str(source)], check=True)
        names, _, _ = self.run_job(self.job("mock.image", {"prompt": "a", "width": 64, "height": 64},
                                            {"image": [{"path": source, "media": "image"}]}))
        self.assertEqual((64, 64), (probe(self.work / "out" / names[0])[0]["width"], 64))

    def test_video_has_picture_and_sound(self):
        names, _, _ = self.run_job(self.job("mock.video", {"prompt": "a", "duration": 1}))
        kinds = sorted(stream["codec_type"] for stream in probe(self.work / "out" / names[0]))
        self.assertEqual(["audio", "video"], kinds)

    def test_planned_failure_and_cancel(self):
        with self.assertRaises(labworker.JobError):
            self.run_job(self.job("mock.image", {"prompt": "a", "fail_at": 2}))
        job = self.job("mock.image", {"prompt": "a", "steps": 50, "step_ms": 50})
        threading.Timer(0.1, job.cancelled.set).start()
        with self.assertRaises(labworker.Cancelled):
            self.run_job(job)

    def test_unavailable_kinds_from_the_environment(self):
        worker = mock_worker.MockWorker(unavailable="mock.video")
        self.assertEqual({"mock.image": None, "mock.video": "disabled by MOCK_UNAVAILABLE"}, worker.available())


def defaults(kind):
    spec = next(k for k in mock_worker.MockWorker.kinds if k["id"] == kind)
    return {name: prop["default"] for name, prop in spec["params"]["properties"].items() if "default" in prop}


if __name__ == "__main__":
    unittest.main()
