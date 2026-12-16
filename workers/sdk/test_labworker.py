import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import labworker


class FakeWorker:
    name = "fake"
    kinds = [{"id": "fake.copy", "title": "Copy", "form": "fake", "output": "image",
              "params": {"type": "object"}, "inputs": [{"field": "image", "media": ["image"], "min": 0, "max": 2}]}]

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()

    def available(self):
        return {"fake.copy": None}

    def validate(self, job):
        if job.params.get("bad"):
            raise ValueError("bad is not allowed")

    def run(self, job, progress):
        for step in range(1, 4):
            self.gate.wait()
            if job.cancelled.is_set():
                raise labworker.Cancelled()
            progress(step, 3, "sampling")
        if job.params.get("fail"):
            raise labworker.JobError("the model said no")
        names = []
        for i, entry in enumerate(job.inputs.get("image", [])):
            name = f"copy-{i}.png"
            (job.out_dir / name).write_bytes(entry["path"].read_bytes())
            names.append(name)
        return names, {"seen": job.params.get("note")}


class SDKTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp())
        self.worker = FakeWorker()
        self.server = labworker.make_server(self.worker, "127.0.0.1", 0, self.work)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.load(error)

    def wait_state(self, job_id, *states):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, status = self.call("GET", f"/jobs/{job_id}")
            if status["state"] in states:
                return status
            time.sleep(0.02)
        self.fail(f"job {job_id} never reached {states}: {status}")

    def job_dir(self, job_id, files=()):
        folder = self.work / str(job_id) / "in"
        folder.mkdir(parents=True)
        for name in files:
            (folder / name).write_bytes(b"png-bytes")

    def test_health_and_availability(self):
        self.assertEqual((200, {"ready": True, "busy": False}), self.call("GET", "/health"))
        self.worker.ready = lambda: False  # for example ComfyUI is still starting
        self.assertEqual((200, {"ready": False, "busy": False}), self.call("GET", "/health"))
        self.assertEqual((200, {"fake.copy": None}), self.call("GET", "/availability"))

    def test_job_runs_and_reports_outputs_progress_and_meta(self):
        self.job_dir(7, ["image-0.png"])
        code, _ = self.call("POST", "/jobs", {"id": 7, "kind": "fake.copy", "params": {"note": "hi"},
                                              "inputs": {"image": [{"file": "in/image-0.png", "media": "image", "role": "x"}]}})
        self.assertEqual(202, code)
        status = self.wait_state(7, "done")
        self.assertEqual([{"file": "out/copy-0.png"}], status["outputs"])
        self.assertEqual({"seen": "hi"}, status["meta"])
        self.assertEqual({"step": 3, "total": 3, "stage": "sampling"}, status["progress"])
        self.assertEqual(b"png-bytes", (self.work / "7" / "out" / "copy-0.png").read_bytes())

    def test_one_job_at_a_time(self):
        self.worker.gate.clear()
        self.job_dir(1)
        self.job_dir(2)
        self.assertEqual(202, self.call("POST", "/jobs", {"id": 1, "kind": "fake.copy", "params": {}, "inputs": {}})[0])
        self.assertEqual({"ready": True, "busy": True}, self.call("GET", "/health")[1])
        self.assertEqual(409, self.call("POST", "/jobs", {"id": 2, "kind": "fake.copy", "params": {}, "inputs": {}})[0])
        self.worker.gate.set()
        self.wait_state(1, "done")

    def test_failures_validation_and_unknown_jobs(self):
        self.job_dir(3)
        self.assertEqual(202, self.call("POST", "/jobs", {"id": 3, "kind": "fake.copy", "params": {"fail": True}, "inputs": {}})[0])
        self.assertEqual("the model said no", self.wait_state(3, "failed")["error"])
        code, body = self.call("POST", "/jobs", {"id": 4, "kind": "fake.copy", "params": {"bad": True}, "inputs": {}})
        self.assertEqual((400, "bad is not allowed"), (code, body["error"]))
        self.assertEqual(400, self.call("POST", "/jobs", {"id": 5, "kind": "nope", "params": {}, "inputs": {}})[0])
        self.assertEqual(404, self.call("GET", "/jobs/99")[0])
        self.assertEqual(400, self.call("POST", "/jobs", {"id": True, "kind": "fake.copy", "params": {}, "inputs": {}})[0])

    def test_input_paths_cannot_leave_the_job_folder(self):
        self.job_dir(6)
        for file in ["../5/in/x.png", "/etc/passwd", "in/missing.png"]:
            code, _ = self.call("POST", "/jobs", {"id": 6, "kind": "fake.copy", "params": {},
                                                  "inputs": {"image": [{"file": file, "media": "image"}]}})
            self.assertEqual(400, code, file)

    def test_cancel(self):
        self.worker.gate.clear()
        self.job_dir(8)
        self.call("POST", "/jobs", {"id": 8, "kind": "fake.copy", "params": {}, "inputs": {}})
        self.assertEqual(200, self.call("POST", "/jobs/8/cancel")[0])
        self.worker.gate.set()
        self.wait_state(8, "cancelled")
        self.assertEqual(404, self.call("POST", "/jobs/99/cancel")[0])


class SchemaHelperTests(unittest.TestCase):
    def test_choice(self):
        self.assertEqual({"type": "string", "default": "b", "description": "note",
                          "oneOf": [{"const": "a", "title": "A"}, {"const": "b", "title": "B"}]},
                         labworker.choice({"a": "A", "b": "B"}, "b", "note"))


class CLITests(unittest.TestCase):
    def test_manifest_command(self):
        script = Path(tempfile.mkdtemp()) / "main.py"
        script.write_text("import labworker\nclass W:\n    name='w'\n    kinds=[{'id':'w.x'}]\nlabworker.main(W())\n")
        out = subprocess.run([sys.executable, str(script), "manifest"], capture_output=True, text=True, check=True,
                             env={"PYTHONPATH": str(Path(__file__).parent)})
        self.assertEqual({"worker": "w", "kinds": [{"id": "w.x"}]}, json.loads(out.stdout))


if __name__ == "__main__":
    unittest.main()
