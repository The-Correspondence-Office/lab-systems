import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import labworker
from labcomfy import Comfy


class FakeComfy:
    """Just enough of the ComfyUI HTTP API: /prompt, /history, /interrupt, /system_stats, /object_info."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.prompts = []
        self.interrupted = False
        self.polls_until_done = 2
        self.result = "success"
        self.reject = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/system_stats":
                    self.send(200, {"system": {}})
                elif self.path == "/object_info":
                    self.send(200, {"KSampler": {}, "SaveImage": {}})
                elif self.path.startswith("/history/"):
                    fake.polls_until_done -= 1
                    if fake.polls_until_done > 0 and not fake.interrupted:
                        self.send(200, {})
                        return
                    prompt_id = self.path.rsplit("/", 1)[1]
                    if fake.interrupted:
                        status = {"status_str": "error", "completed": False,
                                  "messages": [["execution_interrupted", {}]]}
                        self.send(200, {prompt_id: {"status": status, "outputs": {}}})
                    elif fake.result == "error":
                        status = {"status_str": "error", "completed": False,
                                  "messages": [["execution_error", {"exception_message": "CUDA out of memory", "node_type": "KSampler"}]]}
                        self.send(200, {prompt_id: {"status": status, "outputs": {}}})
                    else:
                        (fake.output_dir / "lab").mkdir(parents=True, exist_ok=True)
                        (fake.output_dir / "lab" / "x_00001_.png").write_bytes(b"png")
                        (fake.output_dir / "lab" / "v_00001_.mp4").write_bytes(b"mp4")
                        outputs = {"9": {"images": [{"filename": "x_00001_.png", "subfolder": "lab", "type": "output"}]},
                                   "14": {"video": [{"filename": "v_00001_.mp4", "subfolder": "lab"}]},  # SaveVideo: no type
                                   "3": {"images": [{"filename": "preview.png", "subfolder": "", "type": "temp"}]}}
                        self.send(200, {prompt_id: {"status": {"status_str": "success", "completed": True}, "outputs": outputs}})
                else:
                    self.send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/prompt":
                    if fake.reject:
                        self.send(400, fake.reject)
                        return
                    fake.prompts.append(body)
                    self.send(200, {"prompt_id": "p1", "number": 1})
                elif self.path == "/interrupt":
                    fake.interrupted = True
                    self.send(200, {})
                else:
                    self.send(404, {})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class LaunchTests(unittest.TestCase):
    def test_launch_makes_the_folders_and_reports_an_exit(self):
        root, data = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()) / "comfy"
        (root / "main.py").write_text("import sys; sys.exit(3)\n")  # a ComfyUI that dies at once
        comfy = Comfy("http://127.0.0.1:9", data / "input", data / "output", listen_progress=False)
        exited = threading.Event()
        comfy.launch(root, data, on_exit=lambda code: exited.set() if code == 3 else None)
        self.assertTrue(exited.wait(10), "the exit was not reported")
        for name in ("input", "output", "temp", "user"):
            self.assertTrue((data / name).is_dir(), name)
        self.assertFalse(comfy.ready())


class ComfyTests(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.input_dir, self.output_dir = root / "input", root / "output"
        self.fake = FakeComfy(self.output_dir)
        self.addCleanup(self.fake.close)
        self.comfy = Comfy(self.fake.url, self.input_dir, self.output_dir, poll=0.01, listen_progress=False)
        self.job = labworker.Job(7, "qwen.t2i", {}, {}, root / "work" / "7" / "out")
        self.job.out_dir.mkdir(parents=True)

    def test_ready_and_object_info(self):
        self.assertTrue(self.comfy.ready())
        self.assertIn("KSampler", self.comfy.object_info())
        self.assertFalse(Comfy("http://127.0.0.1:9", self.input_dir, self.output_dir, listen_progress=False).ready())

    def test_run_returns_the_saved_outputs(self):
        names = self.comfy.run(self.job, {"9": {"class_type": "SaveImage"}}, lambda *a: None)
        self.assertEqual(["x_00001_.png", "v_00001_.mp4"], names, "previews (type temp) are skipped, untyped outputs kept")
        self.assertEqual(b"png", (self.job.out_dir / "x_00001_.png").read_bytes())
        self.assertFalse((self.output_dir / "lab" / "x_00001_.png").exists(), "outputs move out of ComfyUI")
        self.assertEqual({"9": {"class_type": "SaveImage"}}, self.fake.prompts[0]["prompt"])

    def test_rejected_and_failed_workflows_raise_job_errors(self):
        self.fake.reject = {"error": {"message": "Prompt outputs failed validation"},
                            "node_errors": {"4": {"errors": [{"message": "Value not in list", "details": "ckpt: x.safetensors"}]}}}
        with self.assertRaisesRegex(labworker.JobError, "Value not in list.*x.safetensors"):
            self.comfy.run(self.job, {}, lambda *a: None)
        self.fake.reject = None
        self.fake.result = "error"
        with self.assertRaisesRegex(labworker.JobError, "CUDA out of memory"):
            self.comfy.run(self.job, {}, lambda *a: None)

    def test_cancel_interrupts_comfy(self):
        self.fake.polls_until_done = 1000
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.comfy.run(self.job, {}, lambda *a: None)
        self.assertTrue(self.fake.interrupted)

    def test_stage_copies_an_input_for_load_image(self):
        source = self.job.out_dir.parent / "in.png"
        source.write_bytes(b"img")
        name = self.comfy.stage(self.job, source)
        self.assertEqual(b"img", (self.input_dir / name).read_bytes())
        self.assertTrue(name.startswith("lab/7/"))
        self.comfy.cleanup(self.job)
        self.assertFalse((self.input_dir / "lab" / "7").exists())


if __name__ == "__main__":
    unittest.main()
