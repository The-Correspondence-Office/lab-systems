"""Shared helper for ComfyUI workers: run ComfyUI, submit workflows, report progress, collect outputs.

A worker builds a workflow (the API format: {node_id: {"class_type": ..., "inputs": ...}})
and calls Comfy.run(job, workflow, progress). Inputs go in with Comfy.stage(job, path),
which returns the name a LoadImage node expects.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import labworker

from .progress import ProgressListener, ProgressTracker


class Comfy:
    def __init__(self, url: str, input_dir: Path, output_dir: Path, *, poll: float = 0.5, listen_progress: bool = True):
        self.url = url.rstrip("/")
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.poll = poll
        self.client_id = f"lab-{uuid.uuid4().hex[:8]}"
        self.tracker = ProgressTracker()
        self._object_info: dict | None = None
        self._process: subprocess.Popen | None = None
        if listen_progress:
            ProgressListener(self.url, self.client_id, self.tracker).start()

    def launch(self, root: Path, data: Path, on_exit=None) -> None:
        """Starts ComfyUI (root/main.py) as a child process with its folders under data.

        If ComfyUI exits, on_exit(code) runs; by default the worker exits too, so its container
        stops and labd fails the job at once instead of waiting for a worker that never gets ready.
        """
        for name in ("input", "output", "temp", "user"):
            (data / name).mkdir(parents=True, exist_ok=True)
        self._process = subprocess.Popen([
            sys.executable, str(root / "main.py"), "--listen", "127.0.0.1", "--port", str(urllib.parse.urlsplit(self.url).port),
            "--input-directory", str(data / "input"), "--output-directory", str(data / "output"),
            "--temp-directory", str(data / "temp"), "--user-directory", str(data / "user")], cwd=root)

        def watch(process=self._process):
            code = process.wait()
            print(f"ComfyUI exited with code {code}", file=sys.stderr, flush=True)
            (on_exit or (lambda c: os._exit(1)))(code)

        threading.Thread(target=watch, name="comfyui-watch", daemon=True).start()

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 30):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
        return json.loads(raw) if raw else {}

    def ready(self) -> bool:
        if self._process is not None and self._process.poll() is not None:
            return False  # ComfyUI exited; the worker's health makes labd restart the container
        try:
            self._call("GET", "/system_stats", timeout=2)
            return True
        except (OSError, ValueError):
            return False

    def object_info(self) -> dict:
        """Node classes and their options (cached: it only changes with a restart)."""
        if self._object_info is None:
            self._object_info = self._call("GET", "/object_info", timeout=60)
        return self._object_info

    def input_name(self, job: labworker.Job, path: Path) -> str:
        """The name a LoadImage node uses for a staged input."""
        return f"lab/{job.id}/{path.name}"

    def stage(self, job: labworker.Job, path: Path) -> str:
        """Copies an input file into ComfyUI's input folder; returns the name for LoadImage."""
        name = self.input_name(job, path)
        (self.input_dir / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, self.input_dir / name)
        return name

    def cleanup(self, job: labworker.Job) -> None:
        shutil.rmtree(self.input_dir / "lab" / str(job.id), ignore_errors=True)

    def run(self, job: labworker.Job, workflow: dict, progress) -> list[str]:
        """Runs a workflow and moves its saved outputs (type "output") into job.out_dir, in node order."""
        try:
            answer = self._call("POST", "/prompt", {"prompt": workflow, "client_id": self.client_id})
        except urllib.error.HTTPError as error:
            raise labworker.JobError(_rejection(error)) from None
        prompt_id = answer["prompt_id"]
        try:
            entry = self._wait(job, prompt_id, progress)
        finally:
            self.cleanup(job)
        status = entry.get("status", {})
        if status.get("status_str") != "success":
            raise labworker.JobError(_failure(status))
        names = []
        for node_id in sorted(entry.get("outputs", {}), key=_node_order):
            for kind in ("images", "gifs", "videos", "video", "audio"):
                for out in entry["outputs"][node_id].get(kind, []):
                    if out.get("type", "output") != "output":
                        continue  # previews
                    source = self.output_dir / out.get("subfolder", "") / out["filename"]
                    shutil.move(source, job.out_dir / out["filename"])
                    names.append(out["filename"])
        if not names:
            raise labworker.JobError("the workflow saved no output")
        return names

    def _wait(self, job: labworker.Job, prompt_id: str, progress) -> dict:
        reported = None
        while True:
            if job.cancelled.is_set():
                self._call("POST", "/interrupt", {})
                raise labworker.Cancelled()
            history = self._call("GET", f"/history/{prompt_id}")
            if prompt_id in history and history[prompt_id].get("status", {}).get("status_str") in ("success", "error"):
                return history[prompt_id]
            step = self.tracker.get(prompt_id)
            if step and step != reported:
                progress(step["value"], step["max"], "sampling")
                reported = step
            time.sleep(self.poll)


def missing(models: Path, names, folder_of, sizes: dict) -> list[str]:
    """Model files that are absent or not exactly their expected size (a partial download is not a model).
    folder_of(name) gives the models subfolder; names may contain a subfolder, for example "krea2/x.safetensors"."""
    out = []
    for name in names:
        path = Path(models) / folder_of(name) / name
        if not path.is_file() or path.stat().st_size != sizes[name]:
            out.append(name)
    return out


def missing_text(names: list[str]) -> str:
    return f"missing or incomplete model files: {', '.join(names)}"


def serve(make_worker) -> None:
    """The main function of a ComfyUI worker: make_worker(comfy, models_dir) builds the worker.
    The manifest command starts nothing; serve starts ComfyUI and the worker's HTTP API."""
    serving = sys.argv[1:2] != ["manifest"]
    root = Path(os.environ.get("COMFY_ROOT", "/opt/ComfyUI"))
    data = Path(os.environ.get("COMFY_DATA", "/tmp/comfy"))
    comfy = Comfy("http://127.0.0.1:8188", data / "input", data / "output", listen_progress=serving)
    if serving:
        comfy.launch(root, data)
    labworker.main(make_worker(comfy, Path(os.environ.get("MODELS_DIR", root / "models"))))


def _node_order(node_id: str):
    return (0, int(node_id)) if node_id.isdecimal() else (1, node_id)


def _rejection(error: urllib.error.HTTPError) -> str:
    """The node errors of a rejected workflow, as one line."""
    try:
        body = json.loads(error.read())
    except ValueError:
        return f"ComfyUI rejected the workflow (HTTP {error.code})"
    parts = [f"{e.get('message', '')}: {e.get('details', '')}".strip(": ")
             for node in body.get("node_errors", {}).values() for e in node.get("errors", [])]
    return "ComfyUI rejected the workflow: " + ("; ".join(parts) or body.get("error", {}).get("message", "unknown error"))


def _failure(status: dict) -> str:
    for name, data in status.get("messages", []):
        if name == "execution_error":
            return f"{data.get('node_type', 'a node')} failed: {data.get('exception_message', 'unknown error')}".strip()
        if name == "execution_interrupted":
            return "the workflow was interrupted"
    return "the workflow failed"
