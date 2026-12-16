"""The lab worker contract, implemented once for every worker (standard library only).

A worker object has:
  name       worker name, as in deploy/workers.toml
  kinds      list of job kind dicts (see docs/v2-design.md)
  available()             -> {kind id: None if it can run, else a reason}
  validate(job)           raise ValueError for bad params or inputs (optional)
  ready()                 False while the worker still starts, for example ComfyUI (optional)
  run(job, progress)      -> (output file names in job.out_dir, meta dict)

run() reports progress with progress(step, total, stage), checks job.cancelled,
raises JobError for a failure the user should see, and Cancelled when it stops early.
"""
from __future__ import annotations

import json
import sys
import threading
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_BODY = 1 << 20
KEEP_FINISHED = 50


class JobError(Exception):
    """A failure with a message for the user."""


class Cancelled(Exception):
    """The job stopped because it was cancelled."""


@dataclass
class Job:
    id: int
    kind: str
    params: dict
    inputs: dict  # field -> list of entries; each entry has "path" (Path) plus its per-input data
    out_dir: Path
    cancelled: threading.Event = field(default_factory=threading.Event)


def choice(options: dict, default, description: str | None = None) -> dict:
    """A string param with readable titles: the form shows the titles, labd checks the values."""
    out = {"type": "string", "default": default, "oneOf": [{"const": v, "title": t} for v, t in options.items()]}
    if description:
        out["description"] = description
    return out


def manifest(worker) -> dict:
    return {"worker": worker.name, "kinds": worker.kinds}


def resolve_inputs(job_dir: Path, inputs: Any) -> dict:
    """Turn {"field": [{"file": "in/x.png", ...}]} into entries with checked absolute paths."""
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be an object")
    root = job_dir.resolve()
    resolved = {}
    for name, entries in inputs.items():
        if not isinstance(entries, list):
            raise ValueError(f"input {name} must be a list")
        resolved[name] = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                raise ValueError(f"input {name} entries need a file")
            path = (root / entry["file"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"input file {entry['file']} is missing or outside the job folder")
            resolved[name].append({**entry, "path": path})
    return resolved


class _State:
    def __init__(self, worker, work_root: Path):
        self.worker = worker
        self.work_root = work_root
        self.kind_ids = {kind["id"] for kind in worker.kinds}
        self.lock = threading.Lock()
        self.jobs: dict[int, dict] = {}
        self.handles: dict[int, Job] = {}
        self.busy = False

    def submit(self, body: Any) -> tuple[int, dict]:
        job_id = body.get("id") if isinstance(body, dict) else None
        if type(job_id) is not int or job_id <= 0:  # bool is an int subclass: reject it
            return 400, {"error": "id must be a positive integer"}
        if body.get("kind") not in self.kind_ids:
            return 400, {"error": f"unknown kind {body.get('kind')!r}"}
        if not isinstance(body.get("params"), dict):
            return 400, {"error": "params must be an object"}
        job_dir = self.work_root / str(body["id"])
        try:
            inputs = resolve_inputs(job_dir, body.get("inputs", {}))
            job = Job(body["id"], body["kind"], body["params"], inputs, job_dir / "out")
            getattr(self.worker, "validate", lambda job: None)(job)
        except ValueError as exc:
            return 400, {"error": str(exc)}
        with self.lock:
            if self.busy:
                return 409, {"error": "the worker is busy"}
            self.busy = True
            self.jobs[job.id] = {"state": "running", "progress": None, "outputs": [], "meta": {}, "error": None}
            self.handles[job.id] = job
            self._forget_old()
        threading.Thread(target=self._run, args=(job,), name=f"job-{job.id}", daemon=True).start()
        return 202, {"id": job.id}

    def _forget_old(self):
        finished = [job_id for job_id, status in self.jobs.items() if status["state"] != "running"]
        for job_id in finished[:-KEEP_FINISHED]:
            self.jobs.pop(job_id)
            self.handles.pop(job_id, None)

    def _run(self, job: Job):
        def progress(step: int, total: int, stage: str | None = None):
            with self.lock:
                self.jobs[job.id]["progress"] = {"step": step, "total": total, "stage": stage}

        update: dict = {}
        try:
            job.out_dir.mkdir(parents=True, exist_ok=True)
            names, meta = self.worker.run(job, progress)
            update = {"state": "done", "outputs": [{"file": f"out/{name}"} for name in names], "meta": meta or {}}
        except Cancelled:
            update = {"state": "cancelled"}
        except JobError as exc:
            update = {"state": "failed", "error": str(exc)}
        except Exception as exc:  # a bug in the worker: report it, keep serving
            traceback.print_exc()
            update = {"state": "failed", "error": f"worker error: {type(exc).__name__}: {exc}"}
        with self.lock:
            self.jobs[job.id].update(update)
            self.handles.pop(job.id, None)
            self.busy = False

    def status(self, job_id: int):
        with self.lock:
            status = self.jobs.get(job_id)
            return (200, dict(status)) if status else (404, {"error": "unknown job"})

    def cancel(self, job_id: int):
        with self.lock:
            if job_id not in self.jobs:
                return 404, {"error": "unknown job"}
            handle = self.handles.get(job_id)
        if handle:
            handle.cancelled.set()
        return 200, {"cancelling": handle is not None}


def make_server(worker, host: str, port: int, work_root: Path) -> ThreadingHTTPServer:
    state = _State(worker, Path(work_root))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, code: int, payload: Any):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def job_id(self, prefix: str, suffix: str = "") -> int | None:
            middle = self.path[len(prefix):len(self.path) - len(suffix)]
            if self.path.startswith(prefix) and self.path.endswith(suffix) and middle.isdecimal():
                return int(middle)
            return None

        def do_GET(self):
            if self.path == "/health":
                self.send(200, {"ready": bool(getattr(worker, "ready", lambda: True)()), "busy": state.busy})
            elif self.path == "/availability":
                self.send(200, worker.available())
            elif (job_id := self.job_id("/jobs/")) is not None:
                self.send(*state.status(job_id))
            else:
                self.send(404, {"error": "not found"})

        def do_POST(self):
            raw_length = self.headers.get("Content-Length") or "0"
            if not raw_length.isdecimal():
                self.send(400, {"error": "Content-Length must be a number"})
                return
            length = int(raw_length)
            if length > MAX_BODY:
                self.send(413, {"error": "body too large"})
                return
            raw = self.rfile.read(length)
            if self.path == "/jobs":
                try:
                    body = json.loads(raw)
                except ValueError:
                    self.send(400, {"error": "invalid JSON"})
                    return
                self.send(*state.submit(body))
            elif (job_id := self.job_id("/jobs/", "/cancel")) is not None:
                self.send(*state.cancel(job_id))
            else:
                self.send(404, {"error": "not found"})

    return ThreadingHTTPServer((host, port), Handler)


def main(worker, argv: list[str] | None = None):
    """Command line: `manifest` prints the manifest; `serve [port] [work_root]` runs the worker."""
    import os

    args = sys.argv[1:] if argv is None else argv
    command = args[0] if args else "serve"
    if command == "manifest":
        print(json.dumps(manifest(worker)))
        return
    if command != "serve":
        sys.exit(f"usage: {sys.argv[0]} manifest | serve [port] [work_root]")
    port = int(args[1]) if len(args) > 1 else int(os.environ.get("LAB_PORT", "8000"))
    work_root = Path(args[2] if len(args) > 2 else os.environ.get("LAB_WORK", "/lab/work"))
    host = os.environ.get("LAB_HOST", "127.0.0.1")
    server = make_server(worker, host, port, work_root)
    print(f"{worker.name} worker listening on {host}:{port}, work in {work_root}", flush=True)
    server.serve_forever()
