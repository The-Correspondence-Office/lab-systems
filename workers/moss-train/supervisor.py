"""Supervise a headless child with a private JSON event pipe and separate logs."""
from __future__ import annotations

import json
import os
import selectors
import signal
import subprocess
import time
from pathlib import Path

import labworker

OFFLINE_ENV = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
               'HF_HUB_DISABLE_TELEMETRY': '1', 'DISABLE_TELEMETRY': 'YES',
               'NO_ALBUMENTATIONS_UPDATE': '1', 'WANDB_MODE': 'disabled', 'PYTHONUNBUFFERED': '1'}


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def supervise(command: list[str], cwd: Path, job, on_event, log: Path, *, grace=25.0, poll=0.1) -> int:
    read_fd, write_fd = os.pipe()
    process = None
    selector = selectors.DefaultSelector()
    try:
        with log.open('ab', buffering=0) as output:
            process = subprocess.Popen(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                env={**os.environ, **OFFLINE_ENV, 'LAB_EVENT_FD': str(write_fd)},
                pass_fds=(write_fd,), start_new_session=True)
        os.close(write_fd)
        write_fd = None
        selector.register(read_fd, selectors.EVENT_READ)
        buffer, deadline = b'', None
        while True:
            if job.cancelled.is_set() and deadline is None:
                # Helper processes may not install our flag-only handler. Only the
                # trainer gets the graceful request; forced cleanup targets the group.
                try:
                    process.send_signal(signal.SIGUSR1)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + grace
            if deadline is not None and time.monotonic() >= deadline and process.poll() is None:
                signal_group(process, signal.SIGKILL)
            for key, _ in selector.select(poll):
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fd)
                buffer += chunk
                while b'\n' in buffer:
                    line, buffer = buffer.split(b'\n', 1)
                    if len(line) > 65536:
                        raise labworker.JobError('trainer event too large')
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict) or not isinstance(event.get('type'), str):
                            raise ValueError()
                    except (ValueError, UnicodeError):
                        raise labworker.JobError('invalid trainer event; see train.log') from None
                    on_event(event)
                if len(buffer) > 65536:
                    raise labworker.JobError('trainer event too large')
            code = process.poll()
            if code is not None:
                # Pipe writes precede exit. Drain buffered events on the next select before returning.
                if not selector.get_map() or not selector.select(0):
                    if buffer:
                        raise labworker.JobError('truncated trainer event')
                    return code
    finally:
        selector.close()
        os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)
        if process is not None:
            # Also terminate descendants that inherited the event pipe or outlived their parent.
            signal_group(process, signal.SIGKILL)
            process.wait()
