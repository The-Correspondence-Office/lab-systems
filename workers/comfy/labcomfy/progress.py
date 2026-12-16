"""Step progress from the ComfyUI websocket (receive-only, standard library).

ComfyUI sends progress only to the client_id that submitted a prompt, so one
listener runs per client_id. Progress is best effort: losing it never affects
generation or job reconciliation.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable
from typing import Any, Optional

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_FRAME = 16 * 1024 * 1024


def ws_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()


def decode_frames(buffer: bytes) -> tuple[list[tuple[int, bytes]], bytes]:
    """Split complete server frames (opcode, payload) off the buffer; return the rest."""
    frames = []
    while len(buffer) >= 2:
        opcode = buffer[0] & 0x0F
        masked, length = buffer[1] & 0x80, buffer[1] & 0x7F
        offset = 2
        if length == 126:
            if len(buffer) < 4:
                break
            length, offset = struct.unpack("!H", buffer[2:4])[0], 4
        elif length == 127:
            if len(buffer) < 10:
                break
            length, offset = struct.unpack("!Q", buffer[2:10])[0], 10
        if length > MAX_FRAME:
            raise ValueError("websocket frame too large")
        mask = b""
        if masked:
            mask, offset = buffer[offset:offset + 4], offset + 4
        if len(buffer) < offset + length:
            break
        payload = buffer[offset:offset + length]
        if mask:
            payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        frames.append((opcode, payload))
        buffer = buffer[offset + length:]
    return frames, buffer


class ProgressTracker:
    """Latest sampler step per prompt_id; entries expire after max_age seconds."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, max_age: float = 600.0):
        self.clock = clock
        self.max_age = max_age
        self._lock = threading.Lock()
        self._progress: dict[str, tuple[int, int, float, Any]] = {}  # prompt -> (value, max, at, node)

    def handle(self, message: Any) -> None:
        data = message.get("data") if isinstance(message, dict) else None
        if not isinstance(data, dict) or not isinstance(data.get("prompt_id"), str):
            return
        prompt_id = data["prompt_id"]
        with self._lock:
            now = self.clock()
            for stale in [key for key, entry in self._progress.items() if now - entry[2] > self.max_age]:
                del self._progress[stale]
            if message.get("type") == "progress":
                value, maximum = data.get("value"), data.get("max")
                known = self._progress.get(prompt_id)
                # The sampler reports first; later nodes (e.g. tiled VAE decode) must not replace its steps.
                if known is not None and known[3] != data.get("node"):
                    return
                if isinstance(value, int) and isinstance(maximum, int) and 0 <= value <= maximum and maximum > 0:
                    self._progress[prompt_id] = (value, maximum, now, data.get("node"))
            elif message.get("type") == "executing" and data.get("node") is None:
                self._progress.pop(prompt_id, None)  # the prompt finished

    def get(self, prompt_id: str) -> Optional[dict[str, int]]:
        with self._lock:
            entry = self._progress.get(prompt_id)
            if entry is None:
                return None
            if self.clock() - entry[2] > self.max_age:
                del self._progress[prompt_id]
                return None
            return {"value": entry[0], "max": entry[1]}


class ProgressListener:
    """Reconnecting websocket reader for one ComfyUI client_id."""

    def __init__(self, comfy_url: str, client_id: str, tracker: ProgressTracker, *, retry: float = 5.0):
        url = urllib.parse.urlsplit(comfy_url)
        self.host, self.port = url.hostname or "127.0.0.1", url.port or 80
        self.path = f"/ws?clientId={urllib.parse.quote(client_id)}"
        self.tracker = tracker
        self.retry = retry
        self._stop = threading.Event()
        self._failing = False

    def start(self) -> None:
        threading.Thread(target=self._run, name=f"comfy-progress{self.path}", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._listen()
            except (OSError, ValueError) as exc:
                # Log only the start of an outage (e.g. while ComfyUI boots), not every retry.
                if not self._failing and not self._stop.is_set():
                    sys.stderr.write(f"comfy progress {self.path}: unavailable ({exc}); retrying quietly\n")
                self._failing = True
            self._stop.wait(self.retry)

    def _listen(self) -> None:
        with socket.create_connection((self.host, self.port), timeout=10) as conn:
            key = base64.b64encode(os.urandom(16)).decode()
            conn.sendall((f"GET {self.path} HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            response = b""
            while b"\r\n\r\n" not in response:
                chunk = conn.recv(4096)
                if not chunk:
                    raise OSError("websocket handshake closed")
                response += chunk
            head, buffer = response.split(b"\r\n\r\n", 1)
            if b" 101 " not in head.split(b"\r\n", 1)[0] or ws_accept(key).encode() not in head:
                raise OSError("websocket handshake rejected")
            if self._failing:
                sys.stderr.write(f"comfy progress {self.path}: connected\n")
                self._failing = False
            conn.settimeout(1.0)
            while not self._stop.is_set():
                frames, buffer = decode_frames(buffer)
                for opcode, payload in frames:
                    if opcode == 0x8:
                        return
                    # aiohttp sends whole text messages; continuation frames (0x0) are not expected.
                    if opcode == 0x1:
                        try:
                            self.tracker.handle(json.loads(payload))
                        except ValueError:
                            pass
                try:
                    chunk = conn.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    return
                buffer += chunk
