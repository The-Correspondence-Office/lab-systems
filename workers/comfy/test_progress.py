import base64
import hashlib
import json
import socket
import struct
import threading
import time
import unittest
import unittest.mock

from labcomfy import progress as cp


def frame(payload, opcode=0x1):
    data = payload.encode() if isinstance(payload, str) else payload
    if len(data) < 126:
        header = struct.pack("!BB", 0x80 | opcode, len(data))
    else:
        header = struct.pack("!BBH", 0x80 | opcode, 126, len(data))
    return header + data


class FrameTests(unittest.TestCase):
    def test_accept_key_matches_rfc_6455_example(self):
        self.assertEqual("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", cp.ws_accept("dGhlIHNhbXBsZSBub25jZQ=="))

    def test_decodes_text_frames_and_keeps_partial_data(self):
        long_text = "x" * 300
        buffer = frame("one") + frame(long_text) + frame("three")[:3]
        frames, rest = cp.decode_frames(buffer)
        self.assertEqual([(0x1, b"one"), (0x1, long_text.encode())], frames)
        self.assertEqual(frame("three")[:3], rest)

    def test_binary_and_close_frames_are_reported_by_opcode(self):
        frames, rest = cp.decode_frames(frame(b"\x00\x01", 0x2) + frame(b"", 0x8))
        self.assertEqual([0x2, 0x8], [opcode for opcode, _ in frames])
        self.assertEqual(b"", rest)


class TrackerTests(unittest.TestCase):
    def test_tracks_steps_per_prompt_and_forgets_finished_prompts(self):
        tracker = cp.ProgressTracker(clock=lambda: 100.0)
        tracker.handle({"type": "progress", "data": {"prompt_id": "a", "value": 3, "max": 20, "node": "6"}})
        self.assertEqual({"value": 3, "max": 20}, tracker.get("a"))
        self.assertIsNone(tracker.get("b"))
        tracker.handle({"type": "executing", "data": {"prompt_id": "a", "node": None}})
        self.assertIsNone(tracker.get("a"))

    def test_only_the_first_progress_node_of_a_prompt_counts(self):
        tracker = cp.ProgressTracker()
        tracker.handle({"type": "progress", "data": {"prompt_id": "a", "value": 2, "max": 20, "node": "6"}})
        tracker.handle({"type": "progress", "data": {"prompt_id": "a", "value": 1, "max": 64, "node": "7"}})  # e.g. tiled VAE decode
        self.assertEqual({"value": 2, "max": 20}, tracker.get("a"))

    def test_stale_entries_are_pruned_without_being_asked_for(self):
        now = [0.0]
        tracker = cp.ProgressTracker(clock=lambda: now[0], max_age=60)
        tracker.handle({"type": "progress", "data": {"prompt_id": "old", "value": 1, "max": 2}})
        now[0] = 100
        tracker.handle({"type": "progress", "data": {"prompt_id": "new", "value": 1, "max": 2}})
        self.assertEqual(["new"], list(tracker._progress))

    def test_ignores_malformed_messages_and_prunes_stale_entries(self):
        now = [100.0]
        tracker = cp.ProgressTracker(clock=lambda: now[0], max_age=60)
        for message in ({}, {"type": "progress"}, {"type": "progress", "data": {"prompt_id": "a", "value": "x", "max": 2}}):
            tracker.handle(message)
        self.assertIsNone(tracker.get("a"))
        tracker.handle({"type": "progress", "data": {"prompt_id": "a", "value": 1, "max": 2}})
        now[0] += 61
        self.assertIsNone(tracker.get("a"))


class ListenerTests(unittest.TestCase):
    def test_listener_handshakes_and_feeds_the_tracker(self):
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        self.addCleanup(server.close)
        seen = {}

        def serve():
            conn, _ = server.accept()
            with conn:
                request = conn.recv(4096).decode()
                seen["path"] = request.split(" ")[1]
                key = next(line.split(": ", 1)[1] for line in request.split("\r\n") if line.lower().startswith("sec-websocket-key"))
                conn.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                              f"Sec-WebSocket-Accept: {cp.ws_accept(key)}\r\n\r\n").encode())
                message = {"type": "progress", "data": {"prompt_id": "p", "value": 2, "max": 6}}
                conn.sendall(frame(json.dumps(message)))
                time.sleep(0.5)

        threading.Thread(target=serve, daemon=True).start()
        tracker = cp.ProgressTracker()
        listener = cp.ProgressListener(f"http://127.0.0.1:{server.getsockname()[1]}", "h3-lab", tracker, retry=0.05)
        listener.start()
        self.addCleanup(listener.stop)
        deadline = time.monotonic() + 2
        while tracker.get("p") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual({"value": 2, "max": 6}, tracker.get("p"))
        self.assertEqual("/ws?clientId=h3-lab", seen["path"])


if __name__ == "__main__":
    unittest.main()
