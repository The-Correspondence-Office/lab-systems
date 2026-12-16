import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from labcomfy import managed


def write_lora(root: Path, base: str, trigger: str = "mytoken", lora_id: str = "a" * 32) -> str:
    """A published trained LoRA as the backend writes it; returns its ID. Worker tests use it too."""
    (root / f"{lora_id}.safetensors").write_bytes(b"lora")
    (root / f"{lora_id}.json").write_text(json.dumps({
        "id": lora_id, "job_id": 1, "name": "A run", "base": base, "trigger": trigger, "created": 1700000000000,
        "dataset": "d" * 32, "config": {"name": "A run", "base": base, "trigger": trigger}, "size": 4,
        "sha256": hashlib.sha256(b"lora").hexdigest()}))
    return lora_id


class ManagedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.id = write_lora(self.root, "flux3")

    def test_load_checks_base_and_checksum_and_chain_links_models(self):
        chosen = managed.selections({"trained_loras": [{"id": self.id, "strength": 0.7}]})
        loras = managed.load(chosen, self.root, "flux3")
        self.assertEqual([{"id": self.id, "strength": 0.7, "file": f"lab/{self.id}.safetensors", "trigger": "mytoken"}], loras)
        workflow = {}
        self.assertEqual(["20", 0], managed.chain(workflow, ["1", 0], loras, 20))
        self.assertEqual(["1", 0], workflow["20"]["inputs"]["model"])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            managed.load(chosen, self.root, "qwen2")
        (self.root / f"{self.id}.safetensors").write_bytes(b"evil")
        with self.assertRaisesRegex(ValueError, "checksum"):
            managed.load(chosen, self.root, "flux3")

    def test_selections_drop_zero_strength_and_reject_duplicates(self):
        self.assertEqual([], managed.selections({"trained_loras": [{"id": self.id, "strength": 0}]}))
        with self.assertRaises(ValueError):
            managed.selections({"trained_loras": [{"id": self.id, "strength": 1}] * 2})


if __name__ == "__main__":
    unittest.main()
