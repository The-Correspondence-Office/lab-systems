"""Static container gates only: never build or resolve dependencies on the host."""
from pathlib import Path
import unittest


class ContainerTests(unittest.TestCase):
    def test_frozen_runtime_digest_and_lock_are_checked_without_installs(self):
        source = Path(__file__).with_name('Containerfile').read_text()
        self.assertIn('ARG TRAIN_RUNTIME=localhost/lab-training-runtime@sha256:45109e191df4bedce943e6be325fa90e520a87343366fa28fa08d377e96cf798', source)
        self.assertIn('FROM ${TRAIN_RUNTIME}', source)
        self.assertIn('sha256:[0-9a-f]{64}', source)
        self.assertIn('7d0de2d3abe61a85f0349e4e6974b326997d535151979d7e5d087892f49ef911', source)
        self.assertIn('14f8f95090689b585093e5aaf48bc1e2e0a67ea4', source)
        for forbidden in ('pip install', 'apt-get', 'git clone', ':latest', 'requirements.txt'):
            self.assertNotIn(forbidden, source)
        self.assertIn('ENTRYPOINT ["python", "/worker/qwen-train/qwen_train_worker.py"]', source)
        self.assertIn('COPY moss-train/', source)
        self.assertIn('qwen_train_worker.py manifest', source)
        self.assertIn('HF_HUB_OFFLINE=1', source)
