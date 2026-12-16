import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import labworker
from speech import Speech


class SpeechTest(unittest.TestCase):
    def test_missing_weights_and_blank_script(self):
        adapter = SimpleNamespace(NAME='demo', TITLE='Demo', FILES=['weights'], MAX_CHARS=200,
                                  PROPERTIES={}, REFERENCES=True, load=Mock())
        with tempfile.TemporaryDirectory() as root:
            worker = Speech(adapter, Path(root))
            self.assertIn('weights', worker.available()['demo.tts'])
            Path(root, 'weights').touch()
            with self.assertRaises(ValueError):
                worker.validate(labworker.Job(1, 'demo.tts', {'prompt':'  '}, {}, Path(root)))
            adapter.load.assert_not_called()
