import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

import adapter


class VoiceTest(unittest.TestCase):
    def test_reference_only_changes_one_request(self):
        processor = Mock(return_value={})
        engine = Mock(device='cpu')
        engine.generate.return_value.speech_outputs = [torch.tensor([[0.25, -0.5]])]
        model = processor, engine
        for reference in (Path('/tmp/speaker.wav'), None):
            audio, rate = adapter.synthesize(model, {'prompt': 'Hello,\nworld!'}, [reference] if reference else [])
            request = processor.call_args.kwargs
            self.assertEqual(request['text'], ['Speaker 0: Hello, world!'])
            self.assertEqual(request['voice_samples'], [[str(reference or adapter.DEFAULT_VOICE)]])
            self.assertEqual(rate, 24000)
            np.testing.assert_array_equal(audio, [0.25, -0.5])

    def test_dialogue_keeps_speaker_assignments(self):
        script, voices = adapter.dialogue({'prompt': 'Speaker 1: Hi.\nSpeaker 2: Hello!',
                                           'voice_2': 'Carter'}, [Path('guest.wav')])
        self.assertEqual(script, 'Speaker 0: Hi.\nSpeaker 1: Hello!')
        self.assertEqual(voices, ['guest.wav', '/worker/en-Carter_man.wav'])
        with self.assertRaises(ValueError):
            adapter.dialogue({'prompt': 'Speaker 1: Hi.\nSpeaker 3: Hello!'}, [])
