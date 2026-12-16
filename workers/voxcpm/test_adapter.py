import unittest
from pathlib import Path
from unittest.mock import Mock

import adapter


class SpeechTest(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.tts_model.sample_rate = 48000
        self.params = dict(prompt="Hello!", format="wav", seed=7)
        self.clip = Path("voice.wav")

    def test_plain_speech(self):
        result = adapter.synthesize(self.model, self.params, None)
        self.assertEqual(result, (self.model.generate.return_value, 48000))
        self.model.generate.assert_called_once_with(text="Hello!")

    def test_style_with_voice(self):
        adapter.synthesize(self.model, dict(self.params, instruction=" calm "), self.clip)
        self.model.generate.assert_called_once_with(text="(calm)Hello!", reference_wav_path="voice.wav")

    def test_continuation(self):
        adapter.synthesize(self.model, dict(self.params, reference_text="Good morning."), self.clip)
        self.model.generate.assert_called_once_with(
            text="Hello!", reference_wav_path="voice.wav", prompt_wav_path="voice.wav", prompt_text="Good morning."
        )

    def test_transcript_requires_clip_and_no_style(self):
        params = dict(self.params, reference_text="Good morning.")
        with self.assertRaises(ValueError):
            adapter.synthesize(self.model, params, None)
        with self.assertRaises(ValueError):
            adapter.synthesize(self.model, dict(params, instruction="calm"), self.clip)

    def test_voice_design_without_clip(self):
        adapter.synthesize(self.model, dict(self.params, instruction="warm narrator"), None)
        self.model.generate.assert_called_once_with(text="(warm narrator)Hello!")

    def test_reference_only(self):
        adapter.synthesize(self.model, self.params, self.clip)
        self.model.generate.assert_called_once_with(text="Hello!", reference_wav_path="voice.wav")

    def test_continuation_only(self):
        params = dict(self.params, continuation_only=True, reference_text=" Good morning. ")
        adapter.synthesize(self.model, params, self.clip)
        self.model.generate.assert_called_once_with(
            text="Hello!", prompt_wav_path="voice.wav", prompt_text="Good morning."
        )

    def test_continuation_only_needs_transcript(self):
        with self.assertRaisesRegex(ValueError, "reference_text"):
            adapter.synthesize(self.model, dict(self.params, continuation_only=True), self.clip)
        self.model.generate.assert_not_called()

    def test_advanced_controls(self):
        controls = dict(cfg_value=1.5, inference_timesteps=16, min_len=0, max_len=256,
                        retry_badcase=False, retry_badcase_max_times=1, retry_badcase_ratio_threshold=4.5)
        adapter.synthesize(self.model, dict(self.params, **controls), None)
        self.model.generate.assert_called_once_with(text="Hello!", **controls)
        self.assertTrue(controls.keys() <= adapter.PROPERTIES.keys())

    def test_inverted_length_limits(self):
        with self.assertRaisesRegex(ValueError, "min_len"):
            adapter.synthesize(self.model, dict(self.params, min_len=20, max_len=10), None)
        self.model.generate.assert_not_called()

    def test_separate_continuation_and_voice(self):
        adapter.synthesize(self.model, dict(self.params, reference_text='Hi'), self.clip, continuation='prefix.wav')
        self.assertEqual(self.model.generate.call_args.kwargs['prompt_wav_path'], 'prefix.wav')
        self.assertEqual(self.model.generate.call_args.kwargs['reference_wav_path'], str(self.clip))
