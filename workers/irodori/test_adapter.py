import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import adapter


class IrodoriTest(unittest.TestCase):
    def setUp(self):
        module = SimpleNamespace(SamplingRequest=SimpleNamespace)
        modules = patch.dict(sys.modules, {"irodori_tts.inference_runtime": module})
        modules.start()
        self.addCleanup(modules.stop)
        self.runtime = Mock()

    def request(self, reference=None, **options):
        params = dict(prompt="こんにちは。", seed=1, **options)
        adapter.synthesize(self.runtime, params, reference)
        return self.runtime.synthesize.call_args.args[0]

    def test_clone(self):
        result = self.runtime.synthesize.return_value
        result.sample_rate = 48000
        result.audio.squeeze.return_value.float.return_value.cpu.return_value.numpy.return_value = [0.25]
        params = dict(prompt="[calm]こんにちは。", seed=0, instruction="ゆっくり")
        audio = adapter.synthesize(self.runtime, params, Path("voice.wav"))
        self.assertEqual(audio, ([0.25], 48000))
        req = self.runtime.synthesize.call_args.args[0]
        self.assertEqual(req.text, params["prompt"])
        self.assertEqual(req.seed, 0)
        self.assertEqual(req.style_caption, "ゆっくり")
        self.assertEqual(req.ref_wav, "voice.wav")
        self.assertIsNone(req.continuation_wav)

    def test_caption_with_continuation_not_clone(self):
        clip = Path("previous.wav")
        req = self.request(clip, reference_text="皆さん、", voice_caption=" 低い声 ")
        self.assertEqual(req.voice_caption, "低い声")
        self.assertEqual(req.continuation_wav, str(clip))
        self.assertEqual(req.original_text, "皆さん、")
        self.assertIsNone(req.ref_wav)
        with self.assertRaisesRegex(ValueError, "voice_caption"):
            self.request(clip, reference_text=" ", voice_caption="低い声")
        with self.assertRaisesRegex(ValueError, "reference_text"):
            self.request(reference_text="皆さん、")

    def test_single_output_settings(self):
        options = dict(seconds=4.5, num_steps=28, cfg_guidance_mode="alternating",
                       cfg_scale_tag=0, cfg_scale_style=6, t_schedule_mode="sway", trim_tail=False)
        req = self.request(**options, format="wav", lora_adapter="ignored")
        for key, value in options.items():
            self.assertIn(key, adapter.PROPERTIES)
            self.assertEqual(getattr(req, key), value)
        self.assertFalse(hasattr(req, "lora_adapter"))

    def test_predicted_length_and_reference(self):
        req = self.request(Path("speaker.wav"), duration_scale=1.1, ref_normalize_db=-20)
        self.assertIsNone(getattr(req, "seconds", None))
        self.assertEqual(req.duration_scale, 1.1)
        self.assertEqual(req.ref_normalize_db, -20)

    def test_separate_continuation_and_voice(self):
        adapter.synthesize(self.runtime, dict(prompt='こんにちは。', seed=1, reference_text='前の文。'),
                           [Path('a.wav'), Path('b.wav')], continuation=Path('prefix.wav'))
        req = self.runtime.synthesize.call_args.args[0]
        self.assertEqual(req.continuation_wav, 'prefix.wav')
        self.assertEqual(req.ref_wavs, ['a.wav', 'b.wav'])
