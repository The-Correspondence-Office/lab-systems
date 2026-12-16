import unittest
from pathlib import Path
from unittest.mock import Mock

import adapter


class OmniVoiceTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(sampling_rate=24000)
        self.model.generate.return_value = [object()]

    def test_voice_design(self):
        params = {'prompt': 'Hello.', 'instruction': 'male, British accent', 'seed': 42}
        audio, rate = adapter.synthesize(self.model, params, None)
        self.assertIs(audio, self.model.generate.return_value[0])
        self.assertEqual(rate, 24000)
        self.model.generate.assert_called_once_with(text='Hello.', instruct='male, British accent')

    def test_reference(self):
        params = {'prompt': 'Hello.', 'reference_text': 'Good morning.'}
        adapter.synthesize(self.model, params, Path('voice.wav'))
        self.model.generate.assert_called_once_with(
            text='Hello.', ref_audio='voice.wav', ref_text='Good morning.')

    def test_no_automatic_asr(self):
        with self.assertRaisesRegex(ValueError, 'reference_text'):
            adapter.synthesize(self.model, {'prompt': 'Hello.'}, Path('voice.wav'))
        self.model.generate.assert_not_called()

    def test_auto_voice_preserves_inline_tags_and_filters_job_fields(self):
        text = '[sigh] Take the [B EY1 S].'
        params = {'prompt': text, 'language': ' en ', 'speed': 1.2, 'seed': 7, 'format': 'wav'}
        adapter.synthesize(self.model, params, None)
        self.model.generate.assert_called_once_with(text=text, language='en', speed=1.2)

    def test_form_controls_reach_generate_including_zero_and_false(self):
        controls = dict(duration=3.5, num_step=16, guidance_scale=0, t_shift=0.2,
                        layer_penalty_factor=3, position_temperature=2, class_temperature=0.1,
                        denoise=False, preprocess_prompt=False, postprocess_output=False,
                        audio_chunk_duration=10, audio_chunk_threshold=20, pad_duration=0, fade_duration=0)
        self.assertLessEqual(controls.keys(), adapter.PROPERTIES.keys())
        params = dict(controls, prompt='Hi.', language=' ', reference_text=' Hello. ')
        adapter.synthesize(self.model, params, Path('voice.wav'))
        self.model.generate.assert_called_once_with(
            text='Hi.', ref_audio='voice.wav', ref_text='Hello.', **controls)
