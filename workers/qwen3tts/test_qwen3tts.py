import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import labworker
import qwen3tts as q


class QwenTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.worker = q.Worker(self.root)
        self.model = Mock()
        self.params = dict(prompt='Hello', language='English', temperature=0.7)

    def test_only_clone_accepts_audio(self):
        kinds = {k['id']: k for k in labworker.manifest(self.worker)['kinds']}
        self.assertEqual(kinds['qwen3tts.custom']['inputs'], [])
        self.assertEqual(kinds['qwen3tts.design']['inputs'], [])
        self.assertEqual(kinds['qwen3tts.clone']['inputs'], [
            dict(field='reference', media=['audio'], min=1, max=1)])

    def test_partial_install_and_validation(self):
        for name in q.FILES:
            path = self.root / 'Base' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        status = self.worker.available()
        self.assertIsNone(status['qwen3tts.clone'])
        self.assertIn('CustomVoice', status['qwen3tts.custom'])
        job = labworker.Job(1, 'qwen3tts.clone', self.params, {}, self.root)
        with self.assertRaisesRegex(ValueError, 'reference'):
            self.worker.validate(job)
        job.inputs = {'reference': [{'path': self.root / 'a.wav'}]}
        self.worker.validate(job)

    def test_custom(self):
        self.model.generate_custom_voice.return_value = (['audio'], 24000)
        params = dict(self.params, speaker='Ryan', instruction='Softly')
        result = q.synthesize('CustomVoice', self.model, params, None)
        self.assertEqual(result, ('audio', 24000))
        self.model.generate_custom_voice.assert_called_once_with(
            text='Hello', speaker='Ryan', instruct='Softly', language='English', temperature=0.7)

    def test_design(self):
        self.model.generate_voice_design.return_value = (['audio'], 24000)
        q.synthesize('VoiceDesign', self.model, dict(self.params, instruction='Deep voice'), None)
        self.model.generate_voice_design.assert_called_once_with(
            text='Hello', instruct='Deep voice', language='English', temperature=0.7)

    def test_clone_with_and_without_transcript(self):
        self.model.generate_voice_clone.return_value = (['audio'], 24000)
        for transcript in ('Hi', ''):
            params = dict(self.params, reference_text=transcript)
            q.synthesize('Base', self.model, params, Path('clip.wav'))
            self.model.generate_voice_clone.assert_called_with(
                text='Hello', language='English', temperature=0.7, ref_audio='clip.wav',
                ref_text=transcript or None, x_vector_only_mode=not transcript)

    def test_design_needs_a_description(self):
        job = labworker.Job(1, 'qwen3tts.design', dict(self.params, instruction='  '), {}, self.root)
        for name in q.FILES:
            path = self.root / 'VoiceDesign' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with self.assertRaisesRegex(ValueError, 'description'):
            self.worker.validate(job)

    def test_switch_releases_the_previous_model(self):
        job = labworker.Job(1, 'qwen3tts.custom', self.params, {}, self.root)
        custom = self.worker.tasks[job.kind]
        custom.run = Mock()
        self.worker.run(job, Mock())
        custom.model = self.model
        self.worker.run(job, Mock())
        self.assertIs(custom.model, self.model)
        job.kind = 'qwen3tts.design'
        self.worker.tasks[job.kind].run = Mock()
        self.worker.run(job, Mock())
        self.assertIsNone(custom.model)
