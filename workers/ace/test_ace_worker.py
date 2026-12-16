import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
from ace_worker import AceWorker


class AceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.worker = AceWorker(self.root)
        params = dict(format='wav', prompt='--jazz', lyrics='[Verse]\nHello', duration=30, seed=42)
        self.job = labworker.Job(1, 'ace.t2m', params, {}, self.root)

    def test_missing_weights(self):
        self.assertIn('lm-int4/', self.worker.available()['ace.t2m'])

    def test_two_songs_share_models_but_not_session_data(self):
        with patch('ace_worker.load_pipeline') as load, patch('ace_worker.render') as render:
            for fmt in ['mp3', 'wav']:
                self.job.params['format'] = fmt
                outputs, meta = self.worker.run(self.job, lambda *_: None)
                self.assertEqual(outputs, ['music.' + fmt])
                self.assertEqual(meta['seed'], 42)
            load.assert_called_once()
            self.assertEqual(render.call_count, 2)
            self.assertNotEqual(render.call_args_list[0].args[1], render.call_args_list[1].args[1])
        self.worker.close()
        load.return_value.close.assert_called_once()

    def test_score_returned_for_editing(self):
        score = 'K:C\nCDEF|'
        self.job.params['abc'] = True
        with patch('ace_worker.load_pipeline'), patch('ace_worker.render', return_value=score):
            _, meta = self.worker.run(self.job, lambda *_: None)
        self.worker.close()
        self.assertEqual(meta['score'], score)

    def test_transcription_without_generator(self):
        self.job.kind = 'ace.transcribe'
        self.job.params = {'melody_only': True}
        self.job.inputs = {'reference': [{'path': self.root / 'ref.mp3'}]}
        with patch('ace_worker.transcribe', return_value='K:C\nCDEF|'):
            files, meta = self.worker.run(self.job, lambda *_: None)
        self.assertEqual(files, [])
        self.assertEqual(meta['score'], 'K:C\nCDEF|')

    def test_reference_drives_cover(self):
        self.job.inputs = {'reference': [{'path': self.root / 'ref.mp3'}]}
        with patch('ace_worker.transcribe', return_value='K:C\nCDEF|'), \
                patch('ace_worker.load_pipeline'), patch('ace_worker.render') as render:
            self.worker.run(self.job, lambda *_: None)
            self.assertEqual(render.call_args.args[2].params['score'], 'K:C\nCDEF|')
        self.worker.close()
