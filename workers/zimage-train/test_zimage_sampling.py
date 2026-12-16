"""Preview prompts are checked against the pipeline's chat template and 512-token cap."""
from types import SimpleNamespace
import unittest

from zimage_sampling import ZImageToolkitPreview


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking
        return '<|im_start|>user\n' + messages[0]['content'] + '<|im_end|>\n<|im_start|>assistant\n'

    def __call__(self, text, truncation):
        assert truncation is False
        return {'input_ids': list(text)}  # one token per character


class SamplingTests(unittest.TestCase):
    def test_token_cap_includes_chat_template(self):
        preview = ZImageToolkitPreview.__new__(ZImageToolkitPreview)
        sd = SimpleNamespace(tokenizer=[Tokenizer()])
        overhead = len(Tokenizer().apply_chat_template([{'content': ''}], False, True, True))
        preview.validate_prompt(sd, 'x' * (512 - overhead))
        with self.assertRaisesRegex(ValueError, 'token'):
            preview.validate_prompt(sd, 'x' * (513 - overhead))
