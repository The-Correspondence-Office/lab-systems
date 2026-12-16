"""FLUX.3 previews use MOSS's atomic sampler; only prompt checks and pad windows differ."""
import unittest

import test_sampling as moss_tests
from flux3_sampling import Flux3ToolkitPreview


class Embeds:
    def __init__(self, length):
        self.length = length
        self.text_embeds = [moss_tests.torch.zeros(length, 2)] if moss_tests.HAS_TORCH else []

    def detach(self):
        return self

    def to(self, device):
        return self


@unittest.skipUnless(moss_tests.HAS_TORCH, 'optional CPU torch sampler tests')
class Flux3SamplingTests(unittest.TestCase):
    # Reuse the MOSS fixtures without inheriting MOSS's prompt-format tests.
    fake_sd = moss_tests.SamplingTests.fake_sd
    ensure_grad = moss_tests.SamplingTests.ensure_grad
    rng_state = moss_tests.SamplingTests.rng_state
    assert_rng_equal = moss_tests.SamplingTests.assert_rng_equal

    def setUp(self):
        moss_tests.SamplingTests.setUp(self)
        self.config['base'] = 'flux3'
        self.sd.max_text_length = 8192
        self.sd.processor = type('Processor', (), {'apply_chat_template': staticmethod(
            lambda messages, tokenize, add_generation_prompt: '<chat>' + messages[0]['content'])})
        # Prompts pad to 80-token windows: '' -> 80, the long prompt -> 160.
        self.sd.encode_prompt = lambda prompt: (self.sd.encoded.append(prompt), Embeds(160 if len(prompt) > 20 else 80))[1]
        self.sd._encode_at_length = lambda prompt, length: (self.sd.encoded.append((prompt, length)), Embeds(length))[1]
        self.preview = Flux3ToolkitPreview(self.run, 'f' * 64, self.config, runtime=self.preview.rt)

    def test_negative_is_reencoded_at_the_prompt_window_while_the_encoder_is_loaded(self):
        rng = self.rng_state()
        self.preview.cache(self.trainer)
        self.assert_rng_equal(rng)
        self.assertEqual([160, 80], [pair['unconditional'].length for pair in self.sd.sample_prompts_cache])
        self.assertIn(('', 160), self.sd.encoded)
        self.assertEqual(5, len(self.sd.encoded))

    def test_token_cap_counts_the_chat_template_without_truncation(self):
        self.preview.validate_prompt(self.sd, 'x' * (8192 - 6))
        with self.assertRaisesRegex(ValueError, 'token'):
            self.preview.validate_prompt(self.sd, 'x' * (8192 - 5))
