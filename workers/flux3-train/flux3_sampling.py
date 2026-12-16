"""FLUX.3 prompt checks and pad windows; the shared sampler keeps optimizer/RNG/atomicity behavior."""
from sampling import ToolkitPreview


class Flux3ToolkitPreview(ToolkitPreview):
    def validate_prompt(self, sd, prompt):
        # The real chat-templated input, before Toolkit's truncating tokenizer.
        text = sd.processor.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                tokenize=False, add_generation_prompt=True)
        if len(sd.tokenizer(text, truncation=False)['input_ids']) > sd.max_text_length:
            raise ValueError('preview prompt exceeds FLUX.3 text token limit')

    def cache(self, trainer):
        super().cache(trainer)
        # Prompts pad to 80-token windows and the DiT attends to the pad states.
        # Upstream re-encodes the shorter negative at the prompt's window while the
        # encoder is loaded; with cached embeddings it would zero-pad instead.
        sd = trainer.sd
        with self.preserve_rng(), self.rt.torch.no_grad():
            for pair in sd.sample_prompts_cache:
                length = pair['conditional'].text_embeds[0].shape[0]
                if pair['unconditional'].text_embeds[0].shape[0] < length:
                    trainer.check_stop()
                    pair['unconditional'] = sd._encode_at_length('', length).detach().to('cpu')
