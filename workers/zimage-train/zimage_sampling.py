"""Native Z-Image prompt validation; the shared sampler keeps optimizer/RNG/atomicity."""
from sampling import ToolkitPreview

MAX_TOKENS = 512  # ZImagePipeline max_sequence_length; it truncates silently beyond this


class ZImageToolkitPreview(ToolkitPreview):
    def validate_prompt(self, sd, prompt):
        tokenizer = sd.tokenizer[0]
        # The same chat template the pipeline applies, tokenized without truncation.
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
        if len(tokenizer(text, truncation=False)['input_ids']) > MAX_TOKENS:
            raise ValueError('preview prompt exceeds Z-Image text token limit')
