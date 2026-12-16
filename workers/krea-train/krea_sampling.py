"""Native prompt validation; shared sampler retains optimizer/RNG/atomicity behavior."""
from sampling import ToolkitPreview


class KreaToolkitPreview(ToolkitPreview):
    def __init__(self, *args, template=None, **kwargs):
        super().__init__(*args, **kwargs)
        if template is None:
            from extensions_built_in.diffusion_models.krea2.src import text_encoder
            template = text_encoder
        self.template = template

    def validate_prompt(self, sd, prompt):
        t = self.template
        # Exactly the two native tokenizer passes, but BEFORE the first can truncate.
        main = sd.tokenizer([t.PROMPT_TEMPLATE_ENCODE_PREFIX + prompt], truncation=False,
                            return_length=False, return_overflowing_tokens=False)['input_ids'][0]
        suffix = sd.processor(text=[t.PROMPT_TEMPLATE_ENCODE_SUFFIX], truncation=False)['input_ids'][0]
        # Budget the actual returned conditioning, including the separately appended
        # suffix and excluding only the 34 removed prefix tokens.
        if len(main) + len(suffix) - t.PROMPT_TEMPLATE_ENCODE_START_IDX > sd.max_text_length:
            raise ValueError('preview prompt exceeds Krea2 conditioning token limit')
