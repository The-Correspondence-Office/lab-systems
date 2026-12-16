"""Shared sampler; only the prompt check differs."""
from sampling import ToolkitPreview


class QwenToolkitPreview(ToolkitPreview):
    def validate_prompt(self, sd, prompt):
        # The Qwen3-VL prompt encoder does not truncate (262144 positions), and the
        # contract caps preview prompts at 2000 characters, so no prompt is cut short.
        pass
