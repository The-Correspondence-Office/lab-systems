"""Small local-only overrides of the pinned native Krea2 model."""
from pathlib import Path

from krea_contract import LOADER_IDENTITY


def make_model_class(krea, bundle: Path, convert_vae):
    class OfflineKrea2Model(krea.Krea2Model):
        def _load_text_encoder(self):
            local = str(bundle / 'qwen3vl')
            tokenizer = krea.AutoTokenizer.from_pretrained(
                local, max_length=self.max_text_length, local_files_only=True)
            processor = krea.Qwen2TokenizerFast.from_pretrained(
                local, max_length=self.max_text_length, local_files_only=True)
            # Keep upstream Comfy key conversion, tied lm_head and quant import intact.
            encoder = krea.Qwen3VLTextEncoder.load_model(
                self.model_config.model_kwargs['text_encoder_path'], dtype=self.torch_dtype,
                config_path=local, subfolder='', use_comfy_weights=False, local_files_only=True)
            encoder.drop_vision_tower()
            encoder.eval()
            encoder.requires_grad_(False)
            krea.flush()
            return tokenizer, processor, None, encoder

        def _load_vae(self):
            # Comfy's original Wan keys are NOT diffusers keys. Convert once, then
            # strict-assign into a config-built QwenImageVAE (no hub/config fallback).
            config = krea.QwenImageVAE.load_config(
                str(bundle / 'qwen-image/vae'), local_files_only=True)
            vae = krea.QwenImageVAE.aitk_from_config(config)
            state = convert_vae(krea.load_file(self.model_config.model_kwargs['vae_path']))
            vae.load_state_dict(state, strict=True, assign=True)
            vae.to(dtype=self.vae_torch_dtype)
            vae.eval()
            vae.requires_grad_(False)
            return vae

    return OfflineKrea2Model


def setup_model(state):
    # Called only by the child AFTER enforcing offline flags, before discovery.
    import importlib
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    if state['assets']['loader'] != LOADER_IDENTITY:
        raise ValueError('Krea2 loader identity mismatch')
    krea = importlib.import_module('extensions_built_in.diffusion_models.krea2.krea2')
    cls = make_model_class(krea, Path(state['assets']['bundle']), convert_wan_vae_to_diffusers)
    resolver = importlib.import_module('toolkit.util.get_model')
    resolver.get_all_models = lambda: [cls]
