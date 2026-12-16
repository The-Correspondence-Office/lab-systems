"""Local-only text encoder and VAE loaders for the pinned Toolkit Z-Image model."""
from pathlib import Path

from zimage_contract import LOADER_IDENTITY


def make_loaders(zimage, bundle: Path, text_encoder: str, vae: str, load_file, convert_vae):
    """Upstream loads TE and VAE as diffusers folders from extras_name_or_path (the
    bundle). We only have Comfy single files, so these keep the call sites and swap
    the source; the bundle supplies configs and the tokenizer."""
    def expect_bundle(path):
        if str(path) != str(bundle):
            raise ValueError(f'unexpected Z-Image component source: {path}')

    class OfflineQwen3(zimage.Qwen3TextEncoder):
        @classmethod
        def convert_state_dict_on_load(cls, state_dict):
            # Comfy's file omits the tied lm_head (tie_word_embeddings); strict load needs it.
            state_dict = dict(state_dict)
            state_dict.setdefault('lm_head.weight', state_dict['model.embed_tokens.weight'])
            return state_dict

        @classmethod
        def load(cls, name_or_path, **kwargs):
            expect_bundle(name_or_path)
            return super().load(text_encoder, config_path=str(bundle), subfolder='text_encoder', **kwargs)

    class OfflineVAE(zimage.KLVAE):
        @classmethod
        def load_model(cls, name_or_path, dtype=None, **kwargs):
            # ae.safetensors has the original Flux (LDM) keys: convert, then strict-assign
            # into a config-built AutoencoderKL. No hub or diffusers-folder fallback.
            expect_bundle(name_or_path)
            config = cls.load_config(str(bundle / 'vae'), local_files_only=True)
            model = cls.aitk_from_config(config)
            model.load_state_dict(convert_vae(load_file(vae), config), strict=True, assign=True)
            model.to(dtype=dtype)
            model.eval()
            model.requires_grad_(False)
            return model

    return OfflineQwen3, OfflineVAE


def rebind_quantized(network):
    """Upstream applies the assistant adapter before int8 conversion, so each layer keeps the
    nn.Linear.forward it captured then: a full dequantize per call instead of the convrot8
    W8A8 path. Point it at the forward of the class the layer has now."""
    for lora in network.unet_loras:
        layer = lora.org_module[0]
        lora.org_forward = type(layer).forward.__get__(layer)


def setup_model(state):
    # Called only by the child AFTER enforcing offline flags, before discovery.
    assets = state['assets']
    if assets['loader'] != LOADER_IDENTITY:
        raise ValueError('Z-Image loader identity mismatch')
    import importlib
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
    from safetensors.torch import load_file
    zimage = importlib.import_module('extensions_built_in.diffusion_models.z_image.z_image')
    zimage.Qwen3TextEncoder, zimage.KLVAE = make_loaders(
        zimage, Path(assets['bundle']), assets['text_encoder'], assets['vae'], load_file, convert_ldm_vae_checkpoint)
    native_load = zimage.ZImageModel.load_model

    def load_model(self):
        native_load(self)
        if getattr(self, 'assistant_lora', None) is not None:
            rebind_quantized(self.assistant_lora)
    zimage.ZImageModel.load_model = load_model
    resolver = importlib.import_module('toolkit.util.get_model')
    resolver.get_all_models = lambda: [zimage.ZImageModel]
