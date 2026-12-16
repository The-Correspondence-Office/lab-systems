"""Small local-only overrides of the pinned FLUX.3 Klein model."""
from pathlib import Path

from flux3_contract import LOADER_IDENTITY


def offline_text_encoder(base):
    class Int8TiedFlux3TextEncoder(base):
        # Upstream copies the tied embedding into lm_head before the comfy_quant
        # import. With the int8 ConvRot embedding that copy is int8 and the strict
        # load fails. Tie lm_head to the imported (unrotated) table instead.
        @classmethod
        def convert_state_dict_on_load(cls, state_dict):
            state_dict = super().convert_state_dict_on_load(state_dict)
            if not state_dict['model.language_model.embed_tokens.weight'].is_floating_point():
                del state_dict['lm_head.weight']
            return state_dict

        @classmethod
        def _load_state_dict_with_quantized(cls, model, state_dict):
            if 'lm_head.weight' not in state_dict:
                embed = model.get_submodule('model.language_model.embed_tokens')
                state_dict = {**state_dict, 'lm_head.weight': embed.weight}
            return base._load_state_dict_with_quantized(model, state_dict)

    return Int8TiedFlux3TextEncoder


def make_model_class(flux3, bundle: Path):
    encoder_cls = offline_text_encoder(flux3.Flux3TextEncoder)

    class OfflineFlux3Model(flux3.Flux3Model):
        def _load_package_config(self):
            # The base package config.json is gated and not provisioned. Upstream
            # then uses the canonical Klein layout; the strict import of the pinned
            # DiT checks it, and a distilled file is rejected by its ref_time_in keys.
            return None

        def _load_text_encoder(self):
            local = str(bundle / 'qwen3vl')
            kwargs = self.component_load_kwargs('te')
            encoder = encoder_cls.load_model(
                self.model_config.te_name_or_path, dtype=kwargs['dtype'], config_path=local, subfolder='',
                qtype=kwargs['qtype'], quantize_on_load=False, use_comfy_weights=False)
            processor = encoder_cls.load_processor(local, subfolder='', local_files_only=True)
            processor.tokenizer.padding_side = 'right'
            encoder.drop_vision_tower()
            encoder.eval()
            encoder.requires_grad_(False)
            flux3.flush()
            return processor, encoder

    return OfflineFlux3Model


def setup_model(state):
    # Called only by the child AFTER enforcing offline flags, before discovery.
    import importlib
    if state['assets']['loader'] != LOADER_IDENTITY:
        raise ValueError('FLUX.3 loader identity mismatch')
    flux3 = importlib.import_module('extensions_built_in.diffusion_models.flux3.flux3')
    cls = make_model_class(flux3, Path(state['assets']['bundle']))
    resolver = importlib.import_module('toolkit.util.get_model')
    resolver.get_all_models = lambda: [cls]
