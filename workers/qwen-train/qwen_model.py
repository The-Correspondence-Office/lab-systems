"""Local-only loader for the pinned Qwen-Image 2.1 model."""
from pathlib import Path

from qwen_contract import LOADER_IDENTITY


def make_model_class(qwen, bundle: Path):
    class OfflineQwenImage2Model(qwen.QwenImage2Model):
        def load_model(self):
            # Upstream load_model without the hub fallback and the turbo training adapter:
            # each pinned Comfy file takes its config from the local bundle, which has the
            # Qwen/Qwen-Image-2.1 layout (transformer/, text_encoder/, vae/, processor/).
            if self.is_turbo or self.model_config.assistant_lora_path is not None:
                raise ValueError('Qwen-Image 2.1 training uses the base model only')
            local, kwargs = str(bundle), self.model_config.model_kwargs
            self.print_and_status_update('Loading Qwen-Image 2.1 model')
            transformer = qwen.QwenImage21Transformer2DModel.load(
                self.model_config.name_or_path, config_path=local, **self.component_load_kwargs('transformer'))
            qwen.flush()
            processor = qwen.QwenImage21TextEncoder.load_processor(local, local_files_only=True)
            text_encoder = qwen.QwenImage21TextEncoder.load_model(
                kwargs['text_encoder_path'], dtype=self.torch_dtype, config_path=local, subfolder='text_encoder')
            text_encoder.patch_vision_patch_embed()
            text_encoder.aitk_post_load(**self.component_load_kwargs('te'))
            text_encoder.requires_grad_(False)
            text_encoder.eval()
            qwen.flush()
            vae = qwen.AutoencoderKLQwenImage21.load(
                kwargs['vae_path'], config_path=local, **self.component_load_kwargs('vae'))
            vae.requires_grad_(False)
            vae.eval()
            self.noise_scheduler = self.get_train_scheduler()
            self.vae = vae
            self.text_encoder = [text_encoder]
            self.tokenizer = [processor.tokenizer]
            self.processor = processor
            self.model = transformer
            self.prompt_encoder = qwen.QwenImage21PromptEncoder(text_encoder, processor)
            self.pipeline = qwen.QwenImage21Pipeline(self)
            # Upstream samples with a new scheduler per image, which the Toolkit step hook
            # never sees. One scheduler on the holder's pipeline gets wrapped, so previews
            # can be cancelled per denoising step.
            self.pipeline.scheduler = self.get_train_scheduler()

        def get_sample_scheduler(self):
            return self.pipeline.scheduler

    return OfflineQwenImage2Model


def setup_model(state):
    # Called only by the child AFTER enforcing offline flags, before discovery.
    import importlib
    if state['assets']['loader'] != LOADER_IDENTITY:
        raise ValueError('Qwen-Image 2.1 loader identity mismatch')
    qwen = importlib.import_module('extensions_built_in.diffusion_models.qwen_image_2.qwen_image_2')
    cls = make_model_class(qwen, Path(state['assets']['bundle']))
    resolver = importlib.import_module('toolkit.util.get_model')
    resolver.get_all_models = lambda: [cls]
