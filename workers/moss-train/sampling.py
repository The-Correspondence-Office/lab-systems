"""Pinned Toolkit sampling adapter. Imported/constructed only inside the training child."""
from __future__ import annotations

import random
from contextlib import contextmanager
from types import SimpleNamespace

import previews
from contract import sha256


def _runtime():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from toolkit.accelerator import unwrap_model
    from toolkit.config_modules import GenerateImageConfig
    return SimpleNamespace(torch=torch, np=np, config=GenerateImageConfig,
                           unwrap=unwrap_model, load_file=load_file)


class ToolkitPreview:
    def __init__(self, run, fingerprint, config, *, runtime=None):
        self.run, self.fingerprint, self.config = run, fingerprint, config
        self.rt = runtime or _runtime()

    @contextmanager
    def preserve_rng(self):
        torch, np = self.rt.torch, self.rt.np
        python_state, numpy_state = random.getstate(), np.random.get_state()
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    def cache(self, trainer):
        sd = trainer.sd
        cache = []
        with self.preserve_rng(), self.rt.torch.no_grad():
            for item in previews.settings(self.config, 0)['images']:
                pair = {}
                for key, prompt in (('conditional', item['prompt']), ('unconditional', '')):
                    trainer.check_stop()
                    self.validate_prompt(sd, prompt)
                    pair[key] = sd.encode_prompt(prompt).detach().to('cpu')
                    trainer.check_stop()
                cache.append(pair)
        sd.sample_prompts_cache = cache

    def validate_prompt(self, sd, prompt):
        # Match MOSS's real chat-templated input, before its truncating tokenizer.
        tokens = sd.tokenizer(sd._chat(prompt), truncation=False)['input_ids']
        if len(tokens) > min(4096, sd.max_text_length):
            raise ValueError('preview prompt exceeds MOSS input token limit')

    def ensure(self, trainer, step, checkpoint=None):
        def writer(stage, manifest):
            self.generate(trainer, stage, manifest, checkpoint)
        trainer.check_stop()
        return previews.publish(self.run, self.fingerprint, self.config, step, writer,
                                checkpoint, trainer.check_stop)

    def image_configs(self, trainer, stage, manifest):
        configs = []
        for item in manifest['images']:
            path = stage / item['file']
            # The constructor interprets '--' flags, including paths. Never give it user text.
            config = self.rt.config(prompt='', prompt_2='', negative_prompt='', negative_prompt_2='',
                width=manifest['width'], height=manifest['height'],
                num_inference_steps=manifest['inference_steps'], guidance_scale=manifest['guidance_scale'],
                seed=item['seed'], network_multiplier=item.get('lora_strength', manifest['lora_strength']),
                output_path=str(path), output_ext='png', add_prompt_file=False)
            config.prompt = config.prompt_2 = item['prompt']
            def save(image, count=0, max_count=0, path=path):
                trainer.check_stop()
                # Native save_image_atomic emits thumbnails/tmp dirs. Our whole-set stage
                # already provides atomicity; save only the contracted PNG, no extra files.
                with path.open('xb') as stream:
                    image.save(stream, format='PNG')
                trainer.check_stop()
            config.save_image_atomic = save
            configs.append(config)
        return configs

    def generate(self, trainer, stage, manifest, checkpoint):
        sd, torch = trainer.sd, self.rt.torch
        trainer.check_stop()
        network = self.rt.unwrap(sd.network)
        if network.can_merge_in or network.is_merged_in:
            raise ValueError('preview must never merge quantized model weights')
        # A CPU LoRA copy only. load_state_dict restores in-place: optimizer parameter
        # objects, moments and existing gradients must not be replaced or rounded.
        live = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        modes = [(module, module.training) for module in network.modules()]
        grad_flags = [(param, param.requires_grad) for param in network.parameters()]
        multiplier, active = network.multiplier, network.is_active
        previous_hook = sd.sample_step_hook
        previous_device_state = sd.device_state
        prompt_cache = sd.sample_prompts_cache
        installer = sd._install_sample_step_hooks
        had_installer = '_install_sample_step_hooks' in sd.__dict__
        cleanups = []
        def install(pipeline):
            unwrap = installer(pipeline)
            done = False
            def cleanup():
                nonlocal done
                if not done:
                    done = True
                    unwrap()
            cleanups.append(cleanup)
            return cleanup
        with self.preserve_rng(), torch.no_grad():
            try:
                if checkpoint:
                    path = checkpoint['path'] / 'adapter.safetensors'
                    digest = checkpoint['files']['adapter.safetensors']
                    if sha256(path) != digest or network.load_weights(str(path)):
                        raise ValueError('published adapter failed strict preview load')
                    # Upstream discards load_state_dict's missing keys. Round-trip the
                    # serialized mapping to detect silent unmatched/partial loads.
                    # Export fp32: re-rounding live fp32 to bf16 could hide a no-op load.
                    serialized = self.rt.load_file(str(path))
                    roundtrip = network.get_state_dict(dtype=torch.float32)
                    if (sha256(path) != digest or set(serialized) != set(roundtrip)
                            or any(not torch.equal(value, roundtrip[key]) for key, value in serialized.items())):
                        raise ValueError('published adapter preview round-trip mismatch')
                    del serialized, roundtrip
                sd.sample_step_hook = lambda step_index, num_steps, latents: trainer.check_stop()
                sd._install_sample_step_hooks = install
                trainer.check_stop()
                # network context managers re-enable is_active, so baseline MUST use
                # multiplier=0 even when a resumed trained adapter is already loaded.
                # One cached prompt per image: a checkpoint set renders each prompt once per strength.
                sd.sample_prompts_cache = [prompt_cache[i] for i in previews.prompt_indexes(self.config, manifest['step'])]
                sd.generate_images(self.image_configs(trainer, stage, manifest))
                trainer.check_stop()
            finally:
                # generate_images does not have its own finally. Preview errors abort
                # the child rather than letting training continue in altered state.
                try:
                    for cleanup in reversed(cleanups):
                        cleanup()
                finally:
                    sd.sample_prompts_cache = prompt_cache
                    sd.sample_step_hook = previous_hook
                    if had_installer:
                        sd._install_sample_step_hooks = installer
                    else:
                        sd.__dict__.pop('_install_sample_step_hooks', None)
                    try:
                        if sd.device_state is not None and sd.device_state is not previous_device_state:
                            sd.restore_device_state()
                    finally:
                        sd.device_state = previous_device_state
                        network.load_state_dict(live, strict=True)
                        network.multiplier, network.is_active = multiplier, active
                        for module, training in modes:
                            module.training = training
                        for param, requires_grad in grad_flags:
                            param.requires_grad_(requires_grad)
                        # Keep the reusable prompt cache on CPU even if an upstream
                        # PromptEmbeds implementation happens to mutate in .to().
                        for pair in sd.sample_prompts_cache:
                            for key, value in pair.items():
                                pair[key] = value.to('cpu')
            trainer.ensure_params_requires_grad(force=True)
