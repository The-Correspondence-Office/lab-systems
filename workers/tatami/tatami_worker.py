"""Comfy Tatami image-to-material workflow, using native ComfyUI nodes."""
from pathlib import Path

import labcomfy
import labworker

KIND = 'tatami.material'
MODEL = 'qwen_image_edit_2509_int8_convrot.safetensors'
# Output order and Marigold task. Each task shares one encoding and conditioning.
TASKS = {'basecolor': 'albedo', 'normal': 'normals', 'height': 'depth', 'roughness': 'albedo', 'ao': 'depth'}
VAES = {task: f'marigold_v2_{task}_vae.safetensors' for task in ('albedo', 'normals')}
VAES['depth'] = 'marigold_v2_depth_log_stage2_vae.safetensors'
CONDITIONS = {task: f'marigold_v2_{task}_conditioning.safetensors' for task in VAES}
LORAS = {name: f'comfy_tatami_{name}.safetensors' for name in TASKS}
SIZES = {
    f'diffusion_models/{MODEL}': 20499083752,
    **{f'loras/{file}': 1703764632 for file in LORAS.values()},
    **{f'vae/{file}': 253806278 for file in VAES.values()},
    f'embeddings/{CONDITIONS["albedo"]}': 2573432,
    f'embeddings/{CONDITIONS["normals"]}': 2537592,
    f'embeddings/{CONDITIONS["depth"]}': 2422904,
}


def check(job):
    if job.kind != KIND:
        raise ValueError('unknown Tatami kind')
    periodic = job.params.get('periodic', False)
    if job.params.keys() - {'periodic'} or type(periodic) is not bool:
        raise ValueError('Tatami accepts only periodic (boolean)')
    images = job.inputs.get('image', [])
    if (job.inputs.keys() != {'image'} or len(images) != 1 or images[0].get('media', 'image') != 'image'
            or not images[0].get('path')):
        raise ValueError('Tatami requires one texture image')
    return images[0]['path'], periodic


def workflow(image, job_id, periodic):
    graph = {}

    def add(node, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {'class_type': node, 'inputs': inputs}
        return [key, 0]

    pixels = add('LoadImage', image=image)
    model = add('UNETLoader', unet_name=MODEL, weight_dtype='default')
    if periodic:
        model = add('SeamlessTiling', model=model, tile_x=True, tile_y=True)
    model = add('ModelSamplingAuraFlow', model=model, shift=1.73, sampling='img_to_img_velocity')
    noise = add('DisableNoise')
    sampler = add('KSamplerSelect', sampler_name='euler')
    sigmas = add('ManualSigmas', sigmas='0.5, 0')
    tasks = {}
    for task, filename in VAES.items():
        vae = add('VAELoader', vae_name=filename)
        if periodic:
            vae = add('SeamlessTilingVAE', vae=vae, tile_x=True, tile_y=True)
        latent = add('VAEEncode', pixels=pixels, vae=vae)
        tasks[task] = vae, latent, add('ConditioningLoader', conditioning_name=CONDITIONS[task])

    for name, task in TASKS.items():
        vae, latent, conditioning = tasks[task]
        patched = add('LoraLoaderModelOnly', model=model, lora_name=LORAS[name], strength_model=1.0)
        guider = add('BasicGuider', model=patched, conditioning=conditioning)
        samples = add('SamplerCustomAdvanced', noise=noise, guider=guider, sampler=sampler,
                      sigmas=sigmas, latent_image=latent)
        result = add('VAEDecode', samples=samples, vae=vae)
        # AO and roughness are already grayscale predictions, not depth or linear albedo.
        if name not in ('roughness', 'ao'):
            result = add('MarigoldV2PostProcess', image=result, prediction=task)
        add('SaveImageAdvanced', images=result, filename_prefix=f'lab/{job_id}/{name}', format='png', **{
            'format.bit_depth': '16-bit' if name == 'height' else '8-bit',
            'format.input_color_space': 'sRGB',
            'format.channels': 'auto' if name in ('basecolor', 'normal') else 'grayscale (1 channel)',
        })
    return graph


class TatamiWorker:
    name = 'tatami'
    kinds = [{
        'id': KIND, 'title': 'Tatami · material maps', 'form': 'tatami', 'output': 'image', 'max_runtime_s': 1800,
        'inputs': [{'field': 'image', 'media': ['image'], 'min': 1, 'max': 1}],
        'params': {'type': 'object', 'additionalProperties': False, 'properties': {
            'periodic': {'type': 'boolean', 'default': False, 'description': 'Wrap both axes for a tileable texture.'},
        }},
    }]

    def __init__(self, comfy, models_dir):
        self.comfy = comfy
        self.models = Path(models_dir)

    def ready(self):
        return self.comfy.ready()

    def available(self):
        missing = labcomfy.missing(self.models, SIZES, lambda _: '', SIZES)
        if missing:
            return {KIND: labcomfy.missing_text(missing)}
        try:
            nodes = self.comfy.object_info()
        except (OSError, ValueError):
            return {KIND: 'ComfyUI node information is unavailable'}
        required = {n['class_type'] for n in workflow('test.png', 0, True).values()}
        if absent := required - nodes.keys():
            return {KIND: 'missing ComfyUI nodes: ' + ', '.join(sorted(absent))}
        return {KIND: None}

    def validate(self, job):
        check(job)
        if reason := self.available()[KIND]:
            raise ValueError(reason)

    def run(self, job, progress):
        try:
            path, periodic = check(job)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        try:
            graph = workflow(self.comfy.stage(job, path), job.id, periodic)
            files = self.comfy.run(job, graph, progress)
        finally:
            self.comfy.cleanup(job)
        # labcomfy returns files in numeric save-node order. Drop Comfy's counters without re-encoding.
        if len(files) != len(TASKS) or any(not f.startswith(name + '_') or not f.endswith('.png')
                                           for name, f in zip(TASKS, files)):
            raise labworker.JobError('expected one PNG per Tatami map')
        outputs = [f'{name}.png' for name in TASKS]
        for src, dst in zip(files, outputs):
            (job.out_dir / src).rename(job.out_dir / dst)
        return outputs, {'maps': list(TASKS), 'periodic': periodic}


if __name__ == '__main__':
    labcomfy.serve(TatamiWorker)
