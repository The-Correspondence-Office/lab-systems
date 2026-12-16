"""One subprocess per model so all CUDA allocations die between stages."""
import json
import os
import sys
from pathlib import Path

DIT = 'hunyuan3d-dit-v2-1'
MAX_PAINT_FACES = 100000


def prepare_image(path, remove_background):
    from PIL import Image, ImageOps
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert('RGBA')
    if remove_background and image.getchannel('A').getextrema() == (255, 255):
        from rembg import new_session, remove
        image = remove(image, session=new_session('u2net', providers=['CPUExecutionProvider']))
    if not image.getchannel('A').getbbox():
        raise ValueError('Image has no visible foreground')
    return image


def geometry(mesh, p):
    import trimesh
    # Drop old materials and weld UV seams before decimation and the new atlas.
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, validate=p['cleanup'])
    if mesh.is_empty or not len(mesh.faces):
        raise ValueError('Mesh has no triangles')
    if 0 < p['target_faces'] < len(mesh.faces):
        mesh = mesh.simplify_quadric_decimation(face_count=p['target_faces'])
    return mesh


def shape(work, p, image):
    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        '/models', subfolder=DIT, use_safetensors=False, variant='fp16')
    mesh = pipe(image=image, generator=torch.Generator(device='cuda').manual_seed(p['seed']),
                num_inference_steps=p['steps'], guidance_scale=p['guidance'],
                octree_resolution=p['octree_resolution'])[0]
    geometry(mesh, p).export(work / 'mesh.glb')


def pack(obj, output):
    import trimesh
    from PIL import Image
    mesh = trimesh.load(obj, force='mesh', process=False)
    if mesh.visual.uv is None:
        raise ValueError('Paint output has no UV coordinates')
    with Image.open(obj.with_suffix('.jpg')) as color, \
            Image.open(obj.with_name(obj.stem + '_roughness.jpg')) as rough, \
            Image.open(obj.with_name(obj.stem + '_metallic.jpg')) as metal:
        # glTF stores roughness in green and metallic in blue.
        mr = Image.merge('RGB', (Image.new('L', rough.size, 255), rough.convert('L'), metal.convert('L')))
        mesh.visual.material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=color, metallicRoughnessTexture=mr, metallicFactor=1.0, roughnessFactor=1.0)
        mesh.export(output)


def paint_mesh(p, work):
    import trimesh
    # Apply GLB node transforms and discard old materials before UV unwrapping.
    with open(p.get('mesh', work / 'mesh.glb'), 'rb') as src:
        mesh = trimesh.load_scene(src, file_type='glb', skip_materials=True).to_mesh()
    target = min(p['target_faces'] or MAX_PAINT_FACES, MAX_PAINT_FACES)
    mesh = geometry(mesh, dict(p, target_faces=target, cleanup='mesh' in p and p['cleanup']))
    if not len(mesh.faces) or len(mesh.faces) > MAX_PAINT_FACES:
        raise ValueError('Could not simplify mesh for paint')
    return mesh


def paint(work, p, image):
    source = work / 'geometry.ply'
    paint_mesh(p, work).export(source)
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    os.environ.update(PAINT_SEED=str(p['seed']), PAINT_STEPS=str(p['paint_steps']),
                      PAINT_GUIDANCE=str(p['paint_guidance']))
    config = Hunyuan3DPaintConfig(p['views'], int(p['texture_resolution']))
    config.multiview_pretrained_path = '/models'
    config.dino_ckpt_path = '/models/dinov2-giant'
    config.realesrgan_ckpt_path = '/models/RealESRGAN_x4plus.pth'
    config.custom_pipeline = 'hy3dpaint/hunyuanpaintpbr'
    obj = work / 'paint.obj'
    Hunyuan3DPaintPipeline(config)(mesh_path=str(source), image_path=image, output_mesh_path=str(obj),
                                  use_remesh=False, save_glb=False)
    pack(obj, work / 'mesh.glb')


if __name__ == '__main__':
    name, folder, raw = sys.argv[1:]
    work, params = Path(folder), json.loads(raw)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', U2NET_HOME='/models')
    sys.path[:0] = [str(Path.cwd() / ('hy3d' + name)), str(Path.cwd())]
    try:
        cached = work / 'image.png'
        if not cached.exists():
            prepare_image(params['image'], params['remove_background']).save(cached)
        from PIL import Image
        with Image.open(cached) as image:
            (shape if name == 'shape' else paint)(work, params, image)
    except Exception as exc:
        (work / 'error.txt').write_text(f'{type(exc).__name__}: {exc}'[:500])
        raise
