"""Run the local SOMA model and write a capture-compatible motion archive."""
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

MODEL = 'Kimodo-SOMA-RP-v1.2'
FPS = 30


def bvh(rest, rotations, root, names, parents, fps):
    # Use the standard T-pose and a single animated Hips root, like capture.py.
    import numpy as np
    from scipy.spatial.transform import Rotation

    lines = ['HIERARCHY']
    order = []

    def joint(i, indent):
        order.append(i)
        offset = (rest[i] - rest[parents[i]]) * 100 if i else np.zeros(3)
        lines.extend([indent + ('JOINT ' if i else 'ROOT ') + names[i], indent + '{',
                      indent + '  OFFSET %.6f %.6f %.6f' % tuple(offset),
                      indent + '  CHANNELS ' + ('3 ' if i else '6 Xposition Yposition Zposition ')
                      + 'Zrotation Xrotation Yrotation'])
        for child, parent in enumerate(parents):
            if parent == i:
                joint(child, indent + '  ')
        if i not in parents:
            lines.extend(indent + s for s in ['  End Site', '  {', '    OFFSET 0 0 0', '  }'])
        lines.append(indent + '}')

    joint(0, '')
    lines.extend(['MOTION', f'Frames: {len(root)}', f'Frame Time: {1 / fps:.10f}'])
    angles = Rotation.from_matrix(rotations[:, order].reshape(-1, 3, 3)).as_euler('ZXY', degrees=True)
    frames = np.column_stack((root * 100, angles.reshape(len(root), -1)))
    return '\n'.join(lines + [' '.join(f'{v:.6f}' for v in frame) for frame in frames]) + '\n'


def preview(work, positions, names, parents, fps):
    import numpy as np
    from PIL import Image, ImageDraw

    # Fixed oblique view so forward travel is visible without camera motion.
    xy = positions @ np.array([[0.8, 0.12], [0, -0.98], [-0.6, 0.16]])
    bounds = xy.reshape(-1, 2)
    center = (bounds.max(0) + bounds.min(0)) / 2
    pixels = (xy - center) * (560 / max(0.1, np.ptp(bounds, axis=0).max())) + 320
    cmd = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '640x640',
           '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
           str(work / 'skeleton.mp4')]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t, points in enumerate(pixels):
            image = Image.new('RGB', (640, 640), '#191919')
            draw = ImageDraw.Draw(image)
            for i in range(1, len(points)):
                color = '#5ac8f5' if names[i].startswith('Left') else '#ffaf5a'
                draw.line([tuple(points[parents[i]]), tuple(points[i])], color, width=5)
            for x, y in points:
                draw.ellipse((x-3, y-3, x+3, y+3), fill='white')
            if not t:
                image.save(work / 'preview.jpg', quality=90)
            proc.stdin.write(image.tobytes())
    if proc.returncode:
        raise RuntimeError('Could not encode skeleton.mp4')


def export(work, positions, rotations, rest, names, parents, fps):
    import numpy as np

    if not all(np.isfinite(x).all() for x in (positions, rotations, rest)):
        raise ValueError('Non-finite motion')
    info = dict(fps=float(fps), frame_count=len(positions), joints=names, parents=parents, units='cm')
    preview(work, positions, names, parents, fps)
    with ZipFile(work / 'scene.zip', 'w') as archive:
        archive.write(work / 'preview.jpg', 'preview.jpg')
        archive.write(work / 'skeleton.mp4', 'skeleton.mp4')
        archive.writestr('scene.json', json.dumps(info, allow_nan=False))
        archive.writestr('motion.bvh', bvh(rest, rotations, positions[:, 0], names, parents, fps))
    return info


def encode(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    root = '/models/Qwen3-8B'
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    model = AutoModel.from_pretrained(root, local_files_only=True, dtype=torch.bfloat16,
                                     device_map='cuda:0').eval()
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors='pt').to('cuda')
    with torch.no_grad():
        hidden = model(**inputs, use_cache=False).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = ((hidden * mask).sum(1) / mask.sum(1)).float().cpu()
        projection = torch.load('/models/projection/qwen3_8b_projection.pt', weights_only=True, map_location='cpu')
        return torch.nn.functional.linear(pooled, projection['weight'], projection['bias'])[:, None]


def generate(work, params):
    import torch
    from kimodo import load_model
    from kimodo.constraints import FullBodyConstraintSet, Root2DConstraintSet
    from kimodo.tools import seed_everything

    if not torch.cuda.is_available():
        raise RuntimeError('Kimodo requires a CUDA GPU')
    # Encode first so the 8B encoder and denoiser do not share VRAM.
    from kimodo.sanitize import sanitize_texts
    prompts = sanitize_texts([params['prompt']])
    embedding = encode(prompts)
    torch.cuda.empty_cache()

    def cached(texts):
        if list(texts) != prompts:
            raise ValueError('Expected the original motion prompt')
        return embedding, [1]

    model = load_model(MODEL, device='cuda', text_encoder=cached)
    controls = [cls.from_dict(model.skeleton, params[key])
                for key, cls in [('path', Root2DConstraintSet), ('poses', FullBodyConstraintSet)]
                if params[key]['frame_indices']]
    seed_everything(params['seed'])
    (work / 'sample').touch()
    with torch.no_grad():
        result = model([params['prompt']], [params['frames']], num_samples=1, multi_prompt=True,
                       constraint_lst=controls, num_denoising_steps=params['steps'],
                       post_processing=True, return_numpy=True)
    (work / 'export').touch()
    skeleton = model.skeleton.somaskel77
    export(work, result['posed_joints'][0], result['local_rot_mats'][0], skeleton.neutral_joints.cpu().numpy(),
           skeleton.bone_order_names, skeleton.joint_parents.tolist(), model.fps)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    try:
        generate(folder, json.loads((folder / 'params.json').read_text()))
    except Exception as exc:
        (folder / 'error.txt').write_text(f'{type(exc).__name__}: {exc}'[:1000])
        raise
