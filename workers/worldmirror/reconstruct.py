"""WorldMirror runs offline. Only processed views and reconstruction data leave the job."""
import json
import sys
from pathlib import Path
from worker import sample_indices


def prepare(folder, paths, p):
    folder.mkdir()
    if 'fps' in p:
        import cv2
        cap = cv2.VideoCapture(paths[0])
        try:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            rate = cap.get(cv2.CAP_PROP_FPS)
            indices = sample_indices(frames, rate, p['fps'], p['max_frames'])
            for i, pos in enumerate(indices):
                if pos and not cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * pos / rate):
                    raise ValueError(f'Cannot seek to frame {pos}')
                ok, frame = cap.read()
                if not ok or not cv2.imwrite(str(folder / f'{i:03}.png'), frame):
                    raise ValueError(f'Cannot read video frame {pos}')
        finally:
            cap.release()
    else:
        from PIL import Image, ImageOps
        for i, path in enumerate(paths):
            with Image.open(path) as src:
                ImageOps.exif_transpose(src).convert('RGB').save(folder / f'{i:03}.png')


def reconstruct(work, paths, p):
    views = work / 'views'
    prepare(views, paths, p)
    (work / 'Infer').touch()
    import torch
    from hyworld2.worldrecon.pipeline import WorldMirrorPipeline
    pipeline = WorldMirrorPipeline.from_pretrained('/models', enable_bf16=True)
    with torch.inference_mode():
        out = pipeline(str(views), output_path=str(work), target_size=int(p['resolution']),
                       save_colmap=True, save_conf=True, sky_mask_source='model',
                       apply_sky_mask=p['remove_sky'], save_sky_mask=p['remove_sky'], model_sky_threshold=p['sky_threshold'],
                       apply_edge_mask=p['filter_edges'], edge_depth_threshold=p['edge_depth_threshold'],
                       edge_normal_threshold=p['edge_normal_threshold'],
                       apply_confidence_mask=p['confidence_percentile'] > 0,
                       confidence_percentile=p['confidence_percentile'],
                       compress_pts_max_points=p['max_points'], compress_pts_voxel_size=p['voxel_size'],
                       compress_gs_max_points=p['max_splats'])
    if not out:
        raise ValueError('Could not reconstruct these views. Use overlapping views of the same scene with the same aspect ratio.')
    (work / 'Export').touch()
    from bundle import pack
    stats = pack(Path(out), work / 'scene.zip', p['max_splats'])
    stats['peak_vram_mib'] = torch.cuda.max_memory_allocated() // (1024 * 1024)
    (work / 'meta.json').write_text(json.dumps(stats))


if __name__ == '__main__':
    work = Path(sys.argv[1])
    try:
        reconstruct(work, sys.argv[3:], json.loads(sys.argv[2]))
    except Exception as exc:
        (work / 'error.txt').write_text(f'{type(exc).__name__}: {exc}'[:500])
        raise
