"""Single-job 4DAnyone runner. Never import a model or checkpoint from a scene."""
import json
import re
import shutil
import stat
import sys
from fractions import Fraction
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

ROOT = Path('/opt/4danyone')
MODELS = Path('/models')
MAX_VIEWS = 72
sys.path.insert(0, str(ROOT))


def missing(kind, perceptual=False):
    from fdanyone import assets

    files = [Path(assets.BIREFNET_DIR) / name for name in assets.BIREFNET_FILES]
    if kind == 'gvhmr.capture':
        files = [name for name, _ in assets.GVHMR_LINKS]
    elif kind == 'fdanyone.views':
        # ensure_models checks the whole published set even for Base.
        files.extend((*assets.MODEL_FILES, assets.SMPLX_MODEL))
    elif perceptual:
        files.append(assets.PERCEPTUAL_VGG19)
    if kind != 'fdanyone.reconstruct':
        for name in ('hmr4d/__init__.py', 'tools/demo/demo.py'):
            if not (ROOT / 'third_party/GVHMR' / name).is_file():
                return f'Missing GVHMR checkout: {name}'
    return next((f'Missing {MODELS / name}' for name in files if not (MODELS / name).is_file()), None)


def scene_info(output):
    from fdanyone.config import INFERENCE

    count = output['target_views']
    if type(count) is not int or not 6 <= count <= MAX_VIEWS or count % 6:
        raise ValueError('Invalid view count')
    if (output['width'], output['height'], output['frames_per_video']) != (
            INFERENCE.width, INFERENCE.height, INFERENCE.num_frames):
        raise ValueError('Invalid 4DAnyone video dimensions or frame count')
    if not re.fullmatch(r'[1-9]\d{0,9}/[1-9]\d{0,9}', output['fps']):
        raise ValueError('Invalid frame rate')
    return dict(views=count, fps=float(Fraction(output['fps'])), frame_count=INFERENCE.num_frames)


def pack_views(source, destination):
    import av
    from io import BytesIO
    from fdanyone.result_videos import read_target_videos

    output = json.loads((source / 'metadata.json').read_text())['output']
    info = scene_info(output)
    rig = json.loads((source / 'cameras.json').read_text())
    videos = read_target_videos(source, rig['cameras'])
    if len(videos) != info['views']:
        raise ValueError('Camera count differs from output')
    preview = BytesIO()
    with av.open(str(videos[0])) as container:
        next(container.decode(video=0)).to_image().save(preview, format='JPEG', quality=90)
    with ZipFile(destination, 'w', compression=ZIP_STORED) as archive:
        archive.writestr('scene.json', json.dumps(info))
        archive.writestr('preview.jpg', preview.getvalue())
        # Only output is required. Preserve the rational FPS for exact PTS checks.
        archive.writestr('metadata.json', json.dumps({'output': output}))
        for i, (camera, path) in enumerate(zip(rig['cameras'], videos, strict=True)):
            camera.pop('skeleton_video', None)
            camera['video'] = f'view_{i:03}.mp4'
            archive.write(path, camera['video'])
        archive.writestr('cameras.json', json.dumps(rig, allow_nan=False))
    return info


def check_video(path, output):
    import av

    with path.open('rb') as file:
        if file.read(8)[4:] != b'ftyp':
            raise ValueError('Expected MP4 video')
    with av.open(str(path), format='mov', options={'protocol_whitelist': 'file'}) as container:
        stream = container.streams.video[0]
        if (len(container.streams) != 1 or stream.codec_context.name != 'h264'
                or stream.frames != output['frames_per_video'] or stream.average_rate != Fraction(output['fps'])
                or (stream.width, stream.height) != (output['width'], output['height'])):
            raise ValueError(f'Unexpected video stream: {path.name}')
    # Upstream prepare verifies the decoded raster, frame count and every PTS.


def stage_views(scene, result):
    """Restore canonical names in a new directory, never extracting archive paths."""
    from fdanyone.reconstruction.data import read_cameras
    from fdanyone.result_videos import target_video_path

    with ZipFile(scene) as archive:
        entries = archive.infolist()
        names = set(archive.namelist())
        if len(entries) != len(names) or len(entries) > MAX_VIEWS + 4:
            raise ValueError('Duplicate or excessive scene entries')
        for item in entries:
            limit = 128 << 20 if item.filename.endswith('.mp4') else 2 << 20
            if (item.compress_type != ZIP_STORED or item.compress_size != item.file_size
                    or not 0 < item.file_size <= limit or item.flag_bits & 1
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError('Invalid scene entry')
        if not {'metadata.json', 'scene.json', 'cameras.json', 'preview.jpg'} <= names:
            raise ValueError('Expected a scene.zip from fdanyone.views')
        output = json.loads(archive.read('metadata.json'))['output']
        info = scene_info(output)
        videos = [f'view_{i:03}.mp4' for i in range(info['views'])]
        if len(entries) != len(videos) + 4 or not names.issuperset(videos) or json.loads(archive.read('scene.json')) != info:
            raise ValueError('Scene does not match view inventory')
        rig = json.loads(archive.read('cameras.json'))
        cameras = rig['cameras']
        if len(cameras) != len(videos):
            raise ValueError('Invalid camera count')
        for i, camera in enumerate(cameras):
            if (type(camera['camera_id']) is not int or camera['camera_id'] != i or camera['video'] != videos[i]
                    or camera['image_width'] != output['width'] or camera['image_height'] != output['height']):
                raise ValueError('Invalid camera inventory')
            camera['video'] = str(target_video_path(i))
        result.mkdir()
        (result / 'videos').mkdir()
        (result / 'cameras.json').write_text(json.dumps(rig, allow_nan=False))
        read_cameras(result / 'cameras.json')
        for i, name in enumerate(videos):
            path = result / target_video_path(i)
            with archive.open(name) as src, path.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            check_video(path, output)
        (result / 'metadata.json').write_text(json.dumps({'output': output}, allow_nan=False))


def execute(work, kind, params, paths):
    generate = kind == 'fdanyone.views'
    reason = missing(kind, params.get('perceptual_weight'))
    if reason:
        raise FileNotFoundError(reason)
    if kind == 'gvhmr.capture':
        from capture import capture
        return capture(work, paths[0], params, MODELS, ROOT / 'third_party/GVHMR')
    source = work / 'views'
    destination = work / 'scene.zip'
    if generate:
        from inference import inference

        inference(video_path=paths[0], reference_video_paths=paths[1:] or None, output_dir=str(source),
                  model_dir=str(MODELS), gvhmr_root=str(ROOT / 'third_party/GVHMR'), **params)
        (work / 'export').touch()
        return pack_views(source, destination)

    from fdanyone.reconstruction.pipeline import run
    import export4d

    stage_views(paths[0], source)
    output = work / 'reconstruction'
    # Avoid prefetching full video batches into the container's 64 MiB /dev/shm.
    run(source, output, dict(params, loader_workers=0), model_dir=MODELS, resume=False)
    (work / 'export').touch()
    return export4d.pack(output, destination)


if __name__ == '__main__':
    work = Path(sys.argv[1])
    try:
        meta = execute(work, sys.argv[2], json.loads(sys.argv[3]), sys.argv[4:])
        (work / 'meta.json').write_text(json.dumps(meta, allow_nan=False))
    except Exception as exc:
        (work / 'error.txt').write_text(f'{type(exc).__name__}: {exc}'[:2000])
        raise
