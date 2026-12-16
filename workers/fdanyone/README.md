# 4DAnyone

Use **3D → 4DAnyone** for a moving person. For a static room, use WorldMirror.

1. Generate views. Use stable, well-lit portrait video of one person, preferably 1080 × 1920 or larger. Keep the upper body or full body in the frame for at least 121 frames. Optional reference videos must show the same action at the same time. Turbo is faster than Base. Start with one ring of 24 cameras. The total number of views must be a multiple of six.
2. Reconstruct from the views result. The upstream default is 100,000 steps with a batch of four. Reduce the batch size and image scale to use less GPU memory. A short run checks the pipeline but does not give a finished model.
3. Play, seek or orbit the scene. The browser uses a compact color approximation. Download `orbit.mp4` for the rendered video, or `latest.npz` for the full model with view-dependent color. The views ZIP contains the synchronized videos and camera data.

[API examples](../../backend/internal/api/docs/api.md) · [Upstream](https://github.com/ant-research/4DAnyone) · [Model licenses](https://huggingface.co/AntResearch/4DAnyone/blob/main/LICENSE.md)

## Install on the test host

Review the component licenses before use. GVHMR is for research and non-profit use. The Turbo adapter has a CC BY-NC-SA license. The code license does not cover all weights.

```sh
cd ~/lab-systems
mountpoint -q /srv/ssd || exit 1
d=/srv/ssd/lab/fdanyone
workers/fdanyone/download.sh "$d"
deploy/build-worker.sh fdanyone
```

For view generation, register at [SMPL-X](https://smpl-x.is.tue.mpg.de/) and review its separate license. Download `models_smplx_v1_1.zip` from that site. From the extracted archive, install the neutral model on the host:

```sh
install -Dm600 models/smplx/SMPLX_NEUTRAL.npz "$d/body_models/smplx/SMPLX_NEUTRAL.npz"
```

Do not add this file to Git or the image. Lab mounts the model directory read-only. Restart `labd` when the queue is idle to refresh availability. Reconstruction does not need SMPL-X but requires a Lab views result.
