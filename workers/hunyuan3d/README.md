# Hunyuan3D 2.1

Use one image of a complete object with an uncluttered background. A three-quarter view shows more of the object. The model estimates surfaces that are not visible. Check the mesh before printing or rigging it.

- `hunyuan3d.shape` creates an untextured GLB from `image`.
- `hunyuan3d.textured` runs Shape and then Paint. It releases the shape model before it loads Paint to fit the 24 GB GPU.
- `hunyuan3d.retexture` paints a `mesh` (standalone GLB) from `image`. Keep the original if you need its UV layout or materials.

Use a Library image or a previous image job, for example `"inputs":{"image":[{"job":123,"output":0}]}`. Text input goes to an image model first. Do not send a text prompt to Shape or Paint. See `/api/kinds` for parameters.

## Install on the test host

Read the [Tencent Community License](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) first. It excludes the EU, UK and South Korea. The model download includes the license and notices. DINOv2, Real-ESRGAN and U²-Net have their own licenses.

```sh
cd ~/lab-systems
workers/hunyuan3d/download.sh /srv/ssd/lab/hunyuan3d
deploy/build-worker.sh speech
deploy/build-worker.sh hunyuan3d
```

The image uses the Lab PyTorch base and compiles the rasterizer for the RTX 4090 (SM 8.9). The worker reads weights from `/models`. Do not mount the model directory writable. Follow the main install instructions to update the worker list and `labd`.
