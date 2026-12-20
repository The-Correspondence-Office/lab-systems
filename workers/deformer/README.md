# DeFormer-M · separate stems

Meta's [DeFormer code](https://github.com/facebookresearch/DeFormer) and [weights](https://huggingface.co/facebook/DeFormer) use [CC BY-NC 4.0](https://github.com/facebookresearch/DeFormer/blob/main/LICENSE). Use them only for noncommercial work.

Include `deformer` in the [Linux setup](../../docs/setup.md) worker list. Download the checkpoint (610 MB) from the repository root:

```sh
workers/deformer/download.sh "$SSD/lab/deformer"
```

The worker loads `/models/deformer_m.pt` on the first job. It runs offline on CUDA. FFmpeg reads the first audio track from an audio or video file up to 20 minutes long. The worker keeps all 12 stems in host memory during separation. A 20-minute track needs more than 10 GB of host RAM, even for one stem. Allow about 5 GB of disk space for 20 minutes of 44.1 kHz stereo float WAV output.

## POST /api/jobs

```json
{"kind":"deformer.separate","params":{"stem":"ac_guitar"},"inputs":{"source":[{"item":123}]}}
```

Replace `123` with the source item ID. This returns `ac_guitar.wav` and `no_ac_guitar.wav` (the sum of the other 11 stems). The default is `vocals`. Select `all` to get all 12 files.

To test with FFmpeg and the worker's Python dependencies, run `(cd workers/deformer && PYTHONPATH=../sdk python -m unittest)`. The tests use the upstream separator on CPU with a substitute model.
