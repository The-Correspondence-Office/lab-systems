# Demucs · separate stems

`demucs.separate` takes one audio or video item in `source`. FFmpeg reads the first audio track (up to 20 minutes). HTDemucs splits it on the GPU. The worker writes 44.1 kHz stereo float WAV files.

## Setup

From the repository root, build the speech base first if it is missing:

```sh
deploy/build-worker.sh speech
workers/demucs/download.sh /srv/lab/demucs
deploy/build-worker.sh demucs
```

Mount `/srv/lab/demucs` read-only at `/models`. Give the container a CUDA GPU and the shared work directory at `/lab/work`. The worker loads the local checkpoint on the first job and keeps it in memory. It needs no network access.

## POST /api/jobs

```json
{
  "kind": "demucs.separate",
  "params": {"stem": "vocals"},
  "inputs": {"source": [{"item": 123}]}
}
```

Replace `123` with the source item ID. Choose `vocals` (default), `drums`, `bass`, or `other` to get the selected stem first and the sum of the remaining stems second, for example `vocals.wav` and `no_vocals.wav`. Use `"stem": "all"` for four separate files.

## Tests

With FFmpeg, Demucs, PyTorch, NumPy and SoundFile installed, run from the repository root:

```sh
(cd workers/demucs && PYTHONPATH=../sdk python -m unittest test_demucs_worker)
```

The tests use real audio conversion and substitute the model output. They need no GPU or checkpoint.
