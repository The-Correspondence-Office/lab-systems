# VibeVoice 1.5B and 7B

From the repository root, with `localhost/lab-worker-speech:latest` available:

```sh
workers/vibevoice/download.sh ./models/vibevoice
deploy/build-worker.sh vibevoice
```

Mount `./models/vibevoice` read-only at `/models`. The download includes the
Microsoft checkpoint and the Qwen tokenizer. The image includes the Alice
sample from [VibeVoice](https://github.com/vibevoice-community/VibeVoice).
Inference needs no network access.

```json
{"prompt":"The last train leaves at midnight. We still have time for coffee.","format":"wav","seed":42}
```

Use plain text for one speaker. For dialogue prefix each line with `Speaker 1:` to `Speaker 4:`. Select a preset for each speaker or attach reference recordings in speaker order. Each clip can be up to 30 seconds.

For 7B, run `workers/vibevoice7b/download.sh ./models/vibevoice7b` then `deploy/build-worker.sh vibevoice7b`. Both sizes use the same adapter.
