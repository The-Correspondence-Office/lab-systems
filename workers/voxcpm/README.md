# VoxCPM2

[OpenBMB VoxCPM 2.0.3](https://github.com/OpenBMB/VoxCPM/tree/2.0.3) produces mono speech at 48 kHz. From the repository root, with `localhost/lab-worker-speech:latest` available:

```sh
workers/voxcpm/download.sh ./models/voxcpm
deploy/build-worker.sh voxcpm
```

Mount `./models/voxcpm` read-only at `/models`. The worker loads the pinned checkpoint offline without the optional denoiser or text normalizer.

## Synthesis modes

Put only the new words to speak in `prompt` (up to 500 characters). Each example is a `params` object. Attach at most one clean clip of up to 30 seconds as `inputs.reference`.

| Mode | Clip | Example |
| --- | --- | --- |
| Plain speech | No | `{"prompt":"The last ferry leaves at sunset."}` |
| Voice design | No | `{"prompt":"The last ferry leaves at sunset.","instruction":"warm, unhurried narrator","format":"wav","seed":42}` |
| Voice cloning | Yes | `{"prompt":"Welcome aboard."}` |
| Directed cloning | Yes | `{"prompt":"Welcome aboard.","instruction":"quietly, with relief"}` |
| Continuation with voice cloning (default with transcript) | Yes | `{"prompt":"Welcome aboard.","reference_text":"The ferry is ready."}` |
| Continuation only | Yes | `{"prompt":"Welcome aboard.","reference_text":"The ferry is ready.","continuation_only":true}` |

Write `instruction` without parentheses. For continuation, replace it with `reference_text`, the exact words in the clip. By default the model uses that clip both as the start of the recording and as a separate voice reference for closer similarity. `continuation_only` removes the separate reference. The output contains only the new speech.

## Advanced controls

- `cfg_value` controls guidance strength (default 2, range 0.1–10). `inference_timesteps` controls sampling work per audio token (default 10, range 1–100). The VoxCPM CLI suggests 1–3 and 4–30, respectively.
- `min_len` (default 2) delays early stopping. `max_len` (default 4096) caps generated audio tokens, not seconds. Set the minimum no higher than the maximum.
- `retry_badcase` defaults to true. The model tries again when the audio-to-text token ratio reaches `retry_badcase_ratio_threshold` (default 6). `retry_badcase_max_times` includes the first attempt (default 3). Even with retries off, VoxCPM 2.0.3 caps generation at the smaller of `max_len` and `floor(text tokens × ratio threshold + 10)`.

The worker returns one file. For separate clips, use `inputs.reference` for the voice and `inputs.continuation` for the preceding recording. Supply its transcript in `reference_text`. Streaming is not available. The pinned generation API has no separate speed, pitch, language or temperature settings. Describe pace and pitch in `instruction` for design or directed cloning.
