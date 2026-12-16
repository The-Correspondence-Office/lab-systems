# Qwen3-TTS 12Hz 1.7B

Build with `deploy/build-worker.sh qwen3tts` after building speech. Inference runs offline.

Download weights separately on the host. Skip this step for existing snapshots.

```sh
workers/qwen3tts/download.sh /path/to/qwen3tts
```

Mount that directory read-only at `/models`. Each subdirectory (`CustomVoice`,
`VoiceDesign`, `Base`) holds the full `Qwen/Qwen3-TTS-12Hz-1.7B-<mode>` snapshot,
including `speech_tokenizer/`. Missing files disable only that task. Use a CUDA
GPU with BF16 support. Switching tasks releases the previous model before loading
the next one.

## Speech jobs

- `qwen3tts.custom` (CustomVoice): choose a speaker and optionally direct delivery.
  `{"prompt":"The train is here!","speaker":"Ryan","instruction":"Sound excited."}`
- `qwen3tts.design` (VoiceDesign): describe the voice in `instruction`.
  `{"prompt":"Once upon a time...","instruction":"A warm, low voice with a slow pace."}`
- `qwen3tts.clone` (Base): attach one `reference` audio clip of up to 30 seconds.
  `{"prompt":"Welcome back.","reference_text":"This is the recorded sentence."}`
  Use the exact transcript for in-context cloning. Omit it to use only the speaker embedding.

`language` defaults to `Auto`. Use `temperature`, `top_k` and `top_p` to adjust
sampling, `repetition_penalty` to discourage repeats and `max_new_tokens` to
limit length (about 12 tokens per second). Set `seed` to repeat a run. `format`
is `mp3` by default or `wav`. Both use the model's sample rate.

Run unit tests without a GPU, model files or inference packages:

```sh
PYTHONPATH=workers/sdk:workers/speech python -m unittest discover -s workers/qwen3tts
```
