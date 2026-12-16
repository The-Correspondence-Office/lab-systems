#!/bin/sh
set -eu

dest=${1:?Usage: download.sh DESTINATION}
uvx --from huggingface_hub hf download microsoft/VibeVoice-1.5B \
    config.json preprocessor_config.json model.safetensors.index.json \
    model-00001-of-00003.safetensors model-00002-of-00003.safetensors \
    model-00003-of-00003.safetensors \
    --revision c00898d257e6b46004e3e2866a47534085fb685a --local-dir "$dest"
uvx --from huggingface_hub hf download Qwen/Qwen2.5-1.5B \
    tokenizer.json tokenizer_config.json merges.txt vocab.json \
    --revision 8faed761d45a263340a0528343f099c05c9a4323 --local-dir "$dest/qwen"
