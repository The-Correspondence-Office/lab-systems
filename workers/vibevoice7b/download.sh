#!/bin/sh
set -eu
dest=${1:?Usage: download.sh DESTINATION}
uvx --from huggingface_hub hf download vibevoice/VibeVoice-7B \
    --include '*.safetensors' --include '*.json' \
    --revision 505114ae6ad17be74df98e6939707434ec49c187 --local-dir "$dest"
uvx --from huggingface_hub hf download Qwen/Qwen2.5-7B \
    tokenizer.json tokenizer_config.json merges.txt vocab.json \
    --revision d149729398750b98c0af14eb82c78cfe92750796 --local-dir "$dest/qwen"
