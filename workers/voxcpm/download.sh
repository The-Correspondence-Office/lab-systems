#!/bin/sh
set -eu
exec uvx --from huggingface_hub hf download openbmb/VoxCPM2 \
    config.json model.safetensors audiovae.pth \
    tokenizer.json tokenizer_config.json special_tokens_map.json \
    --revision 7936080b41163874f38610f46f438e2c0757f9fd --local-dir "${1:?destination directory required}"
