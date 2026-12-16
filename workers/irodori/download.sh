#!/bin/sh
set -eu
dest=${1:?usage: download.sh DESTINATION}
uvx --from huggingface_hub hf download Aratako/Irodori-TTS-v5-Small \
    model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
    --revision 4d96f8a7c51ae62c70b89ee34b735e521eb074c6 --local-dir "$dest"
uvx --from huggingface_hub hf download Aratako/Semantic-DACVAE-Japanese-32dim \
    weights.pth --revision 47376ee24834d7a05a48ebabfe3cde29b3c5e214 --local-dir "$dest"
