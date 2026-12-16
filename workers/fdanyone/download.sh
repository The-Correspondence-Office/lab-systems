#!/bin/sh
set -eu
d=${1:?destination directory required}
mkdir -p "$d"
export HF_HOME="$d/.hf" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=300
uvx --from huggingface_hub hf download AntResearch/4DAnyone --revision 4c80e87b805a5f8461cf339cdbe2fb4249e585aa '4danyone/*' 'gvhmr/*' 'perceptual/*' 'licenses/*' LICENSE.md --local-dir "$d"
uvx --from huggingface_hub hf download ZhengPeng7/BiRefNet --revision e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4 BiRefNet_config.py birefnet.py config.json model.safetensors --local-dir "$d/birefnet"
