#!/bin/sh
set -eu
dest=${1:?destination directory required}
export HF_HOME="$dest/.hf" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=300
fetch() {
    uvx --from huggingface_hub==0.36.0 hf download "$@"
}
fetch hkchengrex/MMAudio weights/mmaudio_large_44k_v2.pth ext_weights/v1-44.pth \
    ext_weights/synchformer_state_dict.pth --revision eb13a1a98fdbec91753775c57b074ccdfc60587c --local-dir "$dest"
fetch apple/DFN5B-CLIP-ViT-H-14-384 open_clip_config.json open_clip_pytorch_model.bin \
    --revision 01b771ed0d1395ca5ffdd279897d665ebe00dfd2 --local-dir "$dest/clip"
fetch nvidia/bigvgan_v2_44khz_128band_512x config.json bigvgan_generator.pt \
    --revision 95a9d1dcb12906c03edd938d77b9333d6ded7dfb --local-dir "$dest/bigvgan"
