#!/bin/sh
set -eu
d=${1:?destination directory required}
mkdir -p "$d"
export HF_HOME="$d/.hf" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
uvx --from huggingface_hub hf download tencent/Hunyuan3D-2.1 --revision 0b94677654c57bb9a6b6845cd7b704ccf551d327 hunyuan3d-dit-v2-1/config.yaml hunyuan3d-dit-v2-1/model.fp16.ckpt 'hunyuan3d-paintpbr-v2-1/*' LICENSE Notice.txt --local-dir "$d"
uvx --from huggingface_hub hf download facebook/dinov2-giant config.json preprocessor_config.json model.safetensors --revision 611a9d42f2335e0f921f1e313ad3c1b7178d206d --local-dir "$d/dinov2-giant"
fetch() {
  curl -fsSL --retry 3 "$1" -o "$d/$2.part"
  printf '%s  %s\n' "$3" "$d/$2.part" | sha256sum -c -
  mv "$d/$2.part" "$d/$2"
}
fetch https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth RealESRGAN_x4plus.pth 4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1
fetch https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx u2net.onnx 8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491
