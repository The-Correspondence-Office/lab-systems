#!/bin/sh
set -eu
root=${1:?destination directory required}
mkdir -p "$root/whisper" "$root/vae"
fetch() {
    curl -fLsS --retry 3 "$1" -o "$root/$2.part"
    mv "$root/$2.part" "$root/$2"
}
zoo=opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet
fetch "https://media.githubusercontent.com/media/$zoo/face_detection_yunet_2023mar.onnx" yunet.onnx
fetch "https://raw.githubusercontent.com/$zoo/LICENSE" LICENSE.yunet
muse=https://huggingface.co/TMElyralab/MuseTalk/resolve/b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975
fetch "$muse/LICENSE.txt" LICENSE.txt
fetch "$muse/NOTICE" NOTICE
fetch "$muse/musetalkV15/musetalk.json" musetalk.json
fetch "$muse/musetalkV15/unet.pth" unet.pth
for file in config.json diffusion_pytorch_model.safetensors; do
    fetch "https://huggingface.co/stabilityai/sd-vae-ft-mse/resolve/31f26fdeee1355a5c34592e401dd41e45d25a493/$file" "vae/$file"
done
for file in config.json preprocessor_config.json model.safetensors; do
    fetch "https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/$file" "whisper/$file"
done
