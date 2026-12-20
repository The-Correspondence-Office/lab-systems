#!/bin/sh
set -eu

dest=${1:?Usage: download.sh DESTINATION}
mkdir -p "$dest"
tmp=$(mktemp "$dest/.deformer.XXXXXX")
trap 'rm -f "$tmp"' EXIT
curl -fL --retry 3 https://huggingface.co/facebook/DeFormer/resolve/main/deformer_m.pt -o "$tmp"
chmod 644 "$tmp"
mv "$tmp" "$dest/deformer_m.pt"
