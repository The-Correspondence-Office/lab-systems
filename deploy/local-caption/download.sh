#!/bin/sh
set -eu
umask 077
ssd=/srv/ssd
mountpoint -q "$ssd" || { echo 'Lab SSD is not mounted' >&2; exit 1; }
dir=$ssd/lab/local-caption
mkdir -p "$dir"
cd "$dir"
base=https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main

valid() {
    [ -f "$1" ] && [ "$(wc -c < "$1")" -eq "$2" ] && [ "$(head -c 4 "$1")" = GGUF ]
}

fetch() {
    if valid "$1" "$2"; then return; fi
    tmp=$(mktemp "./$1.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl -q --proto '=https' --fail --location --retry 3 --output "$tmp" "$base/$1"
    valid "$tmp" "$2" || { echo "Unexpected GGUF header or size: $1" >&2; exit 1; }
    mv -f "$tmp" "$1"
    trap - EXIT
}

fetch Qwen3VL-2B-Instruct-Q4_K_M.gguf 1107409952
fetch mmproj-Qwen3VL-2B-Instruct-F16.gguf 819394848
