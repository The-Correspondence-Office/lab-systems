#!/usr/bin/env bash
# Build a worker image: deploy/build-worker.sh <name>  ->  localhost/lab-worker-<name>:latest
# The build context is workers/, so every image can copy the SDK.
set -euo pipefail
name="${1:?usage: build-worker.sh <name>}"
root="$(cd "$(dirname "$0")/.." && pwd)"
build_args=()
file=Containerfile
if [ "$name" = rigging ] && [ "${UNIRIG:-0}" != 1 ]; then file=Containerfile.cpu; fi
if [ "$name" = krea-train ] && [ -n "${KREA_TRAIN_RUNTIME:-}" ]; then
  # Krea reuses a promoted frozen runtime, never re-resolves MOSS dependencies.
  build_args+=(--build-arg "TRAIN_RUNTIME=$KREA_TRAIN_RUNTIME")
elif [[ "$name" == *-train && "$name" != moss-train ]]; then
  # Use the local MOSS build by digest, not a tag that can change during the build.
  base=localhost/lab-worker-moss-train
  digest=$("$root/deploy/lab-podman" image inspect --format '{{.Digest}}' "$base:latest")
  [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]] || { echo 'Missing MOSS runtime digest' >&2; exit 1; }
  build_args+=(--pull=never --build-arg "TRAIN_RUNTIME=$base@$digest")
elif [ "$name" = moss-train ] && [ -n "${MOSS_TRAIN_BASE:-}" ]; then
  # Promote a separately tested trainer base by digest, without upgrading Comfy.
  build_args+=(--build-arg "TRAIN_BASE=$MOSS_TRAIN_BASE")
fi
"$root/deploy/lab-podman" build "${build_args[@]}" -t "localhost/lab-worker-$name:latest" -f "$root/workers/$name/$file" "$root/workers"
