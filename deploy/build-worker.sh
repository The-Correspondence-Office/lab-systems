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
  # The SSD copy of the frozen runtime has a new digest after export/import.
  runtime=localhost/lab-training-runtime@sha256:ec18c550e4f9552694b2adceb71dfda198977339ebdc2bdeba5ca2c42ddbff08
  if "$root/deploy/lab-podman" image exists "$runtime"; then
    build_args+=(--build-arg "TRAIN_RUNTIME=$runtime")
  fi
elif [ "$name" = moss-train ] && [ -n "${MOSS_TRAIN_BASE:-}" ]; then
  # Promote a separately tested trainer base by digest, without upgrading Comfy.
  build_args+=(--build-arg "TRAIN_BASE=$MOSS_TRAIN_BASE")
fi
"$root/deploy/lab-podman" build "${build_args[@]}" -t "localhost/lab-worker-$name:latest" -f "$root/workers/$name/$file" "$root/workers"
