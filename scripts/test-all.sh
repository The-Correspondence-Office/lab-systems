#!/usr/bin/env bash
# Run every test suite in the repository. Exit code is non-zero if any suite fails.
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
status=0
run() { echo "== $1"; (cd "$root/$2" && shift 2 && "$@") || status=1; }

run "backend" backend go test ./...
run "worker sdk" workers/sdk python3 -m unittest test_labworker
run "mock worker" workers/mock env PYTHONPATH=../sdk python3 -m unittest test_mock_worker
run "comfy helper" workers/comfy env PYTHONPATH=.:../sdk python3 -m unittest test_labcomfy test_progress test_managed test_tile_generation
run "qwen worker" workers/qwen env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_qwen_workflow test_qwen_worker test_tileable
run "Tatami worker" workers/tatami env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_tatami_worker
run "texture worker" workers/texture env PYTHONPATH=.:../sdk python3 -m unittest test_texture
run "h3 worker" workers/h3 env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_h3_workflow test_h3_worker
run "krea worker" workers/krea env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_krea_worker
run "moss worker" workers/moss env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_moss_worker
run "Z-Image worker" workers/zimage env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_zimage_worker
run "FLUX 3 worker" workers/flux3 env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_flux3_worker
run "H3 Image worker" workers/h3image env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_h3image_worker
run "SAM 3 worker" workers/sam3 env PYTHONPATH=.:../sdk:../comfy python3 -m unittest test_sam3_workflow test_sam3_worker
run "moss trainer (CPU)" workers/moss-train env PYTHONPATH=.:../sdk python3 -m unittest discover
run "krea trainer (CPU)" workers/krea-train env PYTHONPATH=.:../moss-train:../sdk python3 -m unittest discover
run "qwen trainer (CPU)" workers/qwen-train env PYTHONPATH=.:../moss-train:../sdk python3 -m unittest discover
run "zimage trainer (CPU)" workers/zimage-train env PYTHONPATH=.:../moss-train:../sdk python3 -m unittest discover
run "flux3 trainer (CPU)" workers/flux3-train env PYTHONPATH=.:../moss-train:../sdk python3 -m unittest discover
run "Linux setup" deploy python3 -m unittest test_setup
run "krea asset provisioning" deploy python3 provision-krea2-test.py
# The test container mounts the Mac checkout: its node_modules holds macOS builds, so it skips these.
if [ -z "${LAB_SKIP_FRONTEND:-}" ] && [ -d "$root/frontend/node_modules" ]; then
  run "frontend" frontend npm test --silent
  run "frontend types" frontend npm run check --silent
fi
exit $status
