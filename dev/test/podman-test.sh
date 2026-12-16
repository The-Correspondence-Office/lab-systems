#!/usr/bin/env bash
# Run every test suite in a Linux container: dev/test/podman-test.sh
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
podman build -q -t lab-systems-tests "$root/dev/test" >/dev/null
# Python bytecode stays inside the container; the checkout is mounted read-only.
exec podman run --rm -e PYTHONDONTWRITEBYTECODE=1 -v "$root:/src:ro" lab-systems-tests "$@"
