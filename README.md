# Lab Systems

Run a local media studio on one Linux GPU. Lab has a browser UI and an HTTP API. Each account has a private library. The GPU queue is shared.

- `backend/`: the Go server, SQLite database, job queue and worker control.
- `frontend/`: the Svelte app embedded in the server.
- `workers/`: rootless Podman workers for images, speech, music, video, 3D and LoRA training. Install only the ones you need.

## Start here

Read [Linux setup and updates](docs/setup.md). An agent can follow the same guide. The suggested first configuration is Meshwork (CPU, no weights) plus Qwen3-TTS (GPU). Image and training workers build their base images locally. This is not a complete model bundle.

The default address is `http://127.0.0.1:7861`. Create the first admin locally. After login see `/api/docs` and `/api/openapi.json`. For scripts, create an API key in Settings. Keep keys out of source files and logs.

## Development

Run `(cd frontend && npm ci)` before `scripts/test-all.sh` for the project tests. For development without a GPU, install ffmpeg and run in separate terminals from this directory:

Account creation prints a password. Run it privately.

```sh
lab_dev=$(mktemp -d)
(cd backend && go run ./cmd/labd -data "$lab_dev" user add developer admin)
(cd backend && go run ./cmd/labd -data "$lab_dev" -workers ../deploy/workers.dev.toml)
# Second terminal
(cd frontend && npm ci && npm run dev)
```

## Sharing

From a reviewed Git checkout, `scripts/share-source.sh` creates `lab-source.tar.gz` from selected committed source paths, not the working directory or Git history. Inspect the archive before sharing. Keep private deployment notes in ignored `ops/` or outside the repository. Do not copy a live data directory, home directory or `.git` into a release.

## License

The original Lab Systems code is in the public domain under [the Unlicense](LICENSE).

Third-party code, documentation, dependencies and separately downloaded model weights keep their own licenses. See the [third-party notices](backend/internal/enhancer/rules/NOTICE) and the individual worker guides.
