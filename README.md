# runpod-workers

Consolidated RunPod serverless ComfyUI workers. One shared base image (CUDA
12.8.1 + PyTorch cu128 + ComfyUI + the universal handler) plus a small
declarative `model.yaml` per model.

## Adding a new model

```bash
mkdir models/my-new-thing
$EDITOR models/my-new-thing/model.yaml
```

There is no per-model Dockerfile — `build.sh` generates one automatically from
`model.yaml` at build time (one image layer per downloaded weight; see
[Building images](#building-images)).

Minimum viable `model.yaml`:

```yaml
name: my-new-thing
output:
  type: image          # or video / audio / image+audio / image+video / image+video+gifs
```

Add `custom_nodes:`, `post_install:`, `extra_model_paths_additions:`, `env:`
as needed. See `schema/model.schema.json` for the full contract.

## Building images

Builds run on a Hetzner Cloud server that `./tools/remote-build.sh <target>`
creates for the build and that deletes itself afterwards (see
[Build server](#build-server-on-demand)). **No CI does Docker builds.** Only
schema validation runs in GitHub Actions on PRs.

`build.sh` is the script that server runs. It also works by hand on any Docker
host via `curl | bash`; it clones the repo itself, so the host needs no checkout:

```bash
export DOCKERHUB_USERNAME=jmendapara
export DOCKERHUB_TOKEN=...
curl -fsSL https://raw.githubusercontent.com/Jmendapara/runpod-workers/main/build.sh | MODEL=wan-animate bash
```

**Important:** env vars before `curl` only apply to `curl`, not the piped `bash`. Put `MODEL=...` directly before `bash`, or `export MODEL=...` first. `DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` must be `export`ed so they cross the pipe.

`MODEL` values:

- `base` — build & push the shared base image
- `<model-name>` — build & push one model image
- `all` — build base, then every model

Tag format pushed: `jmendapara/<model>-runpod-worker:YYYY-MM-DD-HHMM-<shortsha>`
(immutable; never `:latest`).

Model builds auto-discover the most recent base image tag from Docker Hub.
Override with `BASE_TAG=YYYY-MM-DD-HHMM-<sha>`.

### Sharded builds (automatic, all models)

`build.sh` generates each model's Dockerfile on the fly from its `model.yaml`,
baking **every `model_downloads` entry in its own `RUN`/layer**. No single
layer holds more than one weight file, so each pushed blob stays inside Docker
Hub's upload-session / BuildKit lease window no matter how large the model is.
This is what prevents `blob upload invalid - upload state expired` /
`lease does not exist` on big images — and it applies to every model, current
and future, with nothing to maintain per model. Shard count = number of
downloads (capped at 50 layers; beyond that they round-robin).

## Build server (on demand)

There is no always-on build box. `./tools/remote-build.sh <target>` creates a
Hetzner Cloud server, builds and pushes on it, and the server deletes itself.

- **Setup, once:** `cp .env.example .env && chmod 600 .env`, then fill in
  `HCLOUD_TOKEN` (Hetzner Console → project → Security → API tokens, read and
  write) and the Docker Hub, Hugging Face and Civitai tokens. A git worktree
  without its own `.env` uses the main checkout's.
- **Cost:** Hetzner bills every started hour in full and keeps billing a
  powered-off server, so the server is deleted, not stopped. It deletes itself
  once nothing uses it at minute 50 of an hour counted from its creation; a
  build started before then reuses it. In use means a build, a command over
  `ssh`, a `hold`, or a `docker` or `crane` command left running in the
  background. Default type: `cpx52` (12 vCPU, 24 GB,
  480 GB disk).
- **Login:** every server gets a key made for this (`~/.ssh/rpw_build_ed25519`),
  no root password and no password logins. Its SSH host key is generated on
  your machine, so the first connection is already verified.
- **Commands:** `status`, `logs` and `stop` work as before. `ssh` opens a shell
  and creates a server if there is none. `hold 3` keeps the server three more
  hours for manual work. `destroy` deletes it now.
- **Logs:** the log of a build you watch is also saved under
  `~/.runpod-workers-remote/logs/`, because the server's copy goes with it.
- **Limits:** a server older than `HCLOUD_MAX_HOURS` (default 24) is deleted
  even mid-build. A server that cannot reach the API to delete itself powers
  off, and the next `remote-build.sh` run deletes it.
- **Fixed machine:** `--host <ip>` builds on a machine you name instead.

## Updating ComfyUI

```bash
curl -fsSL .../build.sh | COMFYUI_VERSION=0.4.5 MODEL=base bash    # rebuild base
curl -fsSL .../build.sh | MODEL=all bash                           # rebuild all models on new base
```

## Validating a `model.yaml` locally

```bash
pip install PyYAML jsonschema
python tools/validate_yaml.py models/*/model.yaml
```

## Smoke testing against a RunPod endpoint

```bash
export RUNPOD_API_KEY=...
python tests/run_smoke.py wan-animate <endpoint-id>
```

Smoke inputs live at `tests/smoke/<model>.json` — replace the placeholder
workflow with a known-good ComfyUI workflow JSON for each model before use.

## Trainers (not ComfyUI workers)

`trainers/<name>/` holds workers with their own `Dockerfile` instead of a `model.yaml` —
currently `lora-trainer` (ostris/ai-toolkit LoRA training for OpenSourceGen's Train tab, see
`trainers/lora-trainer/README.md`). Build them the same way: `./tools/remote-build.sh lora-trainer`
or `MODEL=lora-trainer bash build.sh` (repo-root context, no shared base image).

## Picking the GPU pool(s) for a new model — cheapest per JOB, measured

Rule (Nov 2026): every new endpoint lists **every pool the model fits in, cheapest-per-job
first**, with the dearer pools kept as capacity fallbacks. `gpuTypeIds` order is the RunPod
scheduler's preference and billing follows the GPU actually used, so this is a free lever.
$/h is misleading: A6000/A40 ($1.22/h) run Qwen 2.1 twice as slow as a 4090 ($1.34/h) and end
up the most expensive pool per image; RTX PRO 6000 ($3.49/h) beats H100 ($5.39/h) per job on
every video model tested (MiniMax −58 %, 10eros −55 %, LTX −27 %, Hunyuan −19 %).

```bash
export RUNPOD_API_KEY=...
# clone an existing endpoint's template onto one temp endpoint per pool, run N jobs each, delete them
python tests/gpu_pool_bench.py --from-endpoint <endpoint-id> --payload tests/smoke/<model>.json \
    --pools 4090,5090,ada48,amp48,pro6000 --n 6 --override KSampler.steps=25
# or compare endpoints that already exist
python tests/gpu_pool_bench.py --endpoints h100=<id>,pro6000=<id> --payload tests/smoke/<model>.json
python tests/gpu_pool_bench.py --list-pools      # pool names, VRAM, $/h (re-check prices; --rate pool=x)
```

The summary prints $/job per pool and a ready-to-paste `gpuTypeIds` array. Before listing a
small-VRAM pool first, also run the heaviest shape prod allows on it (max resolution, edit /
reference-image workflow, LoRAs) — an OOM there demotes that pool. Results and the method are
written up in `opensourcegen/docs/gpu-infra-cost-plan.md`.

## Layout

```
base/                       Shared image: handler.py, lib/, runtime/, scripts/, Dockerfile
models/<name>/
  model.yaml                The declarative config that drives the build + handler
                            (build.sh generates the Dockerfile from it — none on disk)
  patches/                  Optional per-model build-time patches
schema/model.schema.json    JSON Schema for model.yaml (single source of truth)
tools/validate_yaml.py      Lint runner (also the CI check)
tools/remote-build.sh       Build on an on-demand Hetzner server from your laptop
tools/hcloud_ondemand.py    Hetzner Cloud API calls for remote-build.sh
tests/                      Smoke tests + trainer unit tests
trainers/<name>/            Non-ComfyUI workers with their own Dockerfile (lora-trainer, trellis2-4b)
build.sh                    The one entrypoint, curl|bash-friendly
```

## Runtime env vars (set on the RunPod endpoint)

R2 upload (optional — unset for base64 responses):
- `BUCKET_ENDPOINT_URL`
- `BUCKET_ACCESS_KEY_ID`
- `BUCKET_SECRET_ACCESS_KEY`
- `R2_BUCKET_NAME`
- `R2_INPUT_BUCKET_NAME` (optional; defaults to `R2_BUCKET_NAME`)

Worker tuning:
- `REFRESH_WORKER=true` to recycle the worker after each job
- `NETWORK_VOLUME_DEBUG=true` (default) for `/runpod-volume` diagnostics
- `COMFY_LOG_LEVEL=DEBUG` (default), `COMFY_RESTART_DELAY=5`, `COMFY_MAX_RAPID_RESTARTS=5`
- `WEBSOCKET_RECONNECT_ATTEMPTS=5`, `WEBSOCKET_RECONNECT_DELAY_S=3`
- `WEBSOCKET_TRACE=true` to enable websocket-client trace logging
