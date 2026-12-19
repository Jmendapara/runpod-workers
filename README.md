# runpod-workers

Consolidated RunPod serverless ComfyUI workers. One shared base image (CUDA
13.0.3 + PyTorch cu130 + ComfyUI + the universal handler) plus a small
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

## Building remotely from your laptop

`tools/remote-build.sh` handles the build server for you: it creates one (see
[Build server](#build-server-on-demand) below), ships this checkout's `build.sh`
over, launches it **detached** (it survives Ctrl-C, laptop sleep and dropped
Wi-Fi) and streams the log live. You never open the Hetzner console or an SSH
session by hand.

One-time setup:

```bash
cp .env.example .env && chmod 600 .env
$EDITOR .env        # HCLOUD_TOKEN, DOCKERHUB_TOKEN, HF/Civitai tokens
```

`.env` is gitignored — never commit it. Then:

```bash
./tools/remote-build.sh                   # pick a target from a menu
./tools/remote-build.sh wan-animate       # build + push one model
./tools/remote-build.sh base              # rebuild the shared base image
./tools/remote-build.sh all               # base, then every model
```

While a build runs:

- **Ctrl-C only stops watching**; the build keeps going on the box.
- `./tools/remote-build.sh logs` reattaches to the live log (auto-reconnects on drops).
- `./tools/remote-build.sh status` shows what is running, for how long, and disk free.
- `./tools/remote-build.sh stop` cancels the running build (`--force` to SIGKILL).

Useful flags: `--branch <b>` (default: your current local branch, which must
be pushed), `--no-push`, `--base-tag <t>`, `--dry-run` (exercises the whole
pipeline without building anything), `-y` (skip the confirmation). `--help`
lists the rest.

Secrets travel over the SSH channel into a 0600 tmpfs file that the remote
wrapper sources and deletes before the build starts — never in argv, shell
history or on disk. The box logs out of Docker Hub when the build ends.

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
curl -fsSL .../build.sh | COMFYUI_VERSION=latest MODEL=base bash   # rebuild base (CUDA 13.0.3 / torch cu130)
curl -fsSL .../build.sh | MODEL=all bash                           # rebuild all models on new base
```

`COMFYUI_VERSION` takes `latest` (newest stable release) or `nightly` (master
HEAD) — comfy-cli does not accept a commit SHA.

The base's CUDA/torch stack defaults live in `base/Dockerfile` (currently
`nvidia/cuda:13.0.3-cudnn-runtime-ubuntu24.04` + `--cuda-version 13.0` +
`https://download.pytorch.org/whl/cu130`). CUDA >= 13 is required for ComfyUI's
comfy-kitchen CUDA kernels (int8_convrot / nvfp4 weights, e.g. minimax-h3); on
cu128 those run on a slow dequant fallback. To roll a base back to cu128 without
editing the Dockerfile:

```bash
curl -fsSL .../build.sh | CUDA_BASE_IMAGE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 \
  CUDA_VERSION_FOR_COMFY=12.8 PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  MODEL=base bash
```

### Base image compatibility

| Model | Base | Notes |
|---|---|---|
| `qwen-image-2-1` | cu130 base `2026-09-22-0516-9e98cc5` or later | Needs ComfyUI >= 0.37.0 (`TextEncodeQwenImage21` / `QwenImage21Cache`, released 2026-09-21). int8_convrot weights need CUDA 13 for the comfy-kitchen kernels; on cu128 they hit the slow dequant fallback |
| `minimax-h3` | cu130 base built from a Dockerfile that installs `gcc` + `libc6-dev` (2026-09-22 or later) | Needs ComfyUI >= 0.30.0. Triton JIT-compiles kernel launchers at runtime; without a C compiler the MiniMax node fails with "Failed to find C compiler" |
| `scail-2` | **pin `BASE_TAG=2026-07-07-1526-510c57c`** until validated on cu130 | `extra_pip: cupy-cuda12x` → needs `cupy-cuda13x` on a cu130 base |
| `wan-animate` | **pin `BASE_TAG=2026-07-07-1526-510c57c`** until validated on cu130 | `onnxruntime-gpu` is pinned for CUDA 12.8 (commit 17d0400); needs a CUDA 13 build |
| `ltx-2.3` | **pin `BASE_TAG=2026-07-07-1526-510c57c`** until validated on cu130 | `pip_extras: sageattention` untested against torch cu130 |
| everything else | untested on cu130 — pin the old tag until rebuilt + smoke-tested | |

Model builds auto-discover the *newest* base tag, so any model rebuilt without
`BASE_TAG=` lands on the cu130 base. Already-deployed endpoint images are not
affected until you rebuild them.

## Validating a `model.yaml` locally

```bash
pip install PyYAML jsonschema
python tools/validate_yaml.py models/*/model.yaml
```

## Smoke testing against a RunPod endpoint

```bash
export RUNPOD_API_KEY=...
python tests/run_smoke.py wan-animate <endpoint-id>
python tests/run_smoke.py minimax-h3 <endpoint-id>   # ~5 s 768x768 clip with audio
```

Smoke inputs live at `tests/smoke/<model>.json` — replace the placeholder
workflow with a known-good ComfyUI workflow JSON for each model before use.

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
.env.example                Template for the gitignored .env used by remote-build.sh
tests/                      Smoke tests
build.sh                    The one entrypoint, curl|bash-friendly
```

## minimax-h3 endpoint sizing

Image ≈ 12.6 GB base + 67.5 GB weights (fl2va + ref2va int8 diffusion models,
nvfp4 text encoder, both VAEs, both turbo LoRAs). Suggested RunPod serverless settings:

- GPU: H100 80GB (alt: RTX PRO 6000 Blackwell 96GB). ~45 GB of weights stay
  resident per mode (only one diffusion model is loaded at a time), so 48 GB cards
  are too tight for 15 s / 1344x768 clips.
- Container disk: 120 GB. No network volume (weights are baked in).
- Workers: min 0 / max 1 to start. FlashBoot on. Execution timeout >= 1200 s
  (15 s clips at 8 steps).
- No start command — the image runs its built-in `/start.sh`.
- Env: only the four R2 vars below (`BUCKET_ENDPOINT_URL`, `BUCKET_ACCESS_KEY_ID`,
  `BUCKET_SECRET_ACCESS_KEY`, `R2_BUCKET_NAME`).
- License: MiniMax H3 weights are under the minimax-h3-community-license-agreement;
  Comfy states commercial use of locally generated outputs needs a MiniMax
  commercial license (sold via Comfy).

## qwen-image-2-1 endpoint sizing

Image ≈ 12.6 GB base + 17.3 GB weights (int8_convrot diffusion + text encoder, bf16
VAE). Suggested RunPod serverless settings:

- GPU: the 48 GB class (L40S / RTX 6000 Ada / L40 / A40 / RTX A6000) plus RTX 5090
  (32 GB). Weights stay resident at ~17 GB; the multi-image edit KV cache
  (`QwenImage21Cache`, device `auto`) spills to RAM when VRAM is short.
- Container disk: 50 GB. No network volume (weights are baked in).
- Workers: min 0 / max 2 to start. FlashBoot on. Execution timeout 600 s.
- `minCudaVersion` 13.0 — the image is built on the cu130 base.
- No start command — the image runs its built-in `/start.sh`.
- Env: only the four R2 vars below.
- Graphs (text-to-image, 1–10-reference edit and the tiled upscale) are built by the
  caller; see `tests/smoke/qwen-image-2-1.json` for the t2i shape and
  `tests/smoke/qwen-image-2-1.upscale.json` for the upscale. The upscale uses the
  AusBoss tile nodes (pinned custom node) + the Restore / Viggle Turbo LoRAs: up to
  ~2 MP is one pass, 4 MP two tiles, 8 MP four tiles (≈ 1 tile-pass of GPU time each).

## Runtime env vars (set on the RunPod endpoint)

R2 upload (optional — unset for base64 responses):
- `BUCKET_ENDPOINT_URL`
- `BUCKET_ACCESS_KEY_ID`
- `BUCKET_SECRET_ACCESS_KEY`
- `R2_BUCKET_NAME`
- `R2_INPUT_BUCKET_NAME` (optional; defaults to `R2_BUCKET_NAME`)
- `BUCKET_PROFILES` (optional) — lets ONE endpoint serve several apps / environments,
  see below.

### One endpoint, several apps: `BUCKET_PROFILES` + `bucket_profile`

The only per-app / per-environment thing in a worker's env is where media goes.
Instead of one endpoint per (app × env × model), an endpoint can carry a JSON
allowlist of named bucket targets and let each job pick one by name:

```json
{
  "pd-qa":   { "bucket": "pd-qa-media" },
  "pd-prod": { "bucket": "pd-prod-media" },
  "osg-dev": { "bucket": "osg-media-dev", "input_bucket": "osg-uploads-dev",
               "access_key_id": "…", "secret_access_key": "…" }
}
```

- Set the JSON (minified is fine) as the `BUCKET_PROFILES` env on the endpoint.
  Per profile: `bucket` (required), `input_bucket` (default: `bucket`),
  `endpoint_url` / `access_key_id` / `secret_access_key` (default: the endpoint's
  `BUCKET_*` env — set both keys or neither; one R2 API token scoped to all the
  buckets is the simplest setup).
- The job input carries `"bucket_profile": "pd-qa"`. Outputs upload to that
  profile's `bucket`, `r2_inputs` / `r2_loras` download from its `input_bucket`.
- No `bucket_profile` in the job → the endpoint's `R2_BUCKET_NAME` env, exactly as
  before (so existing callers keep working while endpoints are migrated).
- Unknown profile → the job fails immediately with `Unknown bucket_profile '…'`
  (no ComfyUI / GPU time). Malformed `BUCKET_PROFILES` → the worker refuses to
  boot (`FATAL: BUCKET_PROFILES …` in the logs, like a bad model.yaml).
- Only list the buckets an endpoint should be able to write to: a dev/QA endpoint
  must not carry a prod profile.

The handler logs `Media target: profile 'pd-qa': bucket=… input_bucket=…` per job
and the configured profile names at startup — never the credentials.

Unit tests: `python3 tests/test_bucket_profiles.py` and `python3 tests/test_inputs.py`.

### CozyGPU volume mode (no bucket; the user's own RunPod account)

The CozyGPU desktop app runs these same images inside the **end user's** RunPod
account, with up to three network volumes attached to an endpoint (one per
datacenter; each worker sees its own datacenter's volume at `/runpod-volume`). The
worker needs **no S3 credentials and no bucket env** for this — leave every
`BUCKET_*` / `R2_*` var unset. The app talks to the volume through RunPod's S3 API;
the worker only ever touches the mount:

- **Marker file** — the app writes `/runpod-volume/.cozygpu-volume.json` on every
  volume it attaches: `{"volumeId": "…", "dataCenter": "US-KS-2", "app": "cozygpu", …}`.
  It is how the worker tells the app *which* volume it used. No marker, or a
  malformed one (not JSON, not an object, missing `volumeId` / `dataCenter`) → the
  worker behaves exactly like any endpoint without R2: base64 responses.
- **User LoRAs** — the app uploads them to `/runpod-volume/models/loras/<file>.safetensors`.
  ComfyUI already searches that path (`base/runtime/extra_model_paths.yaml`), so the
  workflow just names the file; no `r2_loras` entry is needed.
- **Large inputs** — `volume_inputs: [{"node_id", "input_field", "key"}]` is the
  bucket-less twin of `r2_inputs`. The app uploads to
  `/runpod-volume/cozygpu/inputs/<sha256>.<ext>`; the worker copies `/runpod-volume/<key>`
  to `/comfyui/input/<basename>` and rewrites that node input to the basename (video
  inputs get the same silent-audio repair as `r2_inputs`). `key` is relative to the
  mount — no leading `/`, no `..` — and a `(node_id, input_field)` may not also appear
  in `images` / `r2_inputs`. Errors: `Volume input not found: <key>`,
  `No network volume mounted`. Small inputs can still travel inline via `images`.
- **Hybrid output return** — with no bucket target and a valid marker, every output
  larger than **8 MB** (`VOLUME_RETURN_THRESHOLD_BYTES` in `base/lib/collectors.py`)
  is written to `/runpod-volume/cozygpu/outputs/<job_id>/<filename>` and returned as
  `{"filename", "type": "volume", "volume_id", "data_center", "key", "size_bytes"}`
  for the app to fetch over the S3 API (`key` is relative to the volume root).
  Files at or under 8 MB come back as `"type": "base64"` as before, and a copy of the
  same bytes is kept under the same key on the volume; the item then also carries
  `"volume_copy": {"volume_id", "data_center", "key", "size_bytes"}`. RunPod drops a
  job's result 30 minutes after it ends, so an app that was closed or asleep for longer
  finds the output on the volume instead of losing a job that ran. The copy never costs
  the job: a failed write, or one that takes over 20 s (`VOLUME_COPY_TIMEOUT_S`), is
  logged and the item comes back without `volume_copy`. After each job the worker also
  removes up to 50 job folders under `cozygpu/outputs/` that have been empty for an hour
  (`rmdir` only, in the background), because the app deletes the files through the S3
  API and the folders would otherwise pile up. Bucket (`s3_url`) mode is
  unchanged. If the volume write of a large file fails, it falls back to base64 with a
  warning in the worker log.
- **Housekeeping** — before each job the worker deletes files in `/comfyui/input`
  older than one hour, so warm workers do not accumulate inputs. Files on the volume
  (`cozygpu/inputs`, `cozygpu/outputs`) are the app's to clean up.

A change to one file under `/opt/worker` does not need the images rebuilt:
`tools/append_file_layer.py` makes a new tag that is an existing image plus one small
layer holding that file (registry calls only: no docker, no pull of the model layers).
Everything else in the image stays byte for byte the same, and a host that already has
the old tag pulls only the new layer. The 2026-12-19 `-cozy` tags (inline outputs kept
on the volume) were made this way from the tags they replace; a full rebuild from this
branch gives the same worker code.

Desktop builds use the `-cozy` model variants, one per app model, identical to
their siblings minus anything the desktop app must never ship:

| Variant | Removed vs the shared image |
|---|---|
| `z-image-turbo-cozy` | nothing (adds the CharacterDesign LoRA) |
| `qwen-image-2-1-cozy` | the three NSFW LoRAs (keeps the tiled-upscale nodes + Restore / Viggle Turbo LoRAs) |
| `minimax-h3-cozy` | the NSFW Unlocked LoRA (adds fal realism-people and the RelayVSR x2 upscaler weights) |
| `minimax-h3-image-cozy` | the unused int8 text encoder (27.1 GB) and Qwen3.5-9B prompt expander (7.3 GB): the graph loads the int8 DiT, the nvfp4 text encoder and the VAE only (≈ 38 GB) |
| `krea-2-turbo-cozy` | the NSFW v4.3, Mystic XXX and SNOFS LoRAs |
| `ltx-2.3-cozy` | the Extend Video and LipDub sets (weights, node packs, post_install) and the full distilled checkpoint — only the T2V / I2V set stays |
| `ideogram-4-cozy`, `pixel-dit-cozy`, `scail-2-cozy`, `wan-animate-cozy`, `omni-cozy`, `ace-step-1.5-cozy` | nothing — same contents, `-cozy` name so the app pins its own tags |
| `ideogram-4.6-dev-cozy` | nothing — same four weights and ComfyUI v0.48.0 upgrade as `ideogram-4.6-dev` (cu130 base `2026-11-12-0414-394d2d2`) |
| `moss-image-cozy` | the two extra LoRA files, the bf16 checkpoint (10.2 GB) and the full VAE: the graph loads the int8 DiT, the w4a8 text encoder, the small VAE and the edit LoRA only (≈ 13.3 GB; cu130 base `2026-11-12-0414-394d2d2`, core nodes) |

Build the variants whose shared image is still on the cu128 base with
`BASE_TAG=2026-07-07-1526-510c57c` (see "Base image compatibility"): every
`-cozy` variant except `z-image-turbo-cozy`, `qwen-image-2-1-cozy` and
`minimax-h3-cozy`, which run on the cu130 base.

`ideogram-4.6-dev-cozy` needs ComfyUI v0.48.0, which its `upgrade-comfyui.py` installs over the 0.45.0 base (only in
that image): build it with `--base-tag 2026-11-12-0414-394d2d2` too.

`moss-image-cozy` runs on that 0.45.0 base as it is (its nodes are core since ComfyUI v0.43.0): build it with
`--base-tag 2026-11-12-0414-394d2d2`.

`minimax-h3-cozy` and `minimax-h3-image-cozy` need ComfyUI >= 0.45.0 (`MiniMaxH3ImageConditioning`,
`RelayVSRConditioning` / `VSRDecode`): build them with `--base-tag 2026-11-12-0414-394d2d2` (the cu130
base with ComfyUI 0.45.0). There is no separate CozyGPU base image: the base Dockerfile is the shared one,
and the CozyGPU handler (volume mode) ships in every model image through build.sh's
`.worker-runtime` overlay (handler.py, network_volume.py, start.sh, apply_model_config.py, lib/).
With `IMAGE_NAMESPACE=cozygpu` always pass `--base-tag` — base auto-discovery looks under the
namespace, and there is no `cozygpu/runpod-worker-base`.

Built 2026-11-12 (commit 8f1bd43, base `2026-11-12-0414-394d2d2`, ComfyUI 0.45.0, torch 2.14.1+cu130):

| Image | Pull (compressed) | On disk | Container disk | `minCudaVersion` |
|---|---|---|---|---|
| `cozygpu/minimax-h3-image-cozy-runpod-worker:2026-11-12-1534-8f1bd43` | 44.4 GB (hosted image: 74.8 GB) | 54 GB | 70 GB | 13.0 |
| `cozygpu/minimax-h3-cozy-runpod-worker:2026-11-12-1604-8f1bd43` | 74.4 GB | 86 GB | 120 GB | 13.0 |

Unit tests: `python3 tests/test_inputs.py` and `python3 tests/test_collectors_volume.py`.

Worker tuning:
- `REFRESH_WORKER=true` to recycle the worker after each job
- `NETWORK_VOLUME_DEBUG=true` for `/runpod-volume` diagnostics (default off; the dump
  lists env var *names* only, never values)
- `COMFY_LOG_LEVEL=DEBUG` (default), `COMFY_RESTART_DELAY=5`, `COMFY_MAX_RAPID_RESTARTS=5`
- `WEBSOCKET_RECONNECT_ATTEMPTS=5`, `WEBSOCKET_RECONNECT_DELAY_S=3`
- `WEBSOCKET_TRACE=true` to enable websocket-client trace logging
