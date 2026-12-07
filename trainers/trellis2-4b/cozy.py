"""CozyGPU volume mode for the TRELLIS.2-4B worker: no bucket, the end user's own RunPod account.

The CozyGPU desktop app (github.com/Jmendapara/cozygpu) runs this image in the person's RunPod account with
up to three network volumes attached (one per datacenter). There is no R2: every BUCKET_* / R2_* var is
unset. Pure Python (no torch), so it is unit-tested on a laptop (tests/test_cozy.py).

Inputs — the same transports the ComfyUI workers take in volume mode (README "CozyGPU volume mode"):
  image_r2_keys   ["cozy:0", "cozy:1", ...]  one placeholder per picture, in order (the main one first)
  images          [{ node_id: "picture", input_field: "<index>", name, image: <base64> }]  small pictures inline
  volume_inputs   [{ node_id: "picture", input_field: "<index>", key: "cozygpu/inputs/<sha>.<ext>" }]
                  larger ones, copied by the app to /runpod-volume/<key>
A key that starts with "cozy:" names the picture at that index in either list.

Outputs — the ComfyUI workers' hybrid return (base/lib/collectors.py): with a valid marker
(/runpod-volume/.cozygpu-volume.json → {"volumeId", "dataCenter"}), a file over 8 MB is written to
/runpod-volume/cozygpu/outputs/<job_id>/<filename> and returned as
  {"filename", "type": "volume", "volume_id", "data_center", "key", "size_bytes"};
anything smaller (or with no marker) comes back as {"filename", "type": "base64", "data"}.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import uuid

RUNPOD_VOLUME_DIR = "/runpod-volume"
VOLUME_MARKER_FILENAME = ".cozygpu-volume.json"
VOLUME_OUTPUTS_PREFIX = "cozygpu/outputs"
VOLUME_RETURN_THRESHOLD_BYTES = 8 * 1024 * 1024
COZY_KEY_PREFIX = "cozy:"
MAX_INLINE_PICTURE_BYTES = 12 * 1024 * 1024


class CozyInputError(ValueError):
    """A malformed CozyGPU input (shown to the caller as the job error)."""


def is_cozy_key(key: str) -> bool:
    return isinstance(key, str) and key.startswith(COZY_KEY_PREFIX)


def _index(raw) -> int:
    try:
        idx = int(str(raw))
    except (TypeError, ValueError):
        raise CozyInputError("each picture must name its position (input_field)") from None
    if idx < 0 or idx > 16:
        raise CozyInputError("picture position out of range")
    return idx


def _safe_volume_key(key) -> str:
    if not isinstance(key, str) or not key or key.startswith("/") or ".." in key.split("/"):
        raise CozyInputError("volume input key must be a relative path inside the volume")
    return key


def picture_sources(job_input: dict) -> dict[int, tuple[str, str]]:
    """{index: ("inline", base64) | ("volume", key)} from the job's `images` and `volume_inputs`."""
    out: dict[int, tuple[str, str]] = {}
    for entry in job_input.get("images") or []:
        if not isinstance(entry, dict):
            raise CozyInputError("images entries must be objects")
        idx = _index(entry.get("input_field"))
        data = entry.get("image")
        if not isinstance(data, str) or not data:
            raise CozyInputError(f"picture {idx + 1} has no data")
        if idx in out:
            raise CozyInputError(f"picture {idx + 1} was sent twice")
        out[idx] = ("inline", data)
    for entry in job_input.get("volume_inputs") or []:
        if not isinstance(entry, dict):
            raise CozyInputError("volume_inputs entries must be objects")
        idx = _index(entry.get("input_field"))
        if idx in out:
            raise CozyInputError(f"picture {idx + 1} was sent twice")
        out[idx] = ("volume", _safe_volume_key(entry.get("key")))
    return out


def fetch_picture(key: str, sources: dict[int, tuple[str, str]], dest: str, volume_dir: str = RUNPOD_VOLUME_DIR) -> None:
    """Write the picture a "cozy:<index>" key names to `dest`."""
    idx = _index(key[len(COZY_KEY_PREFIX):])
    if idx not in sources:
        raise CozyInputError(f"picture {idx + 1} was not sent")
    kind, value = sources[idx]
    if kind == "inline":
        payload = value.split(",", 1)[1] if value.startswith("data:") else value
        try:
            data = base64.b64decode(payload, validate=False)
        except (binascii.Error, ValueError):
            raise CozyInputError(f"picture {idx + 1} is not valid base64") from None
        if not data or len(data) > MAX_INLINE_PICTURE_BYTES:
            raise CozyInputError(f"picture {idx + 1} is empty or too large")
        with open(dest, "wb") as f:
            f.write(data)
        return
    src = os.path.join(volume_dir, value)
    if not os.path.isdir(volume_dir):
        raise CozyInputError("No network volume mounted")
    if not os.path.isfile(src):
        raise CozyInputError(f"Volume input not found: {value}")
    shutil.copyfile(src, dest)


def load_volume_marker(volume_dir: str = RUNPOD_VOLUME_DIR) -> dict | None:
    """The CozyGPU marker → {"volume_id", "data_center"}, or None (absent or malformed)."""
    try:
        with open(os.path.join(volume_dir, VOLUME_MARKER_FILENAME), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    volume_id, data_center = data.get("volumeId"), data.get("dataCenter")
    if not isinstance(volume_id, str) or not volume_id.strip() or not isinstance(data_center, str) or not data_center.strip():
        return None
    return {"volume_id": volume_id.strip(), "data_center": data_center.strip()}


def output_item(path: str, filename: str, job_id: str, volume: dict | None, volume_dir: str = RUNPOD_VOLUME_DIR,
                threshold: int = VOLUME_RETURN_THRESHOLD_BYTES) -> dict:
    """One output as the app reads it: a volume key when it is large and a volume is there, else base64."""
    size = os.path.getsize(path)
    leaf = os.path.basename(filename)
    if volume is not None and size > threshold:
        key = f"{VOLUME_OUTPUTS_PREFIX}/{job_id}/{leaf}"
        dest = os.path.join(volume_dir, VOLUME_OUTPUTS_PREFIX, job_id, leaf)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = f"{dest}.part-{uuid.uuid4().hex}"
        try:
            shutil.copyfile(path, tmp)
            os.replace(tmp, dest)
            return {"filename": leaf, "type": "volume", "volume_id": volume["volume_id"], "data_center": volume["data_center"],
                    "key": key, "size_bytes": size}
        except OSError as exc:
            print(f"trellis2-4b - WARNING: could not write {leaf} to the network volume ({exc}); returning base64", flush=True)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    with open(path, "rb") as f:
        return {"filename": leaf, "type": "base64", "data": base64.b64encode(f.read()).decode("ascii"), "size_bytes": size}
