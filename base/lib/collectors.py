"""Output collectors — map ComfyUI's output keys to the response shape.

Driven by `output.type` in model.yaml. Pluggable transform (FLAC→WAV) and
filter (VHS sidecar) attach based on per-model flags.

Response shapes per item:
  * bucket configured            → {"type": "s3_url", "data": <presigned url>}
  * no bucket, CozyGPU volume
    marker + file > threshold    → {"type": "volume", "key": ..., "volume_id": ...}
  * no bucket, CozyGPU volume
    marker + file ≤ threshold    → {"type": "base64", "data": ..., "volume_copy": {...}}
                                   (the same bytes are also kept on the volume)
  * otherwise                    → {"type": "base64", "data": ...}
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

from .config import OutputConfig
from .ffmpeg_helpers import flac_to_wav

# ---- CozyGPU volume mode (no bucket, user's own RunPod account) ----
# Outputs larger than this are written to the endpoint's network volume instead of
# being base64-encoded into the response (RunPod truncates large responses).
# Smaller files stay inline: one round trip, no S3 fetch needed by the app.
VOLUME_RETURN_THRESHOLD_BYTES = 8 * 1024 * 1024
# Serverless mount point (module-level so tests can point it at a temp dir).
RUNPOD_VOLUME_DIR = "/runpod-volume"
# Written by the desktop app onto every volume it attaches, through RunPod's S3 API:
# {"volumeId": "...", "dataCenter": "US-KS-2", "app": "cozygpu", ...}. Absent or
# malformed → plain base64 responses, exactly as an endpoint without R2 behaves.
VOLUME_MARKER_FILENAME = ".cozygpu-volume.json"
# Outputs land at <mount>/cozygpu/outputs/<job_id>/<filename>; the app reads them
# back by key through the same S3 API and knows which volume from the response.
VOLUME_OUTPUTS_PREFIX = "cozygpu/outputs"
# An inline (base64) output is ALSO kept on the volume, under the same key a large one
# would have. RunPod drops a job's result 30 minutes after it ends; an app that was
# closed or asleep for longer then finds the output on the volume instead of losing a
# job that ran and was billed. The app deletes the copy once it has saved the result.
# The copy must never cost the job: a failed or slow write is logged and skipped.
VOLUME_COPY_TIMEOUT_S = 20.0
# One job waits for its copies VOLUME_COPY_TIMEOUT_S once, not once per output: after a
# copy that did not finish in time, the job's other outputs go back without one (a batch
# of four pictures on a volume that hangs costs 20 s, not 80). Copies that do finish may
# add up to VOLUME_COPY_JOB_BUDGET_S for one job; past that the rest go without.
VOLUME_COPY_JOB_BUDGET_S = 60.0
_copy_clock = {"job_id": None, "spent": 0.0, "gave_up": False}
# The app deletes a job's files once it has them, through RunPod's S3 API, which can leave
# the job's (now empty) folder behind. With a folder per job that would grow without end,
# so each job removes a few folders that have been empty for a while. Only ever rmdir:
# a folder with anything in it is left alone.
OUTPUT_DIR_PRUNE_AGE_S = 60 * 60
OUTPUT_DIR_PRUNE_MAX = 50
OUTPUT_DIR_PRUNE_BUDGET_S = 2.0


# Type aliases
TransformFn = Callable[[bytes, str], tuple[bytes, str]]
FilterFn = Callable[[str, str, bool], bool]  # (comfy_key, filename, has_audio_variant) -> keep?


def _vhs_audio_preferred(comfy_key: str, filename: str, has_audio_variant: bool) -> bool:
    """Prefer *-audio.mp4 over silent .mp4 / .png thumbnail.

    When the driving video has no audio track, VHS_VideoCombine only writes the
    silent .mp4 — accept it as fallback.
    """
    if not filename:
        return False
    if filename.endswith("-audio.mp4"):
        return True
    if not has_audio_variant and filename.endswith(".mp4"):
        return True
    # Drop silent mp4 + png thumbnail when audio variant exists
    return False


@dataclass
class Collector:
    comfy_key: str           # key in ComfyUI's history outputs ("images" | "videos" | "audio" | "gifs")
    result_key: str          # key in the final response ("images" | "videos" | "audio")
    transform: Optional[TransformFn] = None
    filter: Optional[FilterFn] = None


OUTPUT_TYPE_MAP: dict[str, list[Collector]] = {
    "image": [
        Collector("images", "images"),
    ],
    "video": [
        Collector("images", "images"),
        Collector("videos", "videos"),
    ],
    "audio": [
        Collector("audio", "audio"),
    ],
    "image+audio": [
        Collector("images", "images"),
        Collector("audio", "audio"),
    ],
    "image+video": [
        Collector("images", "images"),
        Collector("videos", "videos"),
    ],
    "image+video+gifs": [
        Collector("images", "images"),
        Collector("videos", "videos"),
        Collector("gifs", "videos"),  # VHS emits MP4 under "gifs"
    ],
}


@dataclass
class CollectorSet:
    collectors: list[Collector]
    vhs_sidecar_filter: bool = False

    def _collected_keys(self) -> set[str]:
        return {c.comfy_key for c in self.collectors}

    def harvest(
        self,
        history: dict,
        comfy_client,
        job_id: str,
        uploader,
        uid: str | None = None,
    ) -> dict:
        """Walk ComfyUI history outputs and produce the final response shape.

        Returns dict with keys like "images", "videos", "audio", and "errors".
        Honors R2 upload if uploader != None, else returns base64 — or, with a
        CozyGPU volume marker on the mount, writes files over the threshold to
        the network volume and returns a "volume" item (see _to_response_item).
        """
        result: dict[str, list] = {}
        errors: list[str] = []

        # Parsed once per job; None means "no volume mode" (bucket mode, or no/bad marker).
        volume = load_volume_marker() if uploader is None else None
        if volume is not None:
            print(
                f"worker-comfyui - CozyGPU volume {volume['volume_id']} ({volume['data_center']}) "
                f"detected: outputs over {VOLUME_RETURN_THRESHOLD_BYTES} bytes return as volume keys, "
                f"smaller ones inline with a copy kept on the volume",
                flush=True,
            )

        outputs = history.get("outputs", {})
        if not outputs:
            errors.append("No outputs found in ComfyUI history")

        has_audio_variant = False
        if self.vhs_sidecar_filter:
            for _nid, _nout in outputs.items():
                for _mk in ("images", "videos", "gifs"):
                    for _item in _nout.get(_mk, []):
                        if (_item.get("filename") or "").endswith("-audio.mp4"):
                            has_audio_variant = True
                            break
                    if has_audio_variant:
                        break
                if has_audio_variant:
                    break
            if not has_audio_variant:
                print(
                    "worker-comfyui - No -audio.mp4 found in outputs, will accept silent .mp4",
                    flush=True,
                )

        handled_keys = self._collected_keys()

        for node_id, node_output in outputs.items():
            for collector in self.collectors:
                items = node_output.get(collector.comfy_key) or []
                if not items:
                    continue
                print(
                    f"worker-comfyui - Node {node_id}: {len(items)} {collector.comfy_key}",
                    flush=True,
                )
                for item_info in items:
                    filename = item_info.get("filename")
                    subfolder = item_info.get("subfolder", "")
                    item_type = item_info.get("type")

                    if item_type == "temp":
                        continue
                    if not filename:
                        errors.append(
                            f"Skipping {collector.comfy_key} in node {node_id}: missing filename"
                        )
                        continue

                    if collector.filter and not collector.filter(
                        collector.comfy_key, filename, has_audio_variant
                    ):
                        print(f"worker-comfyui - Skipping sidecar {filename}", flush=True)
                        continue

                    file_bytes = comfy_client.fetch_view(filename, subfolder, item_type)
                    if not file_bytes:
                        errors.append(
                            f"Failed to fetch {collector.comfy_key} data for {filename}"
                        )
                        continue

                    if collector.transform:
                        file_bytes, filename = collector.transform(file_bytes, filename)

                    item = _to_response_item(
                        file_bytes, filename, job_id, uid, uploader, errors, volume=volume
                    )
                    if item is not None:
                        # Derived assets (thumbnails/posters/previews) are NOT generated here. A
                        # Firestore-triggered Cloud Function (opensourcegen functions/) is the sole
                        # producer — it generates them from the media doc, so derivative changes never
                        # require a worker redeploy. The worker only uploads the original.
                        result.setdefault(collector.result_key, []).append(item)

            # Text previews (PreviewAny → ui {"text": [...]}) ride along as plain strings, e.g.
            # the prompt a model's prompt upsampler wrote. Never counted as an output.
            texts = node_output.get("text")
            if isinstance(texts, list):
                for t in texts:
                    if isinstance(t, str) and t:
                        result.setdefault("texts", []).append({"node_id": str(node_id), "text": t[:8000]})

            other_keys = [k for k in node_output.keys() if k not in handled_keys and k != "text"]
            if other_keys:
                print(
                    f"worker-comfyui - WARNING: Node {node_id} produced unhandled keys: {other_keys}",
                    flush=True,
                )

        if volume is not None:
            # Off the job's clock: the response does not wait for it, and it dies with the worker.
            try:
                threading.Thread(target=prune_empty_output_dirs, name="cozygpu-output-prune", daemon=True).start()
            except RuntimeError:  # no new thread to be had: the next job tidies up
                pass

        if errors:
            result["errors"] = errors
        return result


def load_volume_marker() -> dict | None:
    """Read the CozyGPU marker off the mount → {"volume_id", "data_center"} or None.

    None (absent, unreadable, not JSON, not an object, or missing either id) means
    the worker behaves exactly like a plain no-R2 endpoint: base64 responses.
    """
    path = os.path.join(RUNPOD_VOLUME_DIR, VOLUME_MARKER_FILENAME)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    volume_id = data.get("volumeId")
    data_center = data.get("dataCenter")
    if not isinstance(volume_id, str) or not volume_id.strip():
        return None
    if not isinstance(data_center, str) or not data_center.strip():
        return None
    return {"volume_id": volume_id.strip(), "data_center": data_center.strip()}


def prune_empty_output_dirs(now: float | None = None) -> int:
    """Remove job folders under <mount>/cozygpu/outputs/ that have been empty for a while.

    Returns how many went. Bounded (OUTPUT_DIR_PRUNE_MAX folders, OUTPUT_DIR_PRUNE_BUDGET_S)
    and silent on every error: housekeeping never touches a job. os.rmdir only removes an
    empty folder, so a job's files cannot be lost here; the age keeps it away from a folder
    another worker made a moment ago and is about to write into.
    """
    root = os.path.join(RUNPOD_VOLUME_DIR, VOLUME_OUTPUTS_PREFIX)
    now = time.time() if now is None else now
    deadline = time.monotonic() + OUTPUT_DIR_PRUNE_BUDGET_S
    removed = 0
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if removed >= OUTPUT_DIR_PRUNE_MAX or time.monotonic() > deadline:
                    break
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    if now - entry.stat(follow_symlinks=False).st_mtime < OUTPUT_DIR_PRUNE_AGE_S:
                        continue
                    os.rmdir(entry.path)
                    removed += 1
                except OSError:
                    continue  # not empty, already gone, or not ours to remove
    except OSError:
        return removed
    if removed:
        print(f"worker-comfyui - Removed {removed} empty output folder(s) from the network volume", flush=True)
    return removed


def _write_volume_output(file_bytes: bytes, filename: str, job_id: str, volume: dict) -> dict:
    """Write one output under <mount>/cozygpu/outputs/<job_id>/ and build its response item."""
    leaf = os.path.basename(filename)
    key = f"{VOLUME_OUTPUTS_PREFIX}/{job_id}/{leaf}"
    dest = os.path.join(RUNPOD_VOLUME_DIR, VOLUME_OUTPUTS_PREFIX, job_id, leaf)
    # Temp + rename so the app can never read a half-written file at the final key.
    tmp = f"{dest}.part-{uuid.uuid4().hex}"
    try:
        for attempt in (1, 2):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                with open(tmp, "wb") as f:
                    f.write(file_bytes)
                break
            except FileNotFoundError:
                # The folder went between makedirs and open (housekeeping on another worker): make it again, once.
                if attempt == 2:
                    raise
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return {
        "filename": leaf,
        "type": "volume",
        "volume_id": volume["volume_id"],
        "data_center": volume["data_center"],
        "key": key,
        "size_bytes": len(file_bytes),
    }


def _keep_volume_copy(file_bytes: bytes, filename: str, job_id: str, volume: dict) -> dict | None:
    """Keep an inline output on the volume too → {"volume_id", "data_center", "key", "size_bytes"}.

    None when the copy could not be written (volume full, unmounted, read-only) or the
    write did not finish within VOLUME_COPY_TIMEOUT_S (a network volume that hangs must
    not hold up a result that is already in hand). The write runs on a daemon thread
    for that reason; one that is still stuck dies with the worker.
    """
    if _copy_clock["job_id"] != job_id:
        _copy_clock.update(job_id=job_id, spent=0.0, gave_up=False)
    left = min(VOLUME_COPY_TIMEOUT_S, VOLUME_COPY_JOB_BUDGET_S - _copy_clock["spent"])
    if _copy_clock["gave_up"] or left <= 0:
        return None  # said once, when this job's copies were given up

    box: dict = {}

    def write() -> None:
        try:
            box["item"] = _write_volume_output(file_bytes, filename, job_id, volume)
        except Exception as exc:  # noqa: BLE001 — the copy is a safety net, never a failure
            box["error"] = exc

    thread = threading.Thread(target=write, name="cozygpu-volume-copy", daemon=True)
    started = time.monotonic()
    try:
        thread.start()
    except RuntimeError as exc:  # no new thread to be had (copies still stuck from earlier jobs)
        print(
            f"worker-comfyui - WARNING: could not start the copy of {filename} to the network "
            f"volume ({exc}); returning it without a copy",
            flush=True,
        )
        return None
    thread.join(left)
    _copy_clock["spent"] += time.monotonic() - started
    if thread.is_alive():
        _copy_clock["gave_up"] = True
        print(
            f"worker-comfyui - WARNING: copying {filename} to the network volume took over "
            f"{left:.0f} s; returning it and this job's other outputs without a copy",
            flush=True,
        )
        return None
    if _copy_clock["spent"] >= VOLUME_COPY_JOB_BUDGET_S:
        print(
            f"worker-comfyui - WARNING: this job's copies to the network volume took "
            f"{_copy_clock['spent']:.0f} s in all; its other outputs go back without one",
            flush=True,
        )
    if "item" not in box:
        print(
            f"worker-comfyui - WARNING: could not keep a copy of {filename} on the network "
            f"volume ({box.get('error')}); returning it without a copy",
            flush=True,
        )
        return None
    item = box["item"]
    print(
        f"worker-comfyui - Kept a copy of {filename} ({len(file_bytes)} bytes) on volume "
        f"{volume['volume_id']} as {item['key']}",
        flush=True,
    )
    return {
        "volume_id": item["volume_id"],
        "data_center": item["data_center"],
        "key": item["key"],
        "size_bytes": item["size_bytes"],
    }


def _to_response_item(
    file_bytes: bytes,
    filename: str,
    job_id: str,
    uid: str | None,
    uploader,
    errors: list[str],
    volume: dict | None = None,
) -> dict | None:
    if uploader is not None:
        try:
            s3_url = uploader.upload(file_bytes, filename, job_id, uid=uid)
            print(f"worker-comfyui - Uploaded {filename} to R2", flush=True)
            return {"filename": filename, "type": "s3_url", "data": s3_url}
        except Exception as exc:
            errors.append(f"Error uploading {filename} to R2: {exc}")
            return None

    volume_copy = None
    if volume is not None and len(file_bytes) > VOLUME_RETURN_THRESHOLD_BYTES:
        try:
            item = _write_volume_output(file_bytes, filename, job_id, volume)
            print(
                f"worker-comfyui - Wrote {filename} ({len(file_bytes)} bytes) to volume "
                f"{volume['volume_id']} as {item['key']}",
                flush=True,
            )
            return item
        except Exception as exc:  # noqa: BLE001 — fall back to inline rather than lose the output
            print(
                f"worker-comfyui - WARNING: could not write {filename} to the network volume "
                f"({exc}); returning base64 instead",
                flush=True,
            )
    elif volume is not None:
        # Inline output: the result still travels in the response, and the volume keeps a copy.
        volume_copy = _keep_volume_copy(file_bytes, filename, job_id, volume)

    try:
        file_size_mb = len(file_bytes) / (1024 * 1024)
        if file_size_mb > 15:
            print(
                f"worker-comfyui - WARNING: {filename} is {file_size_mb:.1f} MB. "
                f"Large responses may be truncated by RunPod. Configure R2 upload for reliability.",
                flush=True,
            )
        item = {
            "filename": filename,
            "type": "base64",
            "data": base64.b64encode(file_bytes).decode("utf-8"),
        }
        if volume_copy is not None:
            item["volume_copy"] = volume_copy
        return item
    except Exception as exc:
        errors.append(f"Error encoding {filename} to base64: {exc}")
        return None


def build_collectors(output_cfg: OutputConfig) -> CollectorSet:
    if output_cfg.type not in OUTPUT_TYPE_MAP:
        raise ValueError(f"Unknown output.type: {output_cfg.type}")
    cols = [
        Collector(c.comfy_key, c.result_key, c.transform, c.filter)
        for c in OUTPUT_TYPE_MAP[output_cfg.type]
    ]

    if output_cfg.transcode_flac_to_wav:
        for c in cols:
            if c.comfy_key == "audio":
                c.transform = flac_to_wav

    if output_cfg.vhs_sidecar_filter:
        for c in cols:
            if c.comfy_key in ("videos", "gifs"):
                c.filter = _vhs_audio_preferred

    return CollectorSet(collectors=cols, vhs_sidecar_filter=output_cfg.vhs_sidecar_filter)
