"""Unit tests for base/lib/collectors.py — CozyGPU volume-mode output return.

With no bucket target, outputs larger than VOLUME_RETURN_THRESHOLD_BYTES are
written to the network volume (when the app's marker file is present) and
returned as {"type": "volume", ...}; everything else stays base64, and with the
marker present a copy of it is kept on the volume too ("volume_copy"), so an app
that missed RunPod's 30-minute result window still finds the output.

CI only validates model.yaml schemas, so run these locally:
    python3 tests/test_collectors_volume.py
(also collectable by pytest if installed). No PyYAML / jsonschema needed: lib.config
is stubbed when it cannot be imported. ffmpeg is never invoked (image outputs only).
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import types
from dataclasses import dataclass

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "base")
sys.path.insert(0, BASE_DIR)

try:
    from lib.config import OutputConfig  # needs PyYAML + jsonschema
except ImportError:
    @dataclass(frozen=True)
    class OutputConfig:  # mirrors lib.config.OutputConfig — only the fields collectors reads
        type: str
        vhs_sidecar_filter: bool = False
        transcode_flac_to_wav: bool = False

    _fake_config = types.ModuleType("lib.config")
    _fake_config.OutputConfig = OutputConfig
    sys.modules["lib.config"] = _fake_config

# test_inputs.py stubs lib.ffmpeg_helpers (ensure_audio_track only) in sys.modules and
# leaves it there; collectors needs the real module's flac_to_wav (stdlib-only, safe to
# import). Drop a leaked stub so both files can share one pytest process in any order.
_leaked = sys.modules.get("lib.ffmpeg_helpers")
if _leaked is not None and not hasattr(_leaked, "flac_to_wav"):
    del sys.modules["lib.ffmpeg_helpers"]

from lib import collectors  # noqa: E402

THRESHOLD = collectors.VOLUME_RETURN_THRESHOLD_BYTES
SMALL = b"s" * THRESHOLD        # exactly AT the threshold: must stay inline
LARGE = b"L" * (THRESHOLD + 1)  # one byte over: goes to the volume

MARKER = {
    "volumeId": "vol_abc123",
    "dataCenter": "US-KS-2",
    "app": "cozygpu",
    "createdAt": "2026-10-20T00:00:00Z",
}


class FakeComfy:
    """Stand-in for lib.comfy_client.ComfyClient — only fetch_view is used by harvest."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def fetch_view(self, filename, subfolder, file_type):
        return self.files.get(filename)


class FakeUploader:
    def __init__(self):
        self.uploaded: list[tuple] = []

    def upload(self, file_bytes, filename, job_id, uid=None):
        self.uploaded.append((filename, len(file_bytes), job_id, uid))
        return f"https://r2.example/{job_id}/{filename}?sig"


def _history(*filenames):
    return {"outputs": {"9": {"images": [
        {"filename": f, "subfolder": "", "type": "output"} for f in filenames
    ]}}}


class _Volume:
    """Temp dir standing in for /runpod-volume, restored on exit.

    marker=<dict> writes it as JSON; raw=<str> writes the text verbatim (for the
    malformed cases); neither → no marker file at all.
    """

    def __init__(self, marker=None, raw=None):
        self.marker = marker
        self.raw = raw

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.prev = collectors.RUNPOD_VOLUME_DIR
        collectors.RUNPOD_VOLUME_DIR = self.dir
        text = self.raw if self.raw is not None else (json.dumps(self.marker) if self.marker is not None else None)
        if text is not None:
            with open(self.path(collectors.VOLUME_MARKER_FILENAME), "w", encoding="utf-8") as f:
                f.write(text)
        return self

    def __exit__(self, *exc):
        collectors.RUNPOD_VOLUME_DIR = self.prev
        self.tmp.cleanup()
        return False

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def outputs_root(self):
        return self.path("cozygpu")


def _harvest(files: dict[str, bytes], uploader=None, job_id="job-1"):
    cs = collectors.build_collectors(OutputConfig(type="image"))
    return cs.harvest(_history(*files), comfy_client=FakeComfy(files), job_id=job_id, uploader=uploader)


# ---- the four required cases ----

def test_no_marker_large_file_stays_base64():
    with _Volume() as vol:
        out = _harvest({"big.png": LARGE})
        [item] = out["images"]
        assert item["type"] == "base64"
        assert base64.b64decode(item["data"]) == LARGE
        assert "errors" not in out
        assert not os.path.exists(vol.outputs_root())


def test_marker_small_file_stays_base64_and_keeps_a_copy_on_the_volume():
    with _Volume(marker=MARKER) as vol:
        out = _harvest({"small.png": SMALL}, job_id="job-7")
        [item] = out["images"]
        assert item == {
            "filename": "small.png",
            "type": "base64",
            "data": base64.b64encode(SMALL).decode("utf-8"),
            "volume_copy": {
                "volume_id": "vol_abc123",
                "data_center": "US-KS-2",
                "key": "cozygpu/outputs/job-7/small.png",
                "size_bytes": THRESHOLD,
            },
        }
        with open(vol.path("cozygpu", "outputs", "job-7", "small.png"), "rb") as f:
            assert f.read() == SMALL  # byte-identical to what travels inline
        assert os.listdir(vol.path("cozygpu", "outputs", "job-7")) == ["small.png"]  # no .part leftovers
        assert "errors" not in out


def test_no_marker_small_file_has_no_copy():
    with _Volume() as vol:
        out = _harvest({"small.png": SMALL})
        [item] = out["images"]
        assert item == {"filename": "small.png", "type": "base64", "data": base64.b64encode(SMALL).decode("utf-8")}
        assert not os.path.exists(vol.outputs_root())


def test_copy_write_failure_still_returns_the_inline_output():
    with _Volume(marker=MARKER) as vol:
        # Make the outputs root a FILE so the directory cannot be created (stands in for a full volume).
        with open(vol.outputs_root(), "wb") as f:
            f.write(b"")
        out = _harvest({"small.png": SMALL})
        [item] = out["images"]
        assert item == {"filename": "small.png", "type": "base64", "data": base64.b64encode(SMALL).decode("utf-8")}
        assert "errors" not in out  # a missing copy is never a job error


def test_copy_that_hangs_does_not_hold_up_the_output():
    import threading
    import time

    release = threading.Event()
    orig_write, orig_timeout = collectors._write_volume_output, collectors.VOLUME_COPY_TIMEOUT_S

    def stuck(*_a, **_k):
        release.wait(10)
        raise OSError("volume never answered")

    collectors._write_volume_output = stuck
    collectors.VOLUME_COPY_TIMEOUT_S = 0.2
    try:
        with _Volume(marker=MARKER):
            started = time.monotonic()
            out = _harvest({"small.png": SMALL})
            took = time.monotonic() - started
            [item] = out["images"]
            assert item["type"] == "base64" and "volume_copy" not in item
            assert base64.b64decode(item["data"]) == SMALL
            assert took < 3, f"harvest waited {took:.1f} s for a stuck volume"
            assert "errors" not in out
    finally:
        release.set()
        collectors._write_volume_output = orig_write
        collectors.VOLUME_COPY_TIMEOUT_S = orig_timeout


def test_a_volume_that_hangs_costs_a_job_one_wait_not_one_per_output():
    import threading
    import time

    release = threading.Event()
    orig_write, orig_timeout = collectors._write_volume_output, collectors.VOLUME_COPY_TIMEOUT_S
    calls = []

    def stuck(_bytes, filename, *_a, **_k):
        calls.append(filename)
        release.wait(10)
        raise OSError("volume never answered")

    collectors._write_volume_output = stuck
    collectors.VOLUME_COPY_TIMEOUT_S = 0.3
    try:
        with _Volume(marker=MARKER):
            started = time.monotonic()
            out = _harvest({f"a_0000{i}_.png": SMALL for i in range(1, 5)}, job_id="job-batch")
            took = time.monotonic() - started
            assert len(out["images"]) == 4
            assert all(i["type"] == "base64" and "volume_copy" not in i for i in out["images"])
            assert calls == ["a_00001_.png"], f"every output waited for the stuck volume: {calls}"
            assert took < 1.0, f"a batch of four waited {took:.1f} s (one wait is 0.3 s)"
            # The next job starts fresh: one hang is not held against the volume for ever.
            collectors._write_volume_output = orig_write
            nxt = _harvest({"b.png": SMALL}, job_id="job-next")
            assert nxt["images"][0]["volume_copy"]["key"] == "cozygpu/outputs/job-next/b.png"
    finally:
        release.set()
        collectors._write_volume_output = orig_write
        collectors.VOLUME_COPY_TIMEOUT_S = orig_timeout


def test_slow_copies_of_one_job_stop_at_the_job_budget():
    import time

    orig_write, orig_budget = collectors._write_volume_output, collectors.VOLUME_COPY_JOB_BUDGET_S

    def slow(*a, **k):
        time.sleep(0.15)
        return orig_write(*a, **k)

    collectors._write_volume_output = slow
    collectors.VOLUME_COPY_JOB_BUDGET_S = 0.25
    try:
        with _Volume(marker=MARKER):
            started = time.monotonic()
            out = _harvest({f"a_0000{i}_.png": SMALL for i in range(1, 6)}, job_id="job-slow")
            took = time.monotonic() - started
            copied = [i for i in out["images"] if "volume_copy" in i]
            assert len(out["images"]) == 5 and all(i["type"] == "base64" for i in out["images"])
            # The first copy fits (0.15 s of 0.25 s); the second gets the 0.10 s that is left, which is not enough;
            # the other three do not wait at all. Without the budget all five would be copied, in 0.75 s.
            assert len(copied) == 1, f"{len(copied)} copies within a 0.25 s budget at 0.15 s each"
            assert took < 0.6, f"the job waited {took:.2f} s for its copies, the budget is 0.25 s"
    finally:
        collectors._write_volume_output = orig_write
        collectors.VOLUME_COPY_JOB_BUDGET_S = orig_budget


def test_no_thread_to_be_had_returns_the_output_without_a_copy():
    import threading

    real_thread = threading.Thread

    class NoThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    collectors.threading.Thread = NoThread
    try:
        with _Volume(marker=MARKER):
            out = _harvest({"small.png": SMALL}, job_id="job-no-thread")
            [item] = out["images"]
            assert item["type"] == "base64" and "volume_copy" not in item
            assert "errors" not in out
    finally:
        collectors.threading.Thread = real_thread


def _old_dir(vol, name, age_s, files=()):
    path = vol.path("cozygpu", "outputs", name)
    os.makedirs(path)
    for f in files:
        with open(os.path.join(path, f), "wb") as fh:
            fh.write(b"x")
    stamp = __import__("time").time() - age_s
    os.utime(path, (stamp, stamp))
    return path


def test_prune_removes_only_folders_that_have_been_empty_for_a_while():
    with _Volume(marker=MARKER) as vol:
        old_empty = _old_dir(vol, "job-old-empty", 2 * 3600)
        old_full = _old_dir(vol, "job-old-full", 2 * 3600, files=["a.png"])
        new_empty = _old_dir(vol, "job-new-empty", 60)
        with open(vol.path("cozygpu", "outputs", "stray.txt"), "wb") as f:  # a file beside the folders is not ours
            f.write(b"x")
        assert collectors.prune_empty_output_dirs() == 1
        assert not os.path.exists(old_empty)
        assert os.path.isfile(os.path.join(old_full, "a.png"))
        assert os.path.isdir(new_empty)
        assert os.path.isfile(vol.path("cozygpu", "outputs", "stray.txt"))


def test_prune_is_capped_and_never_raises():
    with _Volume(marker=MARKER) as vol:
        assert collectors.prune_empty_output_dirs() == 0  # no outputs folder yet: nothing to do, no error
        orig = collectors.OUTPUT_DIR_PRUNE_MAX
        collectors.OUTPUT_DIR_PRUNE_MAX = 3
        try:
            for i in range(8):
                _old_dir(vol, f"job-{i}", 2 * 3600)
            assert collectors.prune_empty_output_dirs() == 3
            assert len(os.listdir(vol.path("cozygpu", "outputs"))) == 5
        finally:
            collectors.OUTPUT_DIR_PRUNE_MAX = orig


def test_harvest_prunes_old_empty_folders_in_the_background():
    import time
    with _Volume(marker=MARKER) as vol:
        gone = _old_dir(vol, "job-finished-long-ago", 2 * 3600)
        out = _harvest({"small.png": SMALL}, job_id="job-now")
        assert out["images"][0]["volume_copy"]["key"] == "cozygpu/outputs/job-now/small.png"
        for _ in range(100):
            if not os.path.exists(gone):
                break
            time.sleep(0.02)
        assert not os.path.exists(gone)
        assert os.path.isfile(vol.path("cozygpu", "outputs", "job-now", "small.png"))  # this job's folder stays


def test_write_makes_the_folder_again_when_it_vanished():
    with _Volume(marker=MARKER) as vol:
        real_open, calls = open, []

        def flaky_open(path, mode="r", *a, **k):
            if ".part-" in str(path) and "w" in mode and not calls:
                calls.append(1)
                os.rmdir(os.path.dirname(path))  # as if another worker's housekeeping got there first
                raise FileNotFoundError(path)
            return real_open(path, mode, *a, **k)

        collectors.open = flaky_open  # module-level name wins over the builtin inside collectors
        try:
            out = _harvest({"big.png": LARGE}, job_id="job-5")
        finally:
            del collectors.open
        [item] = out["images"]
        assert item["type"] == "volume" and calls == [1]
        with real_open(vol.path("cozygpu", "outputs", "job-5", "big.png"), "rb") as f:
            assert f.read() == LARGE


def test_every_inline_output_of_a_job_gets_its_own_copy():
    with _Volume(marker=MARKER) as vol:
        out = _harvest({"a_00001_.png": b"first", "a_00002_.png": b"second"}, job_id="job-9")
        assert [i["volume_copy"]["key"] for i in out["images"]] == [
            "cozygpu/outputs/job-9/a_00001_.png",
            "cozygpu/outputs/job-9/a_00002_.png",
        ]
        assert sorted(os.listdir(vol.path("cozygpu", "outputs", "job-9"))) == ["a_00001_.png", "a_00002_.png"]
        with open(vol.path("cozygpu", "outputs", "job-9", "a_00002_.png"), "rb") as f:
            assert f.read() == b"second"


def test_marker_large_file_returns_volume_item_and_copies_file():
    with _Volume(marker=MARKER) as vol:
        out = _harvest({"big.png": LARGE}, job_id="job-42")
        [item] = out["images"]
        assert item == {
            "filename": "big.png",
            "type": "volume",
            "volume_id": "vol_abc123",
            "data_center": "US-KS-2",
            "key": "cozygpu/outputs/job-42/big.png",
            "size_bytes": THRESHOLD + 1,
        }
        # the key is relative to the mount and the file is byte-identical
        with open(vol.path(*item["key"].split("/")), "rb") as f:
            assert f.read() == LARGE
        assert os.listdir(vol.path("cozygpu", "outputs", "job-42")) == ["big.png"]  # no .part leftovers
        assert "errors" not in out


def test_malformed_marker_stays_base64():
    bad_markers = (
        "{not json",
        "",
        "[]",
        "null",
        '"vol_abc123"',
        json.dumps({"dataCenter": "US-KS-2"}),                       # no volumeId
        json.dumps({"volumeId": "vol_abc123"}),                      # no dataCenter
        json.dumps({"volumeId": "", "dataCenter": "US-KS-2"}),       # blank id
        json.dumps({"volumeId": 5, "dataCenter": "US-KS-2"}),        # wrong type
        json.dumps({"volumeId": "vol_abc123", "dataCenter": None}),
    )
    for raw in bad_markers:
        with _Volume(raw=raw) as vol:
            out = _harvest({"big.png": LARGE})
            [item] = out["images"]
            assert item["type"] == "base64", raw
            assert base64.b64decode(item["data"]) == LARGE, raw
            assert "errors" not in out, raw
            assert not os.path.exists(vol.outputs_root()), raw


# ---- edges around the required cases ----

def test_load_volume_marker_shape():
    with _Volume(marker=MARKER):
        assert collectors.load_volume_marker() == {"volume_id": "vol_abc123", "data_center": "US-KS-2"}
    with _Volume(marker={"volumeId": "  vol_x ", "dataCenter": " EU-RO-1 "}):
        assert collectors.load_volume_marker() == {"volume_id": "vol_x", "data_center": "EU-RO-1"}
    with _Volume():
        assert collectors.load_volume_marker() is None


def test_mixed_sizes_split_per_file():
    with _Volume(marker=MARKER) as vol:
        out = _harvest({"a.png": SMALL, "b.png": LARGE})
        assert {i["filename"]: i["type"] for i in out["images"]} == {"a.png": "base64", "b.png": "volume"}
        # the large one lives only on the volume; the small one is inline and has a copy beside it
        assert sorted(os.listdir(vol.path("cozygpu", "outputs", "job-1"))) == ["a.png", "b.png"]
        by_name = {i["filename"]: i for i in out["images"]}
        assert by_name["a.png"]["volume_copy"]["key"] == "cozygpu/outputs/job-1/a.png"
        assert "volume_copy" not in by_name["b.png"]


def test_marker_parsed_once_per_job():
    calls: list[int] = []
    orig = collectors.load_volume_marker
    collectors.load_volume_marker = lambda: calls.append(1) or orig()
    try:
        with _Volume(marker=MARKER):
            out = _harvest({"a.png": LARGE, "b.png": LARGE, "c.png": SMALL})
            assert [i["type"] for i in out["images"]] == ["volume", "volume", "base64"]
    finally:
        collectors.load_volume_marker = orig
    assert calls == [1]


def test_bucket_mode_is_unchanged_and_ignores_marker():
    with _Volume(marker=MARKER) as vol:
        up = FakeUploader()
        out = _harvest({"big.png": LARGE}, uploader=up)
        [item] = out["images"]
        assert item == {"filename": "big.png", "type": "s3_url", "data": "https://r2.example/job-1/big.png?sig"}
        assert up.uploaded == [("big.png", THRESHOLD + 1, "job-1", None)]
        assert not os.path.exists(vol.outputs_root())


def test_unmounted_volume_stays_base64():
    with _Volume() as vol:
        collectors.RUNPOD_VOLUME_DIR = vol.path("not-mounted")
        out = _harvest({"big.png": LARGE})
        assert out["images"][0]["type"] == "base64"


def test_volume_write_failure_falls_back_to_base64():
    with _Volume(marker=MARKER) as vol:
        # Make the outputs root a FILE so the directory cannot be created.
        with open(vol.outputs_root(), "wb") as f:
            f.write(b"")
        out = _harvest({"big.png": LARGE})
        [item] = out["images"]
        assert item["type"] == "base64"
        assert "volume_copy" not in item  # the write just failed: no second try for a copy
        assert base64.b64decode(item["data"]) == LARGE
        assert "errors" not in out


def test_output_filename_is_reduced_to_a_basename():
    with _Volume(marker=MARKER) as vol:
        out = _harvest({"sub/dir/big.png": LARGE})
        [item] = out["images"]
        assert item["type"] == "volume"
        assert item["filename"] == "big.png"
        assert item["key"] == "cozygpu/outputs/job-1/big.png"
        assert os.path.isfile(vol.path("cozygpu", "outputs", "job-1", "big.png"))


if __name__ == "__main__":
    failures = 0
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
