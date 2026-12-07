"""CozyGPU volume mode of the TRELLIS.2 worker (trainers/trellis2-4b/cozy.py). Pure Python: python3 tests/test_trellis2_cozy.py"""
import base64
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "trainers", "trellis2-4b"))
import cozy  # noqa: E402


class CozyInputs(unittest.TestCase):
    def test_sources_inline_and_volume_by_position(self):
        src = cozy.picture_sources({
            "images": [{"node_id": "picture", "input_field": "1", "name": "b.png", "image": "QUJD"}],
            "volume_inputs": [{"node_id": "picture", "input_field": "0", "key": "cozygpu/inputs/abc.png"}],
        })
        self.assertEqual(src, {0: ("volume", "cozygpu/inputs/abc.png"), 1: ("inline", "QUJD")})

    def test_refuses_duplicates_and_escapes(self):
        with self.assertRaises(cozy.CozyInputError):
            cozy.picture_sources({"images": [{"input_field": "0", "image": "QQ=="}, {"input_field": "0", "image": "QQ=="}]})
        with self.assertRaises(cozy.CozyInputError):
            cozy.picture_sources({"volume_inputs": [{"input_field": "0", "key": "../etc/passwd"}]})
        with self.assertRaises(cozy.CozyInputError):
            cozy.picture_sources({"volume_inputs": [{"input_field": "0", "key": "/abs"}]})

    def test_fetch_inline_data_uri_and_volume(self):
        with tempfile.TemporaryDirectory() as d:
            vol = os.path.join(d, "vol")
            os.makedirs(os.path.join(vol, "cozygpu", "inputs"))
            with open(os.path.join(vol, "cozygpu", "inputs", "x.png"), "wb") as f:
                f.write(b"volume-bytes")
            sources = {0: ("inline", "data:image/png;base64," + base64.b64encode(b"inline-bytes").decode()),
                       1: ("volume", "cozygpu/inputs/x.png")}
            a, b = os.path.join(d, "a"), os.path.join(d, "b")
            cozy.fetch_picture("cozy:0", sources, a, volume_dir=vol)
            cozy.fetch_picture("cozy:1", sources, b, volume_dir=vol)
            self.assertEqual(open(a, "rb").read(), b"inline-bytes")
            self.assertEqual(open(b, "rb").read(), b"volume-bytes")
            with self.assertRaises(cozy.CozyInputError):
                cozy.fetch_picture("cozy:2", sources, a, volume_dir=vol)
            with self.assertRaises(cozy.CozyInputError):
                cozy.fetch_picture("cozy:1", {1: ("volume", "cozygpu/inputs/missing.png")}, a, volume_dir=vol)


class CozyOutputs(unittest.TestCase):
    def test_marker_and_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            vol = os.path.join(d, "vol")
            os.makedirs(vol)
            self.assertIsNone(cozy.load_volume_marker(vol))
            with open(os.path.join(vol, cozy.VOLUME_MARKER_FILENAME), "w") as f:
                json.dump({"volumeId": "v1", "dataCenter": "US-KS-2", "app": "cozygpu"}, f)
            marker = cozy.load_volume_marker(vol)
            self.assertEqual(marker, {"volume_id": "v1", "data_center": "US-KS-2"})
            small = os.path.join(d, "t.mp4")
            with open(small, "wb") as f:
                f.write(b"x" * 10)
            item = cozy.output_item(small, "t.mp4", "job1", marker, volume_dir=vol, threshold=100)
            self.assertEqual(item["type"], "base64")
            self.assertEqual(base64.b64decode(item["data"]), b"x" * 10)
            big = os.path.join(d, "m.glb")
            with open(big, "wb") as f:
                f.write(b"y" * 200)
            item = cozy.output_item(big, "m.glb", "job1", marker, volume_dir=vol, threshold=100)
            self.assertEqual(item, {"filename": "m.glb", "type": "volume", "volume_id": "v1", "data_center": "US-KS-2",
                                    "key": "cozygpu/outputs/job1/m.glb", "size_bytes": 200})
            self.assertEqual(open(os.path.join(vol, item["key"]), "rb").read(), b"y" * 200)
            # No marker: everything inline.
            item = cozy.output_item(big, "m.glb", "job2", None, volume_dir=vol, threshold=100)
            self.assertEqual(item["type"], "base64")


if __name__ == "__main__":
    unittest.main()
