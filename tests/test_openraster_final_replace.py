"""Final OpenRaster replacement failure preserves the prior output."""
import errno
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from production_adapter import export_openraster


class OpenRasterFinalReplaceTests(unittest.TestCase):
    def test_failed_final_replace_preserves_destination_and_retry_is_pixel_exact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            render = root / "render"
            render.mkdir()
            layer_path = "layers/ink.png"
            frame_path = "frames/000000.png"
            (render / "layers").mkdir()
            (render / "frames").mkdir()

            layer_pixels = bytes((255, 20, 30, 255, 12, 80, 200, 128,
                                  0, 0, 0, 0, 40, 220, 90, 255))
            expected_image = Image.frombytes("RGBA", (2, 2), layer_pixels)
            layer_file = render / layer_path
            frame_file = render / frame_path
            expected_image.save(layer_file, format="PNG")
            expected_image.save(frame_file, format="PNG")

            def record(path):
                return {"path": path, "sha256": hashlib.sha256((render / path).read_bytes()).hexdigest()}

            manifest = {
                "kind": "shot-render",
                "status": "complete",
                "frame_count": 1,
                "fps": {"numerator": 1, "denominator": 1},
                "resolution": [2, 2],
                "settings": {"background": "#00000000"},
                "frames": [{"index": 0, **record(frame_path), "layers": [
                    {"id": "ink", **record(layer_path)}]}],
            }
            (render / "render-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            destination = root / "drawing.ora"
            previous_output = b"existing user drawing must survive"
            destination.write_bytes(previous_output)

            partial = destination.with_name(destination.name + ".partial")
            host_error = OSError(errno.EIO, os.strerror(errno.EIO), str(partial), None, str(destination))
            self.assertEqual(host_error.filename, str(partial))
            self.assertEqual(host_error.filename2, str(destination))
            original_replace = Path.replace

            def fail_final_replace(path, target):
                if path == partial and target == destination:
                    self.assertTrue(zipfile.is_zipfile(path))
                    with zipfile.ZipFile(path) as archive:
                        self.assertEqual(archive.read("mimetype"), b"image/openraster")
                        self.assertEqual(archive.read("data/layer0000.png"), layer_file.read_bytes())
                        self.assertEqual(archive.read("mergedimage.png"), frame_file.read_bytes())
                        with archive.open("mergedimage.png") as member:
                            with Image.open(member) as merged:
                                self.assertEqual(merged.convert("RGBA").tobytes(), layer_pixels)
                    raise host_error
                return original_replace(path, target)

            with patch.object(Path, "replace", fail_final_replace):
                try:
                    export_openraster(render, 0, destination)
                except ValueError as error:
                    self.assertIn("OpenRaster export cannot access a file", str(error))
                    self.assertIn(os.strerror(errno.EIO), str(error))
                    formatted = traceback.format_exc()
                    chain, pending, seen = [], [error], set()
                    while pending:
                        link = pending.pop()
                        if link is None or id(link) in seen:
                            continue
                        seen.add(id(link))
                        chain.append(link)
                        pending.extend((link.__cause__, link.__context__))
                    self.assertNotIn(host_error, chain)
                    self.assertFalse(any(isinstance(link, OSError) for link in chain))
                    for text in [formatted, *(str(link) for link in chain)]:
                        self.assertNotIn(str(root), text)
                else:
                    self.fail("expected the final replacement error to be translated")

            self.assertEqual(destination.read_bytes(), previous_output)
            receipt = export_openraster(render, 0, destination)
            self.assertTrue(receipt["roundtrip"]["pixel_exact"])
            with zipfile.ZipFile(destination) as archive:
                with archive.open("mergedimage.png") as member:
                    with Image.open(member) as merged:
                        self.assertEqual(merged.convert("RGBA").tobytes(), layer_pixels)
                with archive.open("data/layer0000.png") as member:
                    with Image.open(member) as layer:
                        self.assertEqual(layer.convert("RGBA").tobytes(), layer_pixels)
            expected_image.close()


if __name__ == "__main__":
    unittest.main()
