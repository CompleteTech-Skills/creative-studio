"""Offline admission checks for rendered multi-shot production scenes."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from test_production_render import fixture_project, track
from production_render import render_scene
from silent_video import source_from_production


class SilentVideoSceneAdmissionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = fixture_project(self.root / "project")
        self.fps = {"numerator": 24000, "denominator": 1001}
        self.bundle["project"]["render"].update(fps=self.fps, background="#f1ece6ff")
        scene = self.bundle["scenes"][0]
        second = self.bundle["shots"]["second"]
        second["camera"]["position"] = track((0, [4, 0]))
        scene["shots"].append(second)
        self.bundle["scenes"] = [scene]
        self.destination = self.root / "scene"
        self.rendered = render_scene(self.bundle, "scene-one", self.destination)

    def test_scene_admission_order_and_integrity(self):
        rendered = self.rendered
        self.assertEqual(rendered["kind"], "scene-render")
        self.assertNotEqual(rendered["frames"][0]["sha256"], rendered["frames"][6]["sha256"])
        source = source_from_production(self.destination)
        self.assertEqual(source["fps"], self.fps)
        expected = []
        for index, record in enumerate(rendered["frames"]):
            path = f"frames/{index:06d}.png"
            data = (self.destination / path).read_bytes()
            self.assertEqual(record["path"], path)
            expected.append({"index": index, "path": path, "bytes": len(data),
                             "sha256": hashlib.sha256(data).hexdigest()})
        self.assertEqual(source["frames"], expected)

        frame_paths = [self.destination / record["path"] for record in rendered["frames"]]
        manifests = [p for p in self.destination.rglob("render-manifest.json")]
        originals = {p: p.read_bytes() for p in manifests + frame_paths}
        for relative, mode in (("frames/000001.png", "changed"),
                               ("frames/000007.png", "missing")):
            with self.subTest(frame=relative, mode=mode):
                path = self.destination / relative
                original = originals[path]
                if mode == "changed":
                    path.write_bytes(original[:-1])
                else:
                    path.unlink()
                snapshot = {p: p.read_bytes() for p in manifests}
                other = {p: p.read_bytes() for p in frame_paths if p != path}
                with self.assertRaisesRegex(ValueError, "rendered frame missing or changed"):
                    source_from_production(self.destination)
                self.assertEqual({p: p.read_bytes() for p in manifests}, snapshot)
                self.assertEqual({p: p.read_bytes() for p in frame_paths if p != path}, other)
                path.write_bytes(original)
                self.assertEqual(source_from_production(self.destination), source)
