"""Read-only verification of retained OpenCAD build provenance."""
import copy
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import opencad_provenance as provenance
from rig_errors import RigError


class OpenCADProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        recipe = json.dumps({
            "schema_version": 1, "kind": "opencad-recipe", "id": "cube",
            "parameters": {"width": {"default": 2, "min": 1, "max": 4}},
            "operations": [{"id": "body", "op": "box", "width": {"param": "width"},
                            "depth": 2, "height": 2}], "result": "body",
        }, sort_keys=True, separators=(",", ":")).encode()
        # A minimal GLB 2.0 container with an empty JSON chunk.
        glb_json = b'{"asset":{"version":"2.0"}}'
        glb = struct.pack("<4sII", b"glTF", 2, 20 + len(glb_json))
        glb += struct.pack("<I4s", len(glb_json), b"JSON") + glb_json
        self.payloads = {"recipe.json": recipe, "source.scad": b"cube(2);\n",
                         "mesh.glb": glb}
        for path, payload in self.payloads.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

        def record(path):
            payload = self.payloads[path]
            return {"path": path, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

        self.receipt = {
            "schema_version": 1, "kind": "opencad-build", "id": "tiny",
            "version": "1.0.0", "spec": record("recipe.json"),
            "source": {"format": "scad", "file": record("source.scad")},
            "dependencies": [],
            "coordinates": {"source_basis": "right-handed-z-up", "unit": "mm",
                            "target": {"handedness": "right", "right": "+X", "up": "+Y",
                                       "forward": "+Z", "unit": "meter", "angles": "radian",
                                       "quaternion": "XYZW", "matrices": "column-vectors",
                                       "time": "second"}},
            "parameters": {"width": 2}, "tessellation": {"deflection": 0.1, "angular": 0.2},
            "tools": [{"name": "OpenSCAD", "version": "2025.01"}],
            "artifacts": [{"format": "glb", "file": record("mesh.glb")}],
            "parts": [{"id": "body", "name": "Body", "vertices": 8, "triangles": 12,
                       "bounds_m": {"minimum": [0, 0, 0], "maximum": [0.002, 0.002, 0.002]}}],
            "limits": {"file_bytes": 1024, "total_bytes": 4096, "files": 8,
                       "vertices": 100, "triangles": 100, "parts": 8,
                       "memory_bytes": 1024, "parameters": 8, "timeout_seconds": 30},
        }

    def test_snapshot_validates_real_recipe_and_glb_and_is_stable(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        first = provenance.snapshot_build(self.root, self.receipt)
        second = provenance.snapshot_build(self.root, self.receipt)
        self.assertEqual(first, second)
        self.assertEqual(first["parameters"], {"width": 2})
        self.assertEqual(first["tessellation"], {"deflection": 0.1, "angular": 0.2})
        self.assertEqual(first["tools"], self.receipt["tools"])
        self.receipt["parameters"]["width"] = 3
        self.assertEqual(first["parameters"], {"width": 2})
        self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_same_length_source_replacement_is_detected(self):
        baseline = provenance.snapshot_build(self.root, self.receipt)
        original = self.payloads["source.scad"]
        replacement = b"cube(3);\n"
        self.assertEqual(len(original), len(replacement))
        (self.root / "source.scad").write_bytes(replacement)
        result = provenance.status_build(self.root, self.receipt, baseline)
        self.assertEqual(result["status"], "stale")
        self.assertIn("source.scad", result["changed"])

    def test_receipt_file_declaration_change_is_content_change(self):
        baseline = provenance.snapshot_build(self.root, self.receipt)
        current = copy.deepcopy(self.receipt)
        current["source"]["file"]["sha256"] = "0" * 64
        result = provenance.status_build(self.root, current, baseline)
        self.assertEqual(result["status"], "stale")
        self.assertIn("source.scad", result["changed"])

    def test_parameter_only_change_is_settings(self):
        baseline = provenance.snapshot_build(self.root, self.receipt)
        current = copy.deepcopy(self.receipt)
        current["parameters"]["width"] = 3
        result = provenance.status_build(self.root, current, baseline)
        self.assertEqual(result["status"], "stale")
        self.assertEqual(result["settings"], ["parameters"])
        self.assertEqual(result["changed"], [])

    def test_changed_deflection_is_settings(self):
        baseline = provenance.snapshot_build(self.root, self.receipt)
        current = copy.deepcopy(self.receipt)
        current["tessellation"]["deflection"] = 0.15
        result = provenance.status_build(self.root, current, baseline)
        self.assertEqual(result["status"], "stale")
        self.assertEqual(result["settings"], ["tessellation"])

    def test_missing_artifact_is_reported_without_rewriting_it(self):
        baseline = provenance.snapshot_build(self.root, self.receipt)
        (self.root / "mesh.glb").unlink()
        result = provenance.status_build(self.root, self.receipt, baseline)
        self.assertEqual(result["status"], "stale")
        self.assertIn("mesh.glb", result["missing"])
        self.assertFalse((self.root / "mesh.glb").exists())

    def test_unsafe_receipt_paths_are_rejected(self):
        for unsafe in ("../outside.glb", "/absolute.glb", "nested/../../outside.glb"):
            with self.subTest(path=unsafe):
                bad = copy.deepcopy(self.receipt)
                bad["artifacts"][0]["file"]["path"] = unsafe
                with self.assertRaises(RigError):
                    provenance.snapshot_build(self.root, bad)


if __name__ == "__main__":
    unittest.main()
