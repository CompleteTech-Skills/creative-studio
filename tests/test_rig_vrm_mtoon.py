import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vrm_mtoon import serialize_mtoon_material


class MToonMaterialTests(unittest.TestCase):
    def test_delivery_discovery_without_checkout_root_on_path(self):
        root = Path(__file__).resolve().parents[1]
        probe = '''
import sys, unittest
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "scripts"))
sys.path.insert(0, str(root / "tests"))
loader = unittest.TestLoader()
suite = loader.discover(str(root / "tests"), pattern="test_rig_vrm_mtoon.py")
assert not loader.errors, loader.errors
assert suite.countTestCases() >= 6, suite.countTestCases()
'''
        result = subprocess.run([sys.executable, '-I', '-c', probe, str(root)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_complete_material_and_input_isolation(self):
        material = {"name": "toon", "pbrMetallicRoughness": {"roughnessFactor": 0.5},
                    "extensions": {"OTHER_extension": {"value": [1]}}}
        controls = {"shadeColorFactor": [0.1, 0.2, 0.3], "shadingShiftFactor": -0.5,
                    "shadingToonyFactor": 0.7, "giEqualizationFactor": 0.4,
                    "matcapFactor": [1, 0, 0.5], "parametricRimColorFactor": [0, 1, 0],
                    "outlineWidthMode": "worldCoordinates", "outlineWidthFactor": 0.02,
                    "outlineColorFactor": [0.2, 0.1, 0]}
        before = copy.deepcopy((material, controls))
        result = serialize_mtoon_material(material, controls)
        self.assertEqual(result["extensions"]["VRMC_materials_mtoon"],
                         {"specVersion": "1.0", **controls})
        self.assertEqual(result["extensions"]["OTHER_extension"], {"value": [1]})
        result["extensions"]["OTHER_extension"]["value"].append(2)
        result["extensions"]["VRMC_materials_mtoon"]["shadeColorFactor"][0] = 1
        self.assertEqual((material, controls), before)

    def test_no_outline_and_deterministic_json_round_trip(self):
        result = serialize_mtoon_material({}, {"outlineWidthMode": "none"})
        self.assertEqual(result, {"extensions": {"VRMC_materials_mtoon":
                                                  {"specVersion": "1.0", "outlineWidthMode": "none"}}})
        encoded = json.dumps(result, sort_keys=True, allow_nan=False)
        self.assertEqual(encoded, json.dumps(json.loads(encoded), sort_keys=True, allow_nan=False))
        self.assertEqual(serialize_mtoon_material({}, {}), serialize_mtoon_material({}, {}))

    def test_exact_boundaries_and_modes(self):
        for value in (-1, 1):
            serialize_mtoon_material({}, {"shadingShiftFactor": value})
        for value in (0, 1):
            serialize_mtoon_material({}, {"shadeColorFactor": [value] * 3,
                "matcapFactor": [value] * 3, "parametricRimColorFactor": [value] * 3,
                "outlineColorFactor": [value] * 3, "shadingToonyFactor": value,
                "giEqualizationFactor": value, "outlineWidthFactor": value})
        for mode in ("none", "worldCoordinates", "screenCoordinates"):
            serialize_mtoon_material({}, {"outlineWidthMode": mode})

    def test_shading_shift_accepts_unbounded_finite_values(self):
        for value in (-2.0, -1.01, 1.01, 2.0):
            with self.subTest(value=value):
                result = serialize_mtoon_material({}, {"shadingShiftFactor": value})
                self.assertEqual(result["extensions"]["VRMC_materials_mtoon"]
                                 ["shadingShiftFactor"], value)

    def test_invalid_controls(self):
        bad = [{"shadeColorFactor": [1, 2]}, {"shadeColorFactor": [0, 0, 0, 0]},
               {"shadeColorFactor": "red"}, {"matcapFactor": [0, float('nan'), 1]},
               {"outlineColorFactor": [-0.1, 0, 0]}, {"parametricRimColorFactor": [0, 0, 1.1]},
               {"shadingShiftFactor": float('nan')}, {"shadingShiftFactor": float('inf')},
               {"shadingShiftFactor": float('-inf')}, {"shadingShiftFactor": True},
               {"shadingToonyFactor": 1.01},
               {"giEqualizationFactor": float('inf')}, {"outlineWidthFactor": -0.01},
               {"outlineWidthFactor": True}, {"outlineWidthMode": "screen"},
               {"shadingToonyFacotr": 0.5}, {"specVersion": "1.0"}]
        for controls in bad:
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                serialize_mtoon_material({}, controls)

    def test_invalid_material_structure(self):
        for material in (None, [], {"extensions": []}, {"extensions": None}):
            with self.subTest(material=material), self.assertRaises(ValueError):
                serialize_mtoon_material(material, {})


if __name__ == '__main__':
    unittest.main()
