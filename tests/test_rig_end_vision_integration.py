"""Offline mechanical and animated GLB acceptance for the end-vision demo."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'demonstrate_end_vision.py'
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_gltf import read_gltf


class EndVisionIntegrationTests(unittest.TestCase):
    def run_demo(self, destination):
        return subprocess.run([sys.executable, str(SCRIPT), '--destination', str(destination)],
                              cwd=ROOT, capture_output=True, text=True, check=True)

    def test_mechanical_animated_glb_has_reopen_measurements_and_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'end-vision'
            self.run_demo(destination)
            receipt = json.loads((destination / 'acceptance.json').read_text(encoding='utf-8'))

            self.assertEqual(receipt['schema_version'], 1)
            for key in ('stages', 'artifacts', 'measurements', 'commands', 'capabilities', 'limits'):
                self.assertIn(key, receipt)
            self.assertTrue(receipt['commands'])
            self.assertTrue(receipt['limits'])

            stages = receipt['stages']
            for stage in ('opencad', 'cad_kinematics', 'rig', 'lookdev', 'animated_glb',
                          'reopen_measurement', 'negative_case'):
                self.assertEqual(stages[stage]['status'], 'passed', stage)
            self.assertTrue(stages['negative_case']['rejected'])
            capabilities = receipt['capabilities']
            for unavailable in ('usd', 'sprite_production', 'external_verification'):
                self.assertIn(unavailable, capabilities)
                self.assertFalse(capabilities[unavailable]['available'])

            artifacts = receipt['artifacts']
            glb = next(item for key, item in artifacts.items() if key.endswith('.glb'))
            glb_path = destination / glb['path']
            self.assertTrue(glb_path.is_file())
            self.assertEqual(hashlib.sha256(glb_path.read_bytes()).hexdigest(), glb['sha256'])
            gltf = read_gltf(glb_path)
            self.assertTrue(gltf.json.get('animations'))
            materials = gltf.json.get('materials', [])
            self.assertGreaterEqual(len(materials), 2)
            factors = [material.get('pbrMetallicRoughness') for material in materials]
            self.assertNotEqual(factors[0], factors[1])
            slots = {primitive.get('material') for mesh in gltf.json.get('meshes', [])
                     for primitive in mesh.get('primitives', [])}
            self.assertGreaterEqual(len(slots), 2)

            mtlx = [item for key, item in artifacts.items() if key.endswith('.mtlx')]
            self.assertGreaterEqual(len(mtlx), 2)
            for artifact in mtlx:
                data = (destination / artifact['path']).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), artifact['sha256'])
                self.assertIn(b'<standard_surface', data)

            measures = receipt['measurements']
            self.assertGreater(measures['moving_vertex']['displacement'], 0)
            self.assertLessEqual(measures['stationary_pivot']['max_error'], 1e-6)
            self.assertGreaterEqual(len(measures['keyed_times']), 2)
            self.assertTrue(measures['material_slots'])

    def test_destination_must_be_new(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'existing'
            destination.mkdir()
            sentinel = destination / 'keep.txt'
            sentinel.write_text('retained', encoding='utf-8')
            result = subprocess.run([sys.executable, str(SCRIPT), '--destination', str(destination)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'retained')


if __name__ == '__main__':
    unittest.main()
