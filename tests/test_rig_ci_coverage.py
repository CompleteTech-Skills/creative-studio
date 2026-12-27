"""Keep focused rig and Editor3D tests in CI gates."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RigCICoverageTests(unittest.TestCase):
    def test_browser_gate_runs_editor3d_node_tests_after_install(self):
        workflow = (ROOT / '.github/workflows/rig-3d.yml').read_text()
        browser = workflow.split('  browser:', 1)[1].split('  demonstrations:', 1)[0]
        install = browser.index('npm ci --ignore-scripts --prefix tools/rig')
        for name in ('editor3d_orthographic_resize.mjs', 'editor3d_pbr_defaults.mjs'):
            with self.subTest(name=name):
                self.assertGreater(browser.find(f'- run: node tests/{name}'), install)

    def test_animation_gate_runs_both_independent_eyelid_tests(self):
        workflow = (ROOT / '.github/workflows/rig-3d.yml').read_text()
        animation = workflow.split('  animation-ik:', 1)[1].split('  interchange:', 1)[0]
        for name in ('test_rig_eyelid_exact_neutral.py', 'test_rig_eyelid_local_pitch.py'):
            with self.subTest(name=name):
                self.assertIn(f'tests/independent/{name}', animation)
        self.assertIn('PYTHONPATH: scripts:tests', animation)

    def test_interchange_gate_runs_validator_backed_import_tests(self):
        workflow = (ROOT / '.github/workflows/rig-3d.yml').read_text()
        interchange = workflow.split('  interchange:', 1)[1].split('  blender:', 1)[0]
        self.assertIn('npm ci --ignore-scripts --prefix tools/rig', interchange)
        self.assertIn('test -f tools/rig/node_modules/gltf-validator/package.json', interchange)
        self.assertIn('test_model3d_mesh_import.NormalizedCanonicalImportTests', interchange)


if __name__ == '__main__':
    unittest.main()
