"""Keep independent eyelid and validator-backed import tests in CI gates."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RigCICoverageTests(unittest.TestCase):
    def test_merged_gate_keeps_animation_and_interoperability_suites(self):
        tree = ast.parse((ROOT / 'scripts/test_rig_gate.py').read_text())
        groups = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'GROUPS'
                              for target in node.targets))
        for group, filename in (
            ('animation-ik', 'test_rig_loop_trim.py'),
            ('interoperability', 'test_rig_quantized_cubic_interpolation.py'),
            ('interoperability', 'test_rig_material_extension_import_roundtrip.py'),
            ('schema-math', 'test_rig_camera3d_lens_forward_oracle.py'),
            ('schema-math', 'test_rig_camera3d_shifted_orthographic_rays.py'),
            ('schema-math', 'test_rig_cinematics3d_masked_grade_composite.py'),
            ('schema-math', 'test_rig_terrain_drainage_confluence_regression.py'),
            ('schema-math', 'test_rig_robotics_sim_bridge_acceptance.py'),
            ('schema-math', 'test_rig_editor3d_commands.py'),
            ('schema-math', 'test_rig_vfx_volumetrics_acceptance.py'),
            ('interoperability', 'test_rig_continuity_rig_comparison.py'),
            ('interoperability', 'test_rig_continuity_landmark_distance_geometry.py'),
            ('studio-pack', 'test_rig_studio_pack_measurements.py'),
        ):
            with self.subTest(group=group, filename=filename):
                self.assertEqual(groups[group].count(filename), 1)

    def test_studio_pack_gate_runs_in_its_own_rig_job(self):
        workflow = (ROOT / '.github/workflows/rig-3d.yml').read_text()
        studio_pack = workflow.split('  studio-pack:', 1)[1].split('  artifact-integrity:', 1)[0]
        self.assertIn('python -m pip install -r requirements-rig-test.txt', studio_pack)
        self.assertIn('python scripts/test_rig_gate.py studio-pack', studio_pack)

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
