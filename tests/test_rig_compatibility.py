import hashlib
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
FROZEN={
 'profiles/codex-v1.json':'f4e0279f8634ea53ef544ecb49b9a71ec2565c61ec5b8e63163ecc5ead478a6b',
 'profiles/profile.schema.json':'afba01bc16c4f6c297d1b95b62803c7a5b989e0fa9b967c33e5d50471091163c',
 'assets/playback.js':'9aa7d5228de0a57cd443b70c14b160cb22238d21a861a0fb06f6b4bcc6ccbc79',
 'state-library/catalog.json':'970139db7291c4233ef75e37ffd6abe0385c8f165dd37b339326a4e8647f3de9'}


class RigCompatibilityTests(unittest.TestCase):
    def test_merge_preserves_glare_outliner_and_shifted_ray_gate_entries(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        for filename, expected in (
            ('test_rig_camera3d_shifted_orthographic_rays.py', 'schema-math'),
            ('test_rig_editor3d_outliner.py', 'schema-math'),
            ('test_rig_cinematics3d_glare.py', 'schema-math'),
            ('test_rig_cinematics3d_masked_grade_composite.py', 'schema-math'),
            ('test_rig_continuity_rig_comparison.py', 'interoperability'),
        ):
            with self.subTest(filename=filename):
                self.assertEqual(
                    [gate for gate, files in groups.items() for name in files if name == filename],
                    [expected],
                )
        patterns = self._gate_patterns('schema-math')
        for filename in (
            'test_rig_camera3d_shifted_orthographic_rays.py',
            'test_rig_editor3d_outliner.py',
            'test_rig_cinematics3d_glare.py',
        ):
            with self.subTest(discovered=filename):
                self.assertEqual(patterns.count(filename), 1)

    def test_cinematics3d_glare_and_editor3d_outliner_run_only_in_schema_math(self):
        from unittest.mock import patch

        pairs = (
            ('test_rig_cinematics3d_glare.py', 'test_cinematics3d_glare.py'),
            ('test_rig_editor3d_outliner.py', 'test_editor3d_outliner.py'),
        )
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            modules_2d = regression_modules('2d')
            modules_all = regression_modules('all')
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        compat_patterns = self._gate_patterns('compatibility')
        schema_patterns = self._gate_patterns('schema-math')

        for name, old_name in pairs:
            with self.subTest(module=name):
                self.assertTrue((ROOT / 'tests' / name).is_file())
                self.assertFalse((ROOT / 'tests' / old_name).exists())
                self.assertNotIn(name, modules_2d)
                self.assertNotIn(old_name, modules_2d)
                self.assertIn(name, modules_all)
                self.assertEqual([gate for gate, files in groups.items() for file in files if file == name],
                                 ['schema-math'])
                self.assertEqual(schema_patterns.count(name), 1)
                self.assertNotIn(name, compat_patterns)
                self.assertNotIn(old_name, compat_patterns)

    def test_lookdev_shot_evaluation_is_discovered_only_by_lookdev(self):
        from unittest.mock import patch

        name = 'test_rig_lookdev_shot_evaluation.py'
        old_name = 'test_lookdev_shot_evaluation.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            modules_2d = regression_modules('2d')
            modules_all = regression_modules('all')
        self.assertTrue((ROOT / 'tests' / name).is_file())
        self.assertFalse((ROOT / 'tests' / old_name).exists())
        self.assertIn(ROOT / 'tests' / name, (ROOT / 'tests').glob('*lookdev*py'))
        self.assertIn(name, modules_all)
        compat_patterns = self._gate_patterns('compatibility')
        for filename in (name, old_name):
            self.assertNotIn(filename, modules_2d)
            self.assertNotIn(filename, compat_patterns)

    def test_merge_preserves_camera_editor_and_landmark_gate_entries(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        for filename, expected in (
            ('test_rig_camera3d_shifted_orthographic_rays.py', 'schema-math'),
            ('test_rig_cinematics3d_masked_grade_composite.py', 'schema-math'),
            ('test_rig_terrain_drainage_confluence_regression.py', 'schema-math'),
            ('test_rig_editor3d_commands.py', 'schema-math'),
            ('test_rig_continuity_landmark_distance_geometry.py', 'interoperability'),
        ):
            with self.subTest(filename=filename):
                self.assertEqual(
                    [gate for gate, files in groups.items() for name in files if name == filename],
                    [expected],
                )
        patterns = self._gate_patterns('schema-math')
        for filename in (
            'test_rig_camera3d_shifted_orthographic_rays.py',
            'test_rig_cinematics3d_masked_grade_composite.py',
            'test_rig_terrain_drainage_confluence_regression.py',
        ):
            with self.subTest(discovered=filename):
                self.assertEqual(patterns.count(filename), 1)

    def test_masked_grade_composite_runs_only_in_schema_math(self):
        from unittest.mock import patch

        name = 'test_rig_cinematics3d_masked_grade_composite.py'
        old_name = 'test_cinematics3d_masked_grade_composite.py'

        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertTrue((ROOT / 'tests' / name).is_file())
            self.assertNotIn(name, regression_modules('2d'))
            self.assertNotIn(old_name, regression_modules('2d'))
            self.assertIn(name, regression_modules('all'))
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        self.assertEqual([gate for gate, files in groups.items() for file in files if file == name], ['schema-math'])

        patterns = self._gate_patterns('compatibility')
        self.assertNotIn(name, patterns)
        self.assertNotIn(old_name, patterns)

    def test_drainage_confluence_runs_only_in_schema_math(self):
        from unittest.mock import patch

        name = 'test_rig_terrain_drainage_confluence_regression.py'
        old_name = 'test_terrain_drainage_confluence_regression.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertTrue((ROOT / 'tests' / name).is_file())
            self.assertNotIn(old_name, regression_modules('2d'))
            self.assertNotIn(name, regression_modules('2d'))
            self.assertIn(name, regression_modules('all'))
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        self.assertEqual([gate for gate, files in groups.items() if name in files], ['schema-math'])
        self.assertEqual(groups['schema-math'].count(name), 1)

        patterns = self._gate_patterns('compatibility')
        self.assertNotIn(name, patterns)
        self.assertNotIn(old_name, patterns)

    def test_schema_math_discovers_drainage_and_volumetrics_once(self):
        patterns = self._gate_patterns('schema-math')
        for name in ('test_rig_terrain_drainage_confluence_regression.py',
                     'test_rig_vfx_volumetrics_acceptance.py',
                     'test_rig_editor3d_commands.py'):
            with self.subTest(module=name):
                self.assertEqual(patterns.count(name), 1)

    def _gate_patterns(self, gate):
        from unittest.mock import patch

        with patch.object(sys, 'path', list(sys.path)), \
             patch.object(sys, 'argv', ['test_rig_gate.py', gate]), \
             patch.object(unittest.defaultTestLoader, 'discover', return_value=unittest.TestSuite()) as discover, \
             patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'), run_name='__main__')
        self.assertEqual(result.exception.code, 0)
        return [call.kwargs['pattern'] for call in discover.call_args_list]

    def test_continuity_landmark_distance_runs_only_in_interoperability(self):
        from unittest.mock import patch

        name = 'test_rig_continuity_landmark_distance_geometry.py'
        old_name = 'test_continuity_landmark_distance_geometry.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertTrue((ROOT / 'tests' / name).is_file())
            self.assertFalse((ROOT / 'tests' / old_name).exists())
            self.assertNotIn(name, regression_modules('2d'))
            self.assertNotIn(old_name, regression_modules('2d'))
            self.assertIn(name, regression_modules('all'))
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        matches = [gate for gate, files in groups.items() for file in files if file == name]
        self.assertEqual(matches, ['interoperability'])

        patterns = []
        with patch.object(sys, 'path', list(sys.path)), \
             patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
             patch.object(unittest.defaultTestLoader, 'discover', side_effect=lambda *a, **kw: patterns.append(kw['pattern']) or unittest.TestSuite()), \
             patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'), run_name='__main__')
        self.assertEqual(result.exception.code, 0)
        self.assertNotIn(name, patterns)
        self.assertNotIn(old_name, patterns)

    def _assert_3d_regression_runs_only_in_schema_math(self, name, old_name):
        from unittest.mock import patch

        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertTrue((ROOT / 'tests' / name).is_file())
            self.assertFalse((ROOT / 'tests' / old_name).exists())
            self.assertNotIn(name, regression_modules('2d'))
            self.assertNotIn(old_name, regression_modules('2d'))
            self.assertIn(name, regression_modules('all'))
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        matches = [gate for gate, files in groups.items() for file in files if file == name]
        self.assertEqual(matches, ['schema-math'])

        for gate, expected_count in (('schema-math', 1), ('compatibility', 0)):
            with (
                self.subTest(gate=gate),
                patch.object(sys, 'path', sys.path.copy()),
                patch.object(sys, 'argv', ['test_rig_gate.py', gate]),
                patch.object(unittest.defaultTestLoader, 'discover', return_value=unittest.TestSuite()) as discover,
                patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()),
            ):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'), run_name='__main__')
                self.assertEqual(result.exception.code, 0)
                patterns = [call.kwargs['pattern'] for call in discover.call_args_list]
                self.assertEqual(patterns.count(name), expected_count)
                self.assertNotIn(old_name, patterns)

    def test_shifted_orthographic_rays_runs_only_in_schema_math(self):
        self._assert_3d_regression_runs_only_in_schema_math(
            'test_rig_camera3d_shifted_orthographic_rays.py',
            'test_camera3d_shifted_orthographic_rays.py',
        )

    def test_lens_forward_oracle_runs_only_in_schema_math(self):
        self._assert_3d_regression_runs_only_in_schema_math(
            'test_rig_camera3d_lens_forward_oracle.py',
            'test_scene_lens_forward_oracle.py',
        )

    def test_pointcloud_nearest_regression_is_only_in_model3d_discovery(self):
        from unittest.mock import patch

        name = 'test_model3d_pointcloud_nearest_block_regression.py'
        old_name = 'test_pointcloud_nearest_block_regression.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertIn(name, [path.name for path in (ROOT / 'tests').glob('test_model3d_*.py')])
            self.assertIn(name, regression_modules('all'))
            self.assertNotIn(name, regression_modules('2d'))
            self.assertNotIn(old_name, regression_modules('2d'))

    def test_stereo_acceptance_runs_only_in_schema_math(self):
        from unittest.mock import patch

        name = 'test_rig_camera3d_vr360_acceptance.py'
        old_name = 'test_camera3d_vr360_acceptance.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertTrue((ROOT / 'tests' / name).is_file())
            self.assertNotIn(name, regression_modules('2d'))
            self.assertNotIn(old_name, regression_modules('2d'))
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        self.assertEqual(groups['schema-math'].count(name), 1)
        self.assertIn(name, regression_modules('all'))

        patterns = []
        with patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
             patch.object(unittest.defaultTestLoader, 'discover', side_effect=lambda *a, **kw: patterns.append(kw['pattern']) or unittest.TestSuite()), \
             patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'), run_name='__main__')
        self.assertEqual(result.exception.code, 0)
        self.assertNotIn(name, patterns)
        self.assertNotIn(old_name, patterns)

    def test_material_extension_roundtrip_runs_only_in_interoperability(self):
        from unittest.mock import patch
        from verify_public_delivery import regression_modules

        name = 'test_rig_material_extension_import_roundtrip.py'
        old_name = 'test_material_extension_import_roundtrip.py'
        self.assertTrue((ROOT / 'tests' / name).is_file())
        self.assertNotIn(name, regression_modules('2d'))
        self.assertNotIn(old_name, regression_modules('2d'))
        self.assertIn(name, regression_modules('all'))
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        self.assertEqual([gate for gate, files in groups.items() for file in files if file == name],
                         ['interoperability'])
        patterns = []
        with patch.object(sys, 'path', list(sys.path)), \
             patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
             patch.object(unittest.defaultTestLoader, 'discover', side_effect=lambda *a, **kw: patterns.append(kw['pattern']) or unittest.TestSuite()), \
             patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'), run_name='__main__')
        self.assertEqual(result.exception.code, 0)
        self.assertNotIn(name, patterns)
        self.assertNotIn(old_name, patterns)

    def test_optional_3d_tests_stay_out_of_2d_discovery(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        from verify_public_delivery import regression_modules
        name = 'test_rig_lookdev_scopes.py'
        self.assertIn(ROOT / 'tests' / name, list((ROOT / 'tests').glob('*lookdev*py')))
        self.assertNotIn(name, regression_modules('2d'))
        self.assertNotIn('test_lookdev_scopes.py', regression_modules('2d'))
        deviation = 'test_model3d_cad_tolerance_perturb.py'
        self.assertIn(ROOT / 'tests' / deviation, list((ROOT / 'tests').glob('test_model3d_*.py')))
        self.assertNotIn(deviation, regression_modules('2d'))
        self.assertNotIn('test_cad_tolerance_perturb.py', regression_modules('2d'))
        code = '''import runpy, sys, unittest
from unittest.mock import patch
sys.argv = ['test_rig_gate.py', 'compatibility']
patterns = []
with patch.object(unittest.defaultTestLoader, 'discover', side_effect=lambda *a, **kw: patterns.append(kw['pattern']) or unittest.TestSuite()), patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
 try: runpy.run_path('scripts/test_rig_gate.py', run_name='__main__')
 except SystemExit as exc: assert exc.code == 0
assert 'test_cad_tolerance_perturb.py' not in patterns
assert 'test_model3d_cad_tolerance_perturb.py' not in patterns
assert 'test_lookdev_scopes.py' not in patterns
assert 'test_rig_lookdev_scopes.py' not in patterns
'''
        process = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def test_lookdev_material_export_is_discovered_only_outside_2d(self):
        from unittest.mock import patch

        name = 'test_rig_lookdev_material_export.py'
        old_name = 'test_lookdev_material_export.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertIn(ROOT / 'tests' / name, (ROOT / 'tests').glob('*lookdev*py'))
            self.assertIn(name, regression_modules('all'))
            self.assertNotIn(name, regression_modules('2d'))
            self.assertNotIn(old_name, regression_modules('2d'))

    def test_mipmap_oracle_is_discovered_only_by_lookdev(self):
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT / 'scripts'))
        import test_rig_gate
        from verify_public_delivery import regression_modules

        name = 'test_rig_lookdev_mipmap_alpha_oracle.py'
        old_name = 'test_lookdev_mipmap_alpha_oracle.py'
        self.assertIn(ROOT / 'tests' / name, (ROOT / 'tests').glob('*lookdev*py'))
        self.assertIn(name, regression_modules('all'))
        for filename in (name, old_name):
            self.assertNotIn(filename, regression_modules('2d'))
        patterns = []
        with patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
             patch.object(unittest.defaultTestLoader, 'discover', side_effect=lambda *a, **kw: patterns.append(kw['pattern']) or unittest.TestSuite()), \
             patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            self.assertEqual(test_rig_gate.main(), 0)
        for filename in (name, old_name):
            self.assertNotIn(filename, patterns)

    def test_schema_math_includes_material_and_track_contracts_once(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        for filename in (
            'test_rig_pbr_library_contracts.py',
            'test_rig_scene3d_track_conversion.py',
            'test_animation3d_poses.py',
        ):
            self.assertEqual(groups['schema-math'].count(filename), 1, filename)

    def test_schema_math_discovers_masked_grade_and_volumetrics_once(self):
        from unittest.mock import patch

        gate = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))
        with patch.object(sys, 'path', list(sys.path)), \
             patch.object(sys, 'argv', ['test_rig_gate.py', 'schema-math']), \
             patch.object(unittest.defaultTestLoader, 'discover', return_value=unittest.TestSuite()) as discover, \
             patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            self.assertEqual(gate['main'](), 0)
        patterns = [call.kwargs['pattern'] for call in discover.call_args_list]
        for filename in ('test_rig_cinematics3d_masked_grade_composite.py',
                         'test_rig_terrain_drainage_confluence_regression.py',
                         'test_rig_vfx_volumetrics_acceptance.py',
                         'test_rig_editor3d_commands.py'):
            self.assertEqual(patterns.count(filename), 1, filename)

    def test_schema_math_preserves_vrm_and_volume_coverage(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        for filename in ('test_rig_vrm_humanoid.py', 'test_rig_vfx_volume_fields.py'):
            self.assertEqual(groups['schema-math'].count(filename), 1, filename)

    def test_mjcf_jpeg_stereo_and_nla_each_run_in_one_gate(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        for gate, filename in (
            ('schema-math', 'test_rig_robotics_mjcf_sdf.py'),
            ('skinning', 'test_rig_jpeg_work.py'),
            ('schema-math', 'test_rig_camera3d_vr360_acceptance.py'),
            ('animation-ik', 'test_rig_nla_evaluator.py'),
        ):
            with self.subTest(filename=filename):
                matches = [name for name, files in groups.items() for file in files if file == filename]
                self.assertEqual(matches, [gate])

    def test_skinning_runs_load_limits_and_jpeg_work_once(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        for filename in ('test_rig_load_limits.py', 'test_rig_jpeg_work.py'):
            self.assertEqual(groups['skinning'].count(filename), 1, filename)

    def test_volume_density_runs_only_with_numpy(self):
        from unittest.mock import patch

        validation = 'test_vfx_volume_fields.py'
        density = 'test_rig_vfx_volume_fields.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from test_rig_gate import GROUPS
            from verify_public_delivery import regression_modules

            delivery = regression_modules('2d')
            self.assertIn(validation, delivery)
            self.assertNotIn(density, delivery)
            self.assertEqual(GROUPS['schema-math'].count(density), 1)
            checks = runpy.run_path(str(ROOT / 'tests' / validation))
            self.assertIn('ValidationTests', checks)
            self.assertNotIn('DensityTests', checks)
            self.assertIn('DensityTests', runpy.run_path(str(ROOT / 'tests' / density)))

    def test_volumetrics_acceptance_runs_only_in_schema_math(self):
        self._assert_3d_regression_runs_only_in_schema_math(
            'test_rig_vfx_volumetrics_acceptance.py',
            'test_vfx_volumetrics_acceptance.py',
        )

    def test_acoustic_and_editor_commands_share_schema_math(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        for filename in ('test_rig_acoustic_raytrace.py', 'test_rig_editor3d_commands.py'):
            with self.subTest(filename=filename):
                self.assertEqual(groups['schema-math'].count(filename), 1)

    def test_acoustic_and_drainage_confluence_share_schema_math(self):
        patterns = self._gate_patterns('schema-math')
        for filename in (
            'test_rig_acoustic_raytrace.py',
            'test_rig_terrain_drainage_confluence_regression.py',
        ):
            with self.subTest(filename=filename):
                self.assertEqual(patterns.count(filename), 1)

    def test_acoustic_and_masked_grade_share_schema_math(self):
        patterns = self._gate_patterns('schema-math')
        for filename in (
            'test_rig_acoustic_raytrace.py',
            'test_rig_cinematics3d_masked_grade_composite.py',
        ):
            with self.subTest(filename=filename):
                self.assertEqual(patterns.count(filename), 1)

    def test_acoustic_and_shifted_rays_share_schema_math(self):
        patterns = self._gate_patterns('schema-math')
        for filename in (
            'test_rig_acoustic_raytrace.py',
            'test_rig_camera3d_shifted_orthographic_rays.py',
        ):
            with self.subTest(filename=filename):
                self.assertEqual(patterns.count(filename), 1)

    def test_acoustic_and_robotics_sim_bridge_share_schema_math(self):
        patterns = self._gate_patterns('schema-math')
        for filename in (
            'test_rig_acoustic_raytrace.py',
            'test_rig_robotics_sim_bridge_acceptance.py',
        ):
            with self.subTest(filename=filename):
                self.assertEqual(patterns.count(filename), 1)

    def test_acoustic_raytrace_runs_only_in_schema_math(self):
        from unittest.mock import patch

        filename = 'test_rig_acoustic_raytrace.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from test_rig_gate import GROUPS
            from verify_public_delivery import regression_modules

            gates = [gate for gate, files in GROUPS.items() for name in files if name == filename]
            self.assertEqual(gates, ['schema-math'])
            self.assertIn(filename, regression_modules('all'))
            self.assertNotIn(filename, regression_modules('2d'))
            self.assertNotIn('test_acoustic_raytrace.py', regression_modules('2d'))

    def test_robotics_sim_bridge_and_merged_gate_entries_stay_isolated(self):
        from unittest.mock import patch

        self._assert_3d_regression_runs_only_in_schema_math(
            'test_rig_robotics_sim_bridge_acceptance.py',
            'test_robotics_sim_bridge_acceptance.py',
        )
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            delivery_2d = regression_modules('2d')
            delivery_all = regression_modules('all')
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        schema_math_patterns = self._gate_patterns('schema-math')
        interoperability_patterns = self._gate_patterns('interoperability')
        compatibility_patterns = self._gate_patterns('compatibility')
        for filename, expected_gate, gate_patterns in (
            ('test_rig_robotics_sim_bridge_acceptance.py', 'schema-math', schema_math_patterns),
            ('test_rig_camera3d_shifted_orthographic_rays.py', 'schema-math', schema_math_patterns),
            ('test_rig_cinematics3d_masked_grade_composite.py', 'schema-math', schema_math_patterns),
            ('test_rig_terrain_drainage_confluence_regression.py', 'schema-math', schema_math_patterns),
            ('test_rig_vfx_volumetrics_acceptance.py', 'schema-math', schema_math_patterns),
            ('test_rig_editor3d_commands.py', 'schema-math', schema_math_patterns),
            ('test_rig_continuity_rig_comparison.py', 'interoperability', interoperability_patterns),
        ):
            with self.subTest(filename=filename):
                self.assertTrue((ROOT / 'tests' / filename).is_file())
                self.assertNotIn(filename, delivery_2d)
                self.assertIn(filename, delivery_all)
                matches = [name for name, files in groups.items() for file in files if file == filename]
                self.assertEqual(matches, [expected_gate])
                self.assertEqual(gate_patterns.count(filename), 1)
                self.assertNotIn(filename, compatibility_patterns)

    def test_editor3d_commands_run_only_in_schema_math(self):
        from unittest.mock import patch

        filename = 'test_rig_editor3d_commands.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from test_rig_gate import GROUPS
            from verify_public_delivery import regression_modules

            self.assertIn(filename, regression_modules('all'))
            self.assertNotIn(filename, regression_modules('2d'))
            self.assertNotIn('test_editor3d_commands.py', regression_modules('2d'))
            gates = [gate for gate, files in GROUPS.items() for name in files if name == filename]
            self.assertEqual(gates, ['schema-math'])

    def test_spatial_audio_is_registered_only_for_3d(self):
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        sys.path.insert(0, str(ROOT / 'scripts'))
        try:
            delivery = runpy.run_path(str(ROOT / 'scripts/verify_public_delivery.py'))
        finally:
            sys.path.pop(0)
        filename = 'test_rig_audio_spatial_3d.py'
        self.assertTrue((ROOT / 'tests' / filename).is_file())
        self.assertEqual(groups['schema-math'].count(filename), 1)
        self.assertNotIn(filename, delivery['regression_modules']('2d'))
        self.assertNotIn('test_audio_spatial_3d.py', delivery['regression_modules']('2d'))

    def test_spatial_audio_mirror_regression_runs_only_in_schema_math(self):
        from unittest.mock import patch

        name = 'test_rig_audio_spatial_mirror_regression.py'
        old_name = 'test_audio_spatial_mirror_regression.py'
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from verify_public_delivery import regression_modules

            self.assertTrue((ROOT / 'tests' / name).is_file())
            self.assertFalse((ROOT / 'tests' / old_name).exists())
            self.assertNotIn(name, regression_modules('2d'))
            self.assertNotIn(old_name, regression_modules('2d'))
            self.assertIn(name, regression_modules('all'))
        groups = runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'))['GROUPS']
        self.assertEqual(groups['schema-math'].count(name), 1)
        patterns = []
        with patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
             patch.object(unittest.defaultTestLoader, 'discover', side_effect=lambda *a, **kw: patterns.append(kw['pattern']) or unittest.TestSuite()), \
             patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(str(ROOT / 'scripts/test_rig_gate.py'), run_name='__main__')
        self.assertEqual(result.exception.code, 0)
        self.assertNotIn(name, patterns)
        self.assertNotIn(old_name, patterns)

    def test_rig_test_requirements_include_xml_parser_for_2d_discovery(self):
        test_requirements = (ROOT / 'requirements-rig-test.txt').read_text(encoding='utf-8').splitlines()
        runtime_requirements = (ROOT / 'requirements-rig.txt').read_text(encoding='utf-8').splitlines()
        self.assertIn('-r requirements-rig.txt', test_requirements)
        self.assertIn('defusedxml==0.7.1', runtime_requirements)

    def test_existing_contract_bytes_are_unchanged(self):
        for name,digest in FROZEN.items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)
    def test_archive_imports_preserve_optional_dependency_boundaries(self):
        code="""import sys,importlib.abc
sys.path.insert(0,'scripts')
blocked={'PIL','numpy','jsonschema','bpy','playwright','hatch','production_workflow','production_sources'}
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in blocked:raise ImportError('Unrelated archive dependency: '+fullname)
sys.meta_path.insert(0,Block())
import atomic_publish
blocked.difference_update(('numpy','jsonschema'))
import rig_package
"""
        process=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(process.returncode,0,process.stdout+process.stderr)
    def test_existing_capabilities_work_with_3d_imports_blocked(self):
        code="""import sys,importlib.abc
sys.path.insert(0,'scripts')
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in ('numpy','jsonschema','bpy','playwright'):raise ImportError('3D import forbidden: '+fullname)
sys.meta_path.insert(0,Block())
import hatch
sys.argv=['hatch.py','capabilities'];hatch.main()
"""
        process=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(process.returncode,0,process.stderr);self.assertIn('rig_3d',process.stdout)
    def test_cli_failure_is_nonzero_and_structured(self):
        process=subprocess.run([sys.executable,'scripts/rig.py','status','--run-dir','/nonexistent/hatch-test-rig'],cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(process.returncode,0);self.assertIn('"ok": false',process.stdout);self.assertIn('"error"',process.stdout)
    def test_public_delivery_discovers_all_2d_tests_without_3d_dependencies(self):
        code="""import sys,importlib.abc,unittest
sys.path.insert(0,'scripts')
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in ('numpy','pygltflib','bpy'):raise ImportError('3D import forbidden: '+fullname)
sys.meta_path.insert(0,Block())
from verify_public_delivery import build_regression_suite
def flatten(suite):
 for item in suite:
  if isinstance(item,unittest.TestSuite):yield from flatten(item)
  else:yield item
cases=list(flatten(build_regression_suite()))
ids=[case.id() for case in cases]
failed=[case for case in cases if type(case).__name__=='_FailedTest']
assert not failed,[(case.id(),str(case._exception)) for case in failed]
assert len(ids)>=790,len(ids)
assert len(ids)==len(set(ids)),'duplicate test discovery'
assert not any(name.startswith(('test_rig_', 'test_model3d_', 'test_render3d_')) for name in ids),ids
pilot_ids=[name for name in ids if name.startswith('test_production_pilot.')]
assert len(pilot_ids)==14,pilot_ids
assert 'test_production_pilot.ProductionPilotTests.test_departure_foley_begins_when_the_left_feet_land' in pilot_ids,pilot_ids
assert any(name.startswith('test_production_workflow.') for name in ids)
assert any(name.startswith('test_decomposition_review.') for name in ids)
assert any(name.startswith('test_production_preview.') for name in ids)
assert not any(name in sys.modules for name in ('numpy','pygltflib','bpy'))
print('Discovered',len(ids),'2D tests without optional 3D dependencies')
"""
        process=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(process.returncode,0,process.stdout+process.stderr)
        print(process.stdout.strip())
