"""The rig gates find their own test files and refuse a file that would run nowhere."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import test_rig_gate as gate

# The files each gate ran, and the 3D files it left to a workflow, when RIG_GATE
# replaced the hand-kept list, without "test_" and ".py". These records are not where
# a new test is added. Edit them only to rename, remove or move one of these files.
GATED = {
    'schema-math': '''
        animation3d_contracts animation3d_independent render3d_contracts render3d_independent
        rig_camera3d_contracts rig_camera3d_optics rig_cinematics3d_contracts rig_compatibility
        rig_continuity_capabilities rig_contracts rig_director_capabilities rig_editor3d_contracts
        rig_landmarks rig_math rig_physics_timing_cache rig_scene3d_math''',
    'skinning': '''
        rig_load_limits rig_skinning rig_weight_input_boundaries''',
    'animation-ik': '''
        rig_animation rig_contact_orientation_validation rig_controls rig_eyelid_final_pose
        rig_eyelid_local_pitch rig_fold_asymmetric_rounding rig_fold_finite_pole_range
        rig_fold_match_precision rig_fold_matching_boundaries rig_fold_parent_frames
        rig_fold_parent_translation rig_fold_pole_precision rig_fold_review_boundaries
        rig_fold_world_precision rig_morph_authoring rig_near_closed_matching rig_specializations''',
    'interoperability': '''
        rig_asset_library_import rig_asset_library_validation rig_continuity_gltf_preflight
        rig_continuity_inspection rig_import_transforms rig_interop rig_jpeg rig_material_validation
        rig_scene3d_capture rig_scene3d_catalog rig_scene3d_environment rig_scene3d_evaluate
        rig_scene3d_materials rig_scene3d_service rig_texture_integrity''',
    'operations-archive': '''
        director_budget_native director_budget_recovery production_receipt_paths
        rig_correction_validation rig_director_assets rig_directory_capability rig_http rig_render
        rig_workflow''',
}
EXCLUDED = {
    'model3d-contracts.yml': '''
        model3d_contracts model3d_coordinates model3d_discovery_cli model3d_geometry model3d_independent
        model3d_interchange model3d_mesh_asset model3d_mesh_cli model3d_mesh_contracts
        model3d_mesh_import model3d_primitives model3d_topology''',
    'lookdev-pbr.yml': '''
        rig_lookdev_blender rig_lookdev_texture_blender rig_lookdev_textures''',
    'physics-backends.yml': '''
        rig_physics_backends rig_physics_rigid rig_physics_rigid_replay rig_physics_timing''',
    'scene3d-service.yml': '''
        rig_scene3d_snapshot_source''',
}
GATED = {name: [f'test_{stem}.py' for stem in stems.split()] for name, stems in GATED.items()}
EXCLUDED = {name: [f'test_{stem}.py' for stem in stems.split()] for name, stems in EXCLUDED.items()}

TEST = 'import unittest\n{}\nclass Sample(unittest.TestCase):\n    def test_one(self): pass\n'
WORKFLOW = '''jobs:
  native:
    steps:
      - run: python -m unittest discover -s tests -p test_rig_solver.py -v 2>&1 | tee solver.log
      - run: python -m unittest discover -s tests/optional -p test_rig_optional.py -v
      - run: |
          # python -m unittest discover -s tests -p test_rig_commented.py
          PYTHONPATH=scripts:tests python -m unittest test_rig_named \\
            test_rig_next test_rig_part.Sample.test_one -v
      - run: python scripts/report.py test_rig_reported
'''


class CurrentFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gates, cls.elsewhere = gate.collect()

    def test_every_gate_still_runs_the_files_of_the_old_list(self):
        self.assertEqual(list(GATED), list(gate.GATES))
        self.assertEqual([len(names) for names in GATED.values()], [16, 3, 17, 15, 9])
        for name, files in GATED.items():
            with self.subTest(gate=name):
                self.assertEqual(sorted(set(files) - set(self.gates[name])), [])

    def test_no_file_runs_in_two_rig_gates(self):
        files = [file for name in gate.GATES for file in self.gates[name]]
        self.assertEqual(len(files), len(set(files)))

    def test_files_left_to_a_workflow_stay_out_of_every_gate(self):
        self.assertEqual(sum(map(len, EXCLUDED.values())), 20)
        for workflow, files in EXCLUDED.items():
            for file in files:
                with self.subTest(file=file):
                    self.assertEqual(self.elsewhere.get(file), workflow)
                    self.assertFalse([name for name, found in self.gates.items() if file in found])

    def test_every_test_file_runs_somewhere(self):
        files = {path.name for path in (ROOT / 'tests').glob('test_*.py')}
        run = set(self.elsewhere).union(*self.gates.values())
        self.assertEqual(run, files)
        flat = {file for file in files if not file.startswith(gate.THREE_D_PREFIXES)}
        self.assertEqual(set(self.gates['compatibility']), flat)

    def test_files_run_in_name_order(self):
        for name, files in self.gates.items():
            with self.subTest(gate=name):
                self.assertEqual(files, sorted(files))


class Declarations(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'tests').mkdir()
        (self.root / '.github/workflows').mkdir(parents=True)
        self.workflow('native.yml', WORKFLOW)

    def workflow(self, name, text):
        (self.root / '.github/workflows' / name).write_text(text, encoding='utf-8')

    def add(self, name, line='', text=TEST):
        (self.root / 'tests' / name).write_text(text.format(line), encoding='utf-8')

    def refused(self, *parts):
        with self.assertRaises(gate.GateError) as caught:
            gate.collect(self.root)
        for part in parts:
            self.assertIn(part, str(caught.exception))

    def test_a_new_file_joins_the_gate_it_names(self):
        self.add('test_rig_zebra.py', "RIG_GATE = 'skinning'")
        self.add('test_rig_Apple.py', 'RIG_GATE = "skinning"')
        self.add('test_rig_a10.py', "RIG_GATE = 'skinning'")
        self.add('test_rig_a_1.py', "RIG_GATE = 'skinning'")
        gates, elsewhere = gate.collect(self.root)
        self.assertEqual(gates['skinning'], [
            'test_rig_Apple.py', 'test_rig_a10.py', 'test_rig_a_1.py', 'test_rig_zebra.py'])
        self.assertEqual(sum(map(len, gates.values())), 4)
        self.assertEqual(elsewhere, {})

    def test_files_are_read_and_not_imported(self):
        self.add('test_rig_heavy.py', "raise RuntimeError('imported')\nRIG_GATE = 'skinning'")
        self.assertEqual(gate.collect(self.root)[0]['skinning'], ['test_rig_heavy.py'])

    def test_3d_files_without_a_gate_are_all_named(self):
        for name in ('test_rig_new.py', 'test_render3d_new.py', 'test_animation3d_new.py'):
            self.add(name, "# RIG_GATE = 'skinning'")
        self.refused('tests/test_rig_new.py: names no gate', 'tests/test_render3d_new.py: names no gate',
                     'tests/test_animation3d_new.py: names no gate')

    def test_unknown_gates_are_refused(self):
        for value in ('animation', 'compatibility', 'Skinning', ' skinning', ''):
            for name in ('test_rig_new.py', 'test_flat.py'):
                with self.subTest(value=value, name=name):
                    self.add(name, f'RIG_GATE = {value!r}')
                    self.refused(f'tests/{name}: names an unknown gate {value!r}')
                    (self.root / 'tests' / name).unlink()

    def test_only_one_plain_top_level_declaration_counts(self):
        for lines in ("RIG_GATE = 'skinning'\nRIG_GATE = 'schema-math'", "RIG_GATE = 'skin' + 'ning'",
                      "RIG_GATE = ('skinning', 'schema-math')", "RIG_GATE = OTHER = 'skinning'",
                      "RIG_GATE: str = 'skinning'", "if True:\n    RIG_GATE = 'skinning'",
                      "class Settings:\n    RIG_GATE = 'skinning'", "RIG_GATE = b'skinning'"):
            for name in ('test_rig_new.py', 'test_flat.py'):
                with self.subTest(lines=lines, name=name):
                    self.add(name, lines)
                    self.refused(f'tests/{name}: set RIG_GATE once')
                    (self.root / 'tests' / name).unlink()

    def test_a_file_that_cannot_be_read_is_named(self):
        self.add('test_rig_broken.py', "RIG_GATE = 'skinning'\ndef broken(:")
        self.refused('tests/test_rig_broken.py: cannot read RIG_GATE')

    def test_a_2d_file_can_run_in_a_rig_gate_too(self):
        self.add('test_flat.py')
        self.add('test_receipt.py', "RIG_GATE = 'operations-archive'")
        gates, _ = gate.collect(self.root)
        self.assertEqual(gates['compatibility'], ['test_flat.py', 'test_receipt.py'])
        self.assertEqual(gates['operations-archive'], ['test_receipt.py'])

    def test_a_2d_file_cannot_leave_the_compatibility_gate(self):
        self.add('test_flat.py', "RIG_GATE = 'workflow:native.yml'")
        self.refused("tests/test_flat.py: names an unknown gate 'workflow:native.yml'")

    def test_a_workflow_that_runs_the_file_is_accepted(self):
        files = ['test_rig_named.py', 'test_rig_next.py', 'test_rig_solver.py']
        for name in files:
            self.add(name, "RIG_GATE = 'workflow:native.yml'")
        gates, elsewhere = gate.collect(self.root)
        self.assertEqual(elsewhere, dict.fromkeys(files, 'native.yml'))
        self.assertFalse(any(gates.values()))

    def test_a_workflow_that_does_not_run_the_file_is_refused(self):
        # Another file, another folder, a comment, a single test, and a mention without unittest.
        for stem in ('other', 'optional', 'commented', 'part', 'reported'):
            self.add(f'test_rig_{stem}.py', "RIG_GATE = 'workflow:native.yml'")
        with self.assertRaises(gate.GateError) as caught:
            gate.collect(self.root)
        self.assertEqual(str(caught.exception).count('nothing there runs it with unittest'), 5)

    def test_a_workflow_can_run_the_file_from_inline_python(self):
        script = """- run: |
          python - <<'PY'
          import unittest
          for pattern in ("test_render3d_verify.py", "test_render3d_codec.py"):
              suite = unittest.defaultTestLoader.discover("{}", pattern=pattern)
              # "test_render3d_commented.py"
          PY
"""
        self.assertTrue(gate.workflow_runs(script.format('tests'), 'test_render3d_codec.py'))
        self.assertFalse(gate.workflow_runs(script.format('tests/optional'), 'test_render3d_codec.py'))
        self.assertFalse(gate.workflow_runs(script.format('tests'), 'test_render3d_commented.py'))
        self.assertFalse(gate.workflow_runs(script.format('tests'), 'test_render3d_other.py'))

    def test_a_path_filter_is_not_a_run(self):
        text = 'on:\n  push:\n    paths:\n      - tests/test_rig_solver.py\n      - "tests/test_rig_solver.py"\n'
        self.assertFalse(gate.workflow_runs(text, 'test_rig_solver.py'))

    def test_discovery_without_a_pattern_runs_every_file(self):
        self.assertTrue(gate.workflow_runs('- run: python -m unittest discover -s tests -v\n', 'test_rig_a.py'))

    def test_a_missing_workflow_is_refused(self):
        for name in ('gone.yml', '', '../workflows/native.yml'):
            with self.subTest(name=name):
                self.add('test_rig_solver.py', f"RIG_GATE = 'workflow:{name}'")
                self.refused('tests/test_rig_solver.py: names a workflow that does not exist')

    def test_pattern_files_need_the_workflow_to_keep_its_pattern(self):
        self.add('test_model3d_new.py')
        self.add('test_rig_lookdev_new.py')
        self.refused('tests/test_model3d_new.py: names a workflow that does not exist',
                     'tests/test_rig_lookdev_new.py: names a workflow that does not exist')
        self.workflow('model3d-contracts.yml', "- run: python -m unittest discover -s tests -p 'test_model3d_*.py'\n")
        self.workflow('lookdev-pbr.yml', "- run: python -m unittest discover -s tests -p '*lookdev*py'\n")
        self.assertEqual(gate.collect(self.root)[1], {
            'test_model3d_new.py': 'model3d-contracts.yml', 'test_rig_lookdev_new.py': 'lookdev-pbr.yml'})
        self.workflow('lookdev-pbr.yml', '- run: python -m unittest discover -s tests -p test_rig_lookdev_old.py\n')
        self.refused('tests/test_rig_lookdev_new.py: is left to lookdev-pbr.yml, but nothing there runs it')

    def test_a_pattern_file_that_names_a_gate_runs_there(self):
        self.add('test_model3d_scene.py', "RIG_GATE = 'interoperability'")
        gates, elsewhere = gate.collect(self.root)
        self.assertEqual(gates['interoperability'], ['test_model3d_scene.py'])
        self.assertEqual(elsewhere, {})

    def run_gate(self, *arguments):
        (self.root / 'scripts').mkdir(exist_ok=True)
        shutil.copy(ROOT / 'scripts/test_rig_gate.py', self.root / 'scripts')
        return subprocess.run([sys.executable, 'scripts/test_rig_gate.py', *arguments], cwd=self.root,
                              capture_output=True, text=True, encoding='utf-8')

    def test_the_command_runs_only_its_gate(self):
        self.add('test_rig_one.py', "RIG_GATE = 'skinning'")
        self.add('test_rig_two.py', "RIG_GATE = 'schema-math'")
        result = self.run_gate('skinning')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('test_rig_one.Sample.test_one', result.stderr)
        self.assertNotIn('test_rig_two', result.stderr)
        self.assertIn('Ran 1 test', result.stderr)
        listed = self.run_gate('skinning', '--list')
        self.assertEqual((listed.returncode, listed.stdout), (0, 'test_rig_one.py\n'))

    def test_a_missing_declaration_stops_every_gate(self):
        self.add('test_flat.py')
        self.add('test_rig_one.py', "RIG_GATE = 'skinning'")
        self.add('test_rig_forgotten.py')
        for name in ('compatibility', *gate.GATES):
            with self.subTest(gate=name):
                result = self.run_gate(name)
                self.assertEqual(result.returncode, 1)
                self.assertIn('tests/test_rig_forgotten.py: names no gate', result.stderr)
                self.assertNotIn('Ran ', result.stderr)

    def test_empty_files_and_empty_gates_fail(self):
        self.add('test_rig_one.py', "RIG_GATE = 'skinning'")
        self.add('test_rig_empty.py', text="RIG_GATE = 'skinning'\n")
        result = self.run_gate('skinning')
        self.assertEqual(result.returncode, 1)
        self.assertIn('tests/test_rig_empty.py: contains no tests', result.stderr)
        result = self.run_gate('schema-math')
        self.assertEqual(result.returncode, 1)
        self.assertIn('gate schema-math has no test files', result.stderr)


if __name__ == '__main__':
    unittest.main()
