"""Keep the CI free of repeated runs without losing a test."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = {path.name: path.read_text(encoding='utf-8')
             for path in sorted((ROOT / '.github/workflows').glob('*.yml'))}
sys.path.insert(0, str(ROOT / 'scripts'))


class WorkflowTests(unittest.TestCase):
    def test_compositor_cancels_superseded_runs_and_limits_job_time(self):
        text = WORKFLOWS['vfx-compositor.yml']
        self.assertIn('concurrency:\n  group: ${{ github.workflow }}-'
                      "${{ github.event_name == 'pull_request' && "
                      "format('pr-{0}', github.event.pull_request.number) || "
                      "format('run-{0}', github.run_id) }}\n"
                      '  cancel-in-progress: true\n', text)
        job = text.split('\n  compositor:\n', 1)[1]
        self.assertRegex(job, r'(?m)^    timeout-minutes: [1-9]\d*$')

    def test_compositor_delivery_and_numerical_suites_are_selected(self):
        from verify_public_delivery import regression_modules
        delivery = regression_modules('2d')
        self.assertIn('test_vfx_compositor_delivery.py', delivery)
        self.assertIn('test_vfx_compositor_fx.py', delivery)
        job = WORKFLOWS['vfx-compositor.yml'].split('\n  compositor:\n', 1)[1]
        self.assertIn("discover('tests/optional', pattern='test_vfx_compositor_fx.py')", job)
        self.assertIn('sys.exit(not result.wasSuccessful() or bool(result.skipped) or result.testsRun == 0)', job)

    def test_mouth_cue_export_tests_are_selected_for_2d(self):
        from verify_public_delivery import load_module, regression_modules
        name = 'test_lipsync_2d_export.py'
        self.assertIn(name, regression_modules('2d'))
        self.assertGreaterEqual(load_module(name).countTestCases(), 4)

    def test_no_workflow_repeats_a_merge(self):
        for name, text in WORKFLOWS.items():
            with self.subTest(name=name):
                self.assertNotRegex(text, r'(?m)^on:.*\bpush\b|^  push:')
                self.assertRegex(text, r'(?m)^  cancel-in-progress: ')

    def test_only_superseded_pull_requests_share_a_group(self):
        # Even with cancel-in-progress disabled, GitHub replaces pending runs.
        for name, text in WORKFLOWS.items():
            with self.subTest(name=name):
                self.assertIn(
                    "  group: ${{ github.workflow }}-${{ github.event_name == 'pull_request' "
                    "&& format('pr-{0}', github.event.pull_request.number) || format('run-{0}', github.run_id) }}\n",
                    text)
                self.assertIn("  cancel-in-progress: true\n", text)

    def test_lookdev_workers_keep_discovery_and_propagate_failures(self):
        runner = '.github/scripts/run_lookdev.py'
        for workflow in ('lookdev-pbr.yml', 'lookdev-styles.yml'):
            self.assertEqual(WORKFLOWS[workflow].count('python ' + runner), 1)
        with tempfile.TemporaryDirectory() as directory:
            tests = Path(directory) / 'tests'
            tests.mkdir()
            (tests / 'test_other.py').write_text('raise AssertionError', encoding='utf-8')
            for name in ('lookdev_new', 'test_rig_lookdev', 'test_lookdev_extra'):
                (tests / (name + '.py')).write_text(
                    'import unittest\nclass Case(unittest.TestCase):\n'
                    f'    def test_{name}(self): pass\n', encoding='utf-8')

            def run():
                return subprocess.run([sys.executable, str(ROOT / runner)], cwd=directory,
                                      capture_output=True, text=True)

            passed = run()
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertEqual(passed.stderr.count(' ... ok'), 3)
            (tests / 'test_lookdev_failure.py').write_text(
                'import unittest\nclass Case(unittest.TestCase):\n'
                '    def test_failure(self): self.fail("worker failure")\n', encoding='utf-8')
            failed = run()
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('AssertionError: worker failure', failed.stderr)
            self.assertEqual(failed.stderr.count(' ... ok'), 3)

    def test_only_macos_jobs_use_hosted_runners(self):
        for name, text in WORKFLOWS.items():
            with self.subTest(name=name):
                for runner in re.findall(r'(?m)^    runs-on: (.+)$', text):
                    self.assertRegex(runner, r'self-hosted|^macos-')

    def test_foreground_runs_on_self_hosted_linux_with_native_checks(self):
        text = WORKFLOWS['decomposition-foreground.yml']
        for event in ('pull_request', 'workflow_dispatch'):
            self.assertRegex(text, rf'(?m)^  {event}:$')
        self.assertIn(
            "  group: ${{ github.workflow }}-${{ github.event_name == 'pull_request' "
            "&& format('pr-{0}', github.event.pull_request.number) || format('run-{0}', github.run_id) }}",
            text.splitlines(),
        )
        self.assertIn('cancel-in-progress: true', text)
        self.assertIn('runs-on: [self-hosted, linux, x64, cs-linux]', text)
        self.assertIn('-s tests -p test_decomposition_foreground.py ', text)
        self.assertIn('-s tests/optional -p test_decomposition_foreground_backend.py ', text)
        self.assertIn("HATCH_FOREGROUND_BACKEND_TEST: '1'", text)

    def test_every_job_has_a_time_limit(self):
        for name, text in WORKFLOWS.items():
            with self.subTest(name=name):
                jobs = text.split('\njobs:\n', 1)[1]
                self.assertEqual(len(re.findall(r'(?m)^    runs-on: ', jobs)),
                                 len(re.findall(r'(?m)^    timeout-minutes: ', jobs)))

    def test_linux_runs_every_2d_test_file_once_on_pull_requests(self):
        from test_rig_gate import ROOT as gate_root
        from verify_public_delivery import regression_modules
        self.assertEqual(gate_root, ROOT)
        optional = ('test_rig_', 'test_model3d_', 'test_render3d_', 'test_animation3d_')
        gate = (ROOT / 'scripts/test_rig_gate.py').read_text(encoding='utf-8')
        self.assertIn('startswith(' + repr(optional) + ')', gate)
        self.assertEqual(regression_modules('2d'),
                         sorted(path.name for path in (ROOT / 'tests').glob('test_*.py')
                                if not path.name.startswith(optional)))
        # The release policy: a skipped job is not a pass, so no required job may be skipped.
        for name in ('rig-3d.yml', 'public-delivery.yml', 'model3d-contracts.yml'):
            self.assertNotRegex(WORKFLOWS[name], r'(?m)^    if: ')
        job = WORKFLOWS['rig-3d.yml'].split('  compatibility-2d:', 1)[1].split('  schema-math:', 1)[0]
        self.assertRegex(job, r"if: github\.event_name == 'pull_request'\n +run: python scripts/"
                              r'verify_public_delivery\.py --destination "\$RUNNER_TEMP/compatibility-2d" --tests --test-scope 2d ')
        self.assertIn("\n    env:\n", job)
        self.assertIn("\n      HATCH_DECOMPOSITION_BROWSER_TEST: '1'\n", job)      # a skipped browser test fails the script
        self.assertNotRegex(job, r'tee (?!"\$RUNNER_TEMP/)')      # the script stops when the checkout changes
        self.assertIn("(matrix.os != 'ubuntu-latest' || github.event_name != 'pull_request') "
                      "&& '--tests --test-scope 2d' || ''", WORKFLOWS['public-delivery.yml'])

    def test_inbetween_suite_has_its_own_rig_dependency_job(self):
        from verify_public_delivery import regression_modules
        name = 'test_vfx2d_inbetween.py'
        self.assertNotIn(name, regression_modules('2d'))
        self.assertTrue((ROOT / 'tests/optional' / name).is_file())
        job = WORKFLOWS['rig-3d.yml'].split('  schema-math:', 1)[1].split('  rig-generation-skinning:', 1)[0]
        self.assertIn('pip install -r requirements-rig-test.txt', job)
        self.assertIn('-s tests/optional -p ' + name, job)

    def test_each_filesystem_test_file_runs(self):
        text = WORKFLOWS['filesystem-publication.yml']
        # The 2D delivery runs the portable files too, but not those in tests/optional.
        files = sorted((ROOT / 'tests/optional').glob('test_atomic_*.py'))
        files += [ROOT / 'tests' / name for name in (
            'test_atomic_private_stage.py', 'test_atomic_fd_stage.py',
            'test_atomic_verified_file.py', 'test_atomic_windows.py')]
        for path in files:
            with self.subTest(path=path.name):
                self.assertIn(f"-s {path.parent.relative_to(ROOT).as_posix()} -p {path.name} ", text)

    def test_filesystem_tests_keep_their_systems(self):
        text = WORKFLOWS['filesystem-publication.yml']
        self.assertIn('os: [ubuntu-latest, macos-latest, windows-latest]', text)
        steps = dict(re.findall(r'-p (test_\w+)\.py [^\n]*\n(?:        if: ([^\n]+)\n)?', text))
        self.assertEqual({name: steps[name] for name in (
            'test_atomic_private_stage', 'test_atomic_fd_stage', 'test_atomic_verified_file',
            'test_atomic_verified_file_posix', 'test_atomic_capability_linux',
            'test_atomic_private_stage_linux', 'test_atomic_windows', 'test_atomic_windows_native')}, {
            'test_atomic_private_stage': '', 'test_atomic_fd_stage': '', 'test_atomic_verified_file': '',
            'test_atomic_verified_file_posix': "runner.os != 'Windows'",
            'test_atomic_capability_linux': "runner.os == 'Linux'",
            'test_atomic_private_stage_linux': "runner.os == 'Linux'",
            'test_atomic_windows': "runner.os == 'Windows'",
            'test_atomic_windows_native': "runner.os == 'Windows'"})
        macos = text.split('snapshots on macOS\n', 1)[1].split('      - name: ', 1)[0]
        self.assertIn("if: runner.os == 'macOS'", macos)
        self.assertEqual(len(re.findall(r'test_\w+\.\w+\.test_\w+ ', macos)), 4)
        windows = text.split('snapshots on Windows\n', 1)[1]
        self.assertIn("if: runner.os == 'Windows'", windows)
        self.assertIn("HATCH_SCENE3D_WINDOWS_SNAPSHOT: '1'", windows)
        self.assertIn('test_scene3d_snapshot_publication_windows.py', windows)

    def test_bolt_patterns_run_on_every_system(self):
        workflow = WORKFLOWS["model3d-contracts.yml"]
        self.assertIn("os: [ubuntu-latest, windows-latest, macos-latest]", workflow)
        pattern = "test_model3d_*.py"
        self.assertIn(f"- run: python -m unittest discover -s tests -p '{pattern}' ", workflow)
        selected = {path.name for path in (ROOT / "tests").glob(pattern)}
        self.assertIn("test_model3d_opencad_bolt_pattern.py", selected)

    def test_strict_jpeg_runs_on_every_system(self):
        gate = (ROOT / 'scripts/test_rig_gate.py').read_text(encoding='utf-8')
        for name in ('test_rig_jpeg.py', 'test_rig_texture_integrity.py'):
            self.assertIn(repr(name), gate)
            self.assertIn('-p ' + name, WORKFLOWS['model3d-contracts.yml'])
        self.assertIn('os: [ubuntu-latest, windows-latest, macos-latest]', WORKFLOWS['model3d-contracts.yml'])
        self.assertIn("- name: Strict JPEG decoder admission\n        if: runner.os != 'Linux'\n",
                      WORKFLOWS['model3d-contracts.yml'])


if __name__ == '__main__':
    unittest.main()
