"""Keep the CI free of repeated runs without losing a test."""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = {path.name: path.read_text(encoding='utf-8')
             for path in sorted((ROOT / '.github/workflows').glob('*.yml'))}
sys.path.insert(0, str(ROOT / 'scripts'))


class WorkflowTests(unittest.TestCase):
    def test_no_workflow_repeats_a_merge(self):
        for name, text in WORKFLOWS.items():
            with self.subTest(name=name):
                self.assertNotRegex(text, r'(?m)^on:.*\bpush\b|^  push:')
                self.assertRegex(text, r'(?m)^  cancel-in-progress: ')

    def test_only_macos_jobs_use_hosted_runners(self):
        for name, text in WORKFLOWS.items():
            with self.subTest(name=name):
                for runner in re.findall(r'(?m)^    runs-on: (.+)$', text):
                    self.assertRegex(runner, r'self-hosted|^macos-')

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
                              r'verify_public_delivery\.py --destination \S+ --tests --test-scope 2d ')
        self.assertIn("(matrix.os != 'ubuntu-latest' || github.event_name != 'pull_request') "
                      "&& '--tests --test-scope 2d' || ''", WORKFLOWS['public-delivery.yml'])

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

    def test_strict_jpeg_runs_on_every_system(self):
        gate = (ROOT / 'scripts/test_rig_gate.py').read_text(encoding='utf-8')
        for name in ('test_rig_jpeg.py', 'test_rig_texture_integrity.py'):
            self.assertIn(repr(name), gate)
            self.assertIn('-p ' + name, WORKFLOWS['model3d-contracts.yml'])


if __name__ == '__main__':
    unittest.main()
