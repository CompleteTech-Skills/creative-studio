"""Real CLI coverage for opt-in analysis during character decomposition."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'hatch.py'


class DecompositionAnalysisEntrypointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-analysis-entrypoint-')
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.fixture = make_fixture(self.home / 'fixture', 'creature')

    def execute(self, run, *arguments, succeeds=True, env=None):
        child_env = os.environ.copy()
        if env:
            child_env.update(env)
        result = subprocess.run([sys.executable, str(CLI), 'decompose', '--run-dir', str(run),
            '--source', str(self.fixture.source), '--annotations', str(self.fixture.annotation),
            '--fixture-mode', '--origin', FIXTURE_ORIGIN, *map(str, arguments)],
            capture_output=True, text=True, timeout=60, cwd=ROOT, env=child_env)
        if succeeds:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        return result

    def command(self, command, run, *arguments, succeeds=True, env=None):
        result = subprocess.run([sys.executable, str(CLI), command, '--run-dir', str(run),
            *map(str, arguments)], capture_output=True, text=True, timeout=60, cwd=ROOT,
            env={**os.environ, **(env or {})})
        if succeeds:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        return result

    def test_default_decompose_stays_manual_and_disabled_analysis_is_rejected(self):
        run = self.home / 'manual'
        result = self.execute(run)
        self.assertEqual(result['review']['status'], 'pending')
        self.assertFalse((run / 'analysis-jobs').exists())

        disabled = self.home / 'disabled'
        failure = self.execute(disabled, '--analysis-backend', 'external', succeeds=False)
        self.assertFalse(disabled.exists())
        self.assertIn('enable-analysis', failure.stderr)

    def test_external_analysis_prepares_handoff_and_status_is_resumable(self):
        run = self.home / 'external'
        result = self.execute(run, '--analysis-backend', 'external', '--enable-analysis')
        self.assertEqual(result['analysis']['status'], 'awaiting-external')
        job = result['analysis']['job']
        self.assertEqual(len(job), 64)
        request = json.loads((run / 'analysis-jobs' / job / 'request.json').read_text())
        self.assertEqual(request['source']['sha256'], result['source_sha256'])
        self.assertEqual(request['backend'], 'external')
        self.assertFalse((run / 'analysis-jobs' / job / 'response.json').exists())
        self.assertEqual(result['review']['status'], 'pending')
        self.assertEqual(result['analysis']['job_id'], job)
        self.assertIn(job, result['analysis']['next_command'])

        status = self.command('decompose-analysis-status', run, '--job', job)
        self.assertEqual(status['status'], 'awaiting-external')

    def test_conflicting_flags_fail_before_creating_run(self):
        run = self.home / 'conflict'
        failure = self.execute(run, '--enable-analysis', succeeds=False)
        self.assertFalse(run.exists())
        self.assertIn('analysis-backend', failure.stderr)

        unsupported = self.home / 'unsupported-taxonomy'
        failure = self.execute(unsupported, '--analysis-backend', 'opencv-haar', '--enable-analysis',
                               '--analysis-taxonomy', 'anatomy/limb', succeeds=False)
        self.assertFalse(unsupported.exists())
        self.assertIn('taxonomy', failure.stderr)

    def test_unavailable_local_backend_keeps_manual_run_and_reports_review(self):
        run = self.home / 'unavailable'
        module = self.home / 'sitecustomize.py'
        module.write_text("""import builtins\n_original_import = builtins.__import__\ndef _blocked(name, *args, **kwargs):\n    if name == 'cv2' or name.startswith('cv2.'):\n        raise ImportError('disabled for CLI test')\n    return _original_import(name, *args, **kwargs)\nbuiltins.__import__ = _blocked\n""", encoding='utf-8')
        result = self.execute(run, '--analysis-backend', 'opencv-haar', '--enable-analysis',
                              env={'PYTHONPATH': str(self.home)})
        self.assertEqual(result['review']['status'], 'pending')
        self.assertTrue((run / 'decomposition.json').is_file())
        self.assertEqual(result['analysis']['status'], 'unavailable')
        self.assertIsNone(result['analysis']['job_id'])
        self.assertIn('decompose-review-ui', result['analysis']['next_command'])
        self.assertEqual(result['analysis']['scope'], ['face/region', 'face/eye-region'])

    def test_failed_local_worker_keeps_manual_run_and_reports_job_status(self):
        run = self.home / 'worker-failed'
        module = self.home / 'sitecustomize.py'
        module.write_text("""import os\nimport subprocess\nimport sys\nsys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))\nimport decomposition_analysis\ndecomposition_analysis._model = lambda: {\n    'provider': 'test', 'name': 'fixed-test-model', 'version': '1',\n    'files': [{'name': 'face.xml', 'sha256': '0' * 64}],\n    'identity_evidence': 'Fixed test model; no detector is loaded.'}\nclass _FailedWorker:\n    returncode = 1\n    def poll(self):\n        return self.returncode\n    def kill(self):\n        pass\n    def wait(self):\n        return self.returncode\ndef _failed_worker(*args, **kwargs):\n    return _FailedWorker()\nsubprocess.Popen = _failed_worker\n""", encoding='utf-8')
        result = self.execute(run, '--analysis-backend', 'opencv-haar', '--enable-analysis',
                              env={'PYTHONPATH': str(self.home)})
        self.assertEqual(result['review']['status'], 'pending')
        self.assertTrue((run / 'decomposition.json').is_file())
        self.assertEqual(result['analysis']['status'], 'failed')
        job = result['analysis']['job_id']
        self.assertEqual(len(job), 64)
        self.assertIn(job, result['analysis']['next_command'])
        self.assertIn('decompose-analysis-status', result['analysis']['next_command'])
        status = self.command('decompose-analysis-status', run, '--job', job)
        self.assertEqual(status['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
