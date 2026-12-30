"""Director command lines report missing documents without exposing local folders."""

import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


class DirectorDocumentCLIPathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='director-cli-private-')
        self.addCleanup(temporary.cleanup)
        self.private_folder = Path(temporary.name)

    def run_cli(self, script, *args):
        return subprocess.run(
            [sys.executable, '-B', str(SCRIPTS / script), *args],
            cwd=self.private_folder, capture_output=True, text=True, timeout=30,
        )

    def assert_missing_document(self, result, path):
        self.assertNotEqual(result.returncode, 0)
        for stream, output in (('stdout', result.stdout), ('stderr', result.stderr)):
            self.assertNotIn('Traceback', output, stream)
            # The unique leaf also matches inside a JSON-escaped absolute path.
            self.assertNotIn(self.private_folder.name, output, stream)

        self.assertEqual(result.stderr, '')
        report = json.loads(result.stdout)
        self.assertEqual(report['status'], 'failed')
        diagnostic = report['diagnostic']
        self.assertIsInstance(diagnostic, dict)
        self.assertEqual(diagnostic['code'], 'DIRECTOR_PATH')
        self.assertEqual(diagnostic['stage'], 'director')
        self.assertIn(path.name, diagnostic['message'])
        self.assertIn(os.strerror(errno.ENOENT), diagnostic['message'])

    def test_graph_missing_request(self):
        missing = self.private_folder / 'missing-request.json'
        result = self.run_cli('director_graph.py', '--request', str(missing),
                              '--root', str(self.private_folder))
        self.assert_missing_document(result, missing)
        self.assertEqual(list(self.private_folder.iterdir()), [])

    def test_planner_missing_admission_documents(self):
        evidence_root = self.private_folder / 'evidence'
        evidence_root.mkdir()
        inputs = ('capabilities', 'resources', 'budget')
        readable = {name: self.private_folder / f'{name}.json' for name in inputs}
        # JSON decoding precedes admission validation, so these inputs let the
        # CLI advance to the targeted read without requiring capability evidence.
        for path in readable.values():
            path.write_text('{}', encoding='utf-8')

        for target in inputs:
            with self.subTest(flag=f'--{target}'):
                missing = self.private_folder / f'missing-{target}.json'
                args = ['--evidence-root', str(evidence_root)]
                for name, path in readable.items():
                    args.extend((f'--{name}', str(missing if name == target else path)))
                result = self.run_cli('director_planner.py', *args)
                self.assert_missing_document(result, missing)
