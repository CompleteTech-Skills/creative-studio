"""Subprocess coverage for the user-facing asset-library demonstration."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'demonstrate_asset_library.py'
EXAMPLE = ROOT / 'examples' / 'asset-library-foundation'


class DemonstrateAssetLibraryTests(unittest.TestCase):
    def run_demo(self, script, destination, *, cwd=None):
        env = os.environ.copy()
        scripts = str(script.parent)
        env['PYTHONPATH'] = scripts + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        return subprocess.run(
            [sys.executable, str(script), '--destination', str(destination)],
            cwd=cwd or ROOT, env=env, text=True, capture_output=True, check=False,
        )

    def isolated_demo(self, root):
        copy = root / 'copy'
        (copy / 'scripts').mkdir(parents=True)
        (copy / 'examples').mkdir()
        script = copy / 'scripts' / SCRIPT.name
        for name in (
            SCRIPT.name,
            'asset_library.py',
            'asset_library_contracts.py',
            'asset_library_types.py',
            'asset_library_storage.py',
            'atomic_publish.py',
            'rig_errors.py',
        ):
            shutil.copy2(ROOT / 'scripts' / name, copy / 'scripts' / name)
        shutil.copytree(EXAMPLE, copy / 'examples' / EXAMPLE.name)
        return script, copy / 'examples' / EXAMPLE.name, copy

    def test_real_example_reports_exact_reopened_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'new-library'
            result = self.run_demo(SCRIPT, destination)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, '')
            report = json.loads(result.stdout)
            self.assertEqual(report['schema_version'], 1)
            self.assertIs(report['fixture'], True)
            self.assertIs(report['payload_verified'], True)
            self.assertIs(report['geometry_validated'], False)
            self.assertIs(report['production_approved'], False)
            for item in json.loads((EXAMPLE / 'manifest.json').read_text())['files']:
                self.assertEqual(report['files'][item['path']], item['sha256'])

    def test_repeated_invocation_preserves_existing_destination_and_sentinel(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'occupied'
            destination.mkdir()
            sentinel = destination / 'sentinel.txt'
            sentinel.write_text('keep this caller data\n')
            result = self.run_demo(SCRIPT, destination)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertIn('destination', result.stderr.lower())
            self.assertTrue(any(word in result.stderr.lower() for word in ('already', 'existing', 'in use')))
            self.assertTrue(sentinel.exists())
            self.assertEqual(sentinel.read_text(), 'keep this caller data\n')
            self.assertEqual(list(destination.iterdir()), [sentinel])

    def test_missing_example_file_has_actionable_read_diagnostic(self):
        with tempfile.TemporaryDirectory() as temp:
            script, example, copy = self.isolated_demo(Path(temp))
            # Resolve the source path named by the manifest without assuming its spelling.
            manifest = json.loads((example / 'manifest.json').read_text())
            missing = example / manifest['files'][0]['path']
            missing.unlink()
            destination = copy / 'new-library'
            result = self.run_demo(script, destination, cwd=copy)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertIn('example', result.stderr.lower())
            self.assertTrue(any(word in result.stderr.lower() for word in ('read', 'unreadable', 'missing')))
            self.assertFalse(destination.exists())

    def test_missing_manifest_has_safe_read_example_recovery_diagnostic(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script, example, copy = self.isolated_demo(root)
            (example / 'manifest.json').unlink()
            destination = copy / 'new-library'
            result = self.run_demo(script, destination, cwd=copy)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertIn('read example', result.stderr.lower())
            self.assertTrue(any(word in result.stderr.lower()
                                for word in ('restore', 'check', 'provide', 'example')))
            self.assertNotIn(str(root), result.stderr)
            self.assertFalse(destination.exists())

    def test_modified_example_input_is_not_reported_as_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            script, example, copy = self.isolated_demo(Path(temp))
            manifest = json.loads((example / 'manifest.json').read_text())
            source = example / manifest['files'][0]['path']
            source.write_bytes(source.read_bytes() + b'# modified after manifest\n')
            destination = copy / 'new-library'
            result = self.run_demo(script, destination, cwd=copy)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertIn('register', result.stderr.lower())

    def test_reopened_byte_mismatch_fails_verification_without_touching_caller_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script, example, copy = self.isolated_demo(root)
            library_module = copy / 'scripts' / 'asset_library.py'
            with library_module.open('a') as stream:
                stream.write('''\n\n_original_demo_read_file = AssetLibrary.read_file\ndef _demo_altered_read_file(self, reference, logical_path):\n    return _original_demo_read_file(self, reference, logical_path) + b" altered"\nAssetLibrary.read_file = _demo_altered_read_file\n''')
            destination = copy / 'new-library'
            sentinel = root / 'caller-sentinel.txt'
            sentinel.write_text('preserve me\n')
            result = self.run_demo(script, destination, cwd=copy)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertIn('verif', result.stderr.lower())
            self.assertTrue(sentinel.exists())
            self.assertEqual(sentinel.read_text(), 'preserve me\n')


if __name__ == '__main__':
    unittest.main()
