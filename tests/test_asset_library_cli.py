"""Subprocess coverage for read-only local asset library discovery."""
from contextlib import closing
import json
import shutil
import time
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary, file_record
from asset_library_cli import inspect_asset, list_assets
from asset_library_contracts import seal
from asset_library_versions import AssetVersions
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'asset_library_cli.py'


class AssetLibraryCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.library = AssetLibrary(self.root / 'library', create=True)
        example = ROOT / 'examples/asset-library-foundation'
        manifest = json.loads((example / 'manifest.json').read_text())
        self.sources = {}
        for item in manifest['files']:
            source = self.root / item['path']
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes((example / item['path']).read_bytes())
            self.sources[item['path']] = source
        self.first = self.library.register(manifest, self.sources)
        revised = json.loads(json.dumps(manifest))
        revised['version'] = '1.0.1'
        revised['metadata']['description'] = 'Updated fixture version'
        revised['provenance']['parents'] = [self.first]
        changed = self.root / 'changed.obj'
        geometry = next(item for item in revised['files'] if item['role'] == 'geometry')
        changed.write_bytes(self.sources[geometry['path']].read_bytes() + b'\n# second version\n')
        revised['files'] = [file_record(changed, item['path'], item['role']) if item['role'] == 'geometry' else item
                           for item in revised['files']]
        revised['provenance']['sources'] = [item for item in revised['files'] if item['role'] == 'geometry']
        self.second = self.library.register(seal(revised), {**self.sources, geometry['path']: changed})
        self.versions = AssetVersions(self.library)
        self.versions.promote(self.first, expected_revision=0)
        self.versions.promote(self.second, expected_revision=1)
        self.versions.deprecate(self.first, expected_revision=2, reason='Superseded fixture')
        self.library.update_annotations(self.second, expected_revision=0, tags=['cli-test', 'geometry'],
                                        favorite=True, note='Subprocess fixture')

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(CLI), *map(str, args)], cwd=ROOT,
                              text=True, capture_output=True, timeout=30)

    def test_list_is_bounded_json_and_reports_selection_annotations_and_license(self):
        result = self.run_cli('list', self.library.root, '--limit', '1', '--json')
        self.assertEqual(result.returncode, 0, result.stderr)
        document = json.loads(result.stdout)
        self.assertIn('results', document)
        self.assertEqual(len(document['results']), 1)
        self.assertEqual(document['results'][0]['reference']['id'], self.first['id'])
        all_versions = self.run_cli('list', self.library.root, '--json')
        self.assertEqual(all_versions.returncode, 0, all_versions.stderr)
        rendered = json.dumps(json.loads(all_versions.stdout))
        self.assertIn(self.second['sha256'], rendered)
        self.assertIn('CC0-1.0', rendered)
        self.assertIn('cli-test', rendered)
        self.assertIn('deprecated', rendered.lower())
        self.assertIn('current_selection', rendered.lower())

    def test_inspect_distinguishes_metadata_read_from_payload_verification(self):
        with closing(sqlite3.connect(self.library.database)) as db, db:
            digest = self.library.inspect(self.second, verify_payloads=False)['files'][0]['sha256']
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?', (b'damaged payload', digest))
        metadata = self.run_cli('inspect', self.library.root, self.second['id'], self.second['version'], '--json')
        self.assertEqual(metadata.returncode, 0, metadata.stderr)
        document = json.loads(metadata.stdout)
        self.assertEqual(document['result']['reference']['manifest_sha256'], self.second['sha256'])
        self.assertIn('metadata', document['result']['verification']['scope'].lower())
        verified = self.run_cli('inspect', self.library.root, self.second['id'], self.second['version'],
                                '--verify-payloads', '--json')
        self.assertNotEqual(verified.returncode, 0)
        self.assertTrue(verified.stderr or verified.stdout)

    def test_missing_reference_and_unknown_root_are_safe_errors(self):
        missing = self.run_cli('inspect', self.library.root, 'missing-asset', '1.0.0', '--json')
        self.assertNotEqual(missing.returncode, 0)
        self.assertTrue(missing.stderr or missing.stdout)
        unknown = self.root / 'never-created'
        result = self.run_cli('list', unknown, '--json')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(unknown.exists())

    def _library_bytes(self):
        return {str(path.relative_to(self.library.root)): path.read_bytes()
                for path in self.library.root.rglob('*') if path.is_file()}

    def _commands(self):
        return [('list', self.library.root, '--json'),
                ('inspect', self.library.root, self.second['id'], self.second['version'], '--json')]

    def test_legacy_without_events_is_read_without_creating_a_table(self):
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('DROP TABLE asset_events')
            db.execute('DROP TABLE durability')
        shutil.rmtree(self.library.root / 'records')
        before = self._library_bytes()
        for args in self._commands():
            with self.subTest(command=args[0]):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
                self.assertEqual(self._library_bytes(), before)

    def test_locked_library_never_waits_for_a_writer_or_changes_files(self):
        before = self._library_bytes()
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            for args in self._commands():
                with self.subTest(lock='reserved', command=args[0]):
                    start = time.monotonic()
                    result = self.run_cli(*args)
                    self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
                    self.assertLess(time.monotonic() - start, 4)
            db.execute('ROLLBACK')
            db.execute('BEGIN EXCLUSIVE')
            for args in self._commands():
                with self.subTest(lock='exclusive', command=args[0]):
                    start = time.monotonic()
                    result = self.run_cli(*args)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(json.loads(result.stdout)['error']['code'], 'LIBRARY_STORAGE')
                    self.assertLess(time.monotonic() - start, 4)
            db.execute('ROLLBACK')
        self.assertEqual(self._library_bytes(), before)

    def test_unsealed_ready_is_rejected_without_repair(self):
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('DROP TABLE durability')
        before = self._library_bytes()
        for args in self._commands():
            with self.subTest(command=args[0]):
                result = self.run_cli(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(json.loads(result.stdout)['error']['code'], 'LIBRARY_DURABILITY')
                self.assertEqual(self._library_bytes(), before)

    def test_human_inspection_is_short_and_names_exact_version(self):
        result = self.run_cli('inspect', self.library.root, self.second['id'], self.second['version'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.second['id'], result.stdout)
        self.assertIn(self.second['version'], result.stdout)
        self.assertIn(self.second['sha256'], result.stdout)


class AssetLibraryCliCleanupTests(unittest.TestCase):
    def test_cli_tests_and_helpers_close_all_sqlite_connections_before_cleanup(self):
        opened = []
        open_connections = {}
        leaked = []
        real_connect = sqlite3.connect

        class TrackedConnection(sqlite3.Connection):
            def close(self):
                open_connections.pop(id(self), None)
                super().close()

        def tracking_connect(*args, **kwargs):
            kwargs.setdefault('factory', TrackedConnection)
            connection = real_connect(*args, **kwargs)
            opened.append(connection)
            open_connections[id(connection)] = connection
            return connection

        original_cleanup = tempfile.TemporaryDirectory.cleanup

        def checking_cleanup(directory):
            if open_connections:
                leaked.append((directory.name, len(open_connections)))
                for connection in list(open_connections.values()):
                    connection.close()
            return original_cleanup(directory)

        with patch.object(sqlite3, 'connect', side_effect=tracking_connect), \
             patch.object(tempfile.TemporaryDirectory, 'cleanup', checking_cleanup):
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(AssetLibraryCliTests)
            result = unittest.TestResult()
            suite.run(result)
            temp = tempfile.TemporaryDirectory()
            try:
                root = Path(temp.name).resolve()
                library = AssetLibrary(root / 'library', create=True)
                list_assets(library.root)
                with self.assertRaises(RigError):
                    inspect_asset(library.root, 'missing-asset', '1.0.0')
            finally:
                temp.cleanup()
        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)
        self.assertTrue(opened)
        self.assertEqual(leaked, [])


if __name__ == '__main__':
    unittest.main()
