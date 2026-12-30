"""Subprocess coverage for read-only local asset library discovery."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_versions import AssetVersions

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
        with sqlite3.connect(self.library.database) as db:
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

    def test_human_inspection_is_short_and_names_exact_version(self):
        result = self.run_cli('inspect', self.library.root, self.second['id'], self.second['version'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.second['id'], result.stdout)
        self.assertIn(self.second['version'], result.stdout)
        self.assertIn(self.second['sha256'], result.stdout)


if __name__ == '__main__':
    unittest.main()
