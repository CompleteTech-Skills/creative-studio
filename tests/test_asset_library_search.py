"""Offline search indexes are derived from verified, exact library versions."""
import sqlite3
from pathlib import Path
import tempfile
import unittest

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_search import SearchIndex
from rig_errors import RigError


class AssetLibrarySearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.index = SearchIndex(self.library, self.root / 'search.sqlite3')
        self.sources = {}
        self.refs = []

    def add_asset(self, identity, version='1.0.0', description='blue ceramic cup', *,
                  category='prop', keywords=None, capabilities=None, allowed=None,
                  fmt='obj', compatibility=None):
        payload = self.root / (identity + '-' + version + '.obj')
        payload.write_bytes(b'o ' + identity.encode() + b'\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        file = file_record(payload, 'mesh/' + identity + '.obj', 'geometry')
        license_path = self.root / (identity + '-' + version + '-license.txt')
        license_path.write_bytes(b'Fixture geometry; CC0-1.0.\n')
        license_file = file_record(license_path, 'source/' + identity + '-license.txt', 'license', False)
        manifest = seal(dict(schema_version=1, kind='asset-library-version',
            identity=dict(id=identity, namespace='fixtures', library='search-test', slug=identity,
                name=identity.title(), kind='prop', subtype='mesh', created_at='2026-10-23T00:00:00Z',
                attribution='Fixture author', owner='Fixture author'), version=version,
            files=[file, license_file], dependencies=[], metadata=dict(description=description, category=category,
                author='Fixture author', publisher='Fixture author', source_url='local:fixture',
                license='CC0-1.0', allowed_uses=allowed or ['test'], keywords=keywords or [],
                style_refs=[], capabilities=capabilities or [], review_status='unreviewed'),
            compatibility=compatibility or dict(coordinate_system='right-handed-y-up-z-forward',
                unit_scale=1, rig_signature=[], skeleton_signature=[], material_capabilities=[],
                texture_channels=[], animation_channels=[], renderers=[], formats=[fmt],
                extensions=[], consumer_capabilities=[]), previews=[],
            provenance=dict(method='fixture', origin='Test geometry', fixture=True, sources=[file],
                provider=[], tools=[], parents=[], edits=[], license_evidence=[license_file], permissions=[],
                uncertainty=['Fixture only']),
            publication=dict(visibility='private', distribution='not-evaluated',
                license_evaluation='evidence-retained', inventory=[file['path'], license_file['path']],
                verification='payload-verified', integration='not-exercised')))
        ref = self.library.register(manifest, {file['path']: payload, license_file['path']: license_path})
        self.refs.append(ref)
        return ref

    def test_registered_assets_ties_filters_and_explanations(self):
        a = self.add_asset('alpha', description='ceramic blue cup', keywords=['drinkware'], capabilities=['stackable'])
        b = self.add_asset('beta', description='blue ceramic cup', keywords=['drinkware'], capabilities=['stackable'])
        self.index.rebuild()
        with sqlite3.connect(self.index.path) as db:
            self.assertIsNotNone(db.execute("SELECT name FROM sqlite_master WHERE name='search_fts'").fetchone())
        result = self.index.search('blue ceramic', filters={'category': 'prop', 'allowed_use': 'test',
            'format': 'obj', 'capability': 'stackable'}, limit=10)
        rows = result['results']
        self.assertEqual([row['id'] for row in rows], ['alpha', 'beta'])
        self.assertEqual([row['version'] for row in rows], ['1.0.0', '1.0.0'])
        self.assertEqual(rows[0]['sha256'], self.library.resolve(a)['manifest_sha256'])
        for row in rows:
            self.assertTrue(row['matched_fields'])
            self.assertTrue(row['rank_reason'])

    def test_version_tie_breaks_and_incompatible_filter(self):
        older = self.add_asset('cup', '1.0.0', description='blue cup')
        newer = self.add_asset('cup', '1.1.0', description='blue cup')
        self.add_asset('other', '1.0.0', description='blue cup', fmt='fbx')
        self.index.rebuild()
        rows = self.index.search('blue cup', filters={'format': 'obj'}, limit=10)['results']
        self.assertEqual([(row['id'], row['version']) for row in rows], [('cup', '1.1.0'), ('cup', '1.0.0')])
        self.assertNotIn('other', [row['id'] for row in rows])
        self.assertEqual(rows[-1]['sha256'], self.library.resolve(older)['manifest_sha256'])
        self.assertEqual(rows[0]['sha256'], self.library.resolve(newer)['manifest_sha256'])

    def test_changed_annotations_and_query_reject_old_cursor(self):
        ref = self.add_asset('annotated', description='ceramic cup')
        other = self.add_asset('other', description='ceramic cup')
        self.index.rebuild()
        self.library.update_annotations(ref, expected_revision=0, tags=['mug'], favorite=False, note='daily')
        self.library.update_annotations(other, expected_revision=0, tags=['mug'], favorite=False, note='daily')
        with self.assertRaises(RigError):
            self.index.search('mug', limit=1)
        self.index.rebuild()
        first = self.index.search('mug', limit=1)
        self.assertIsNotNone(first['next_cursor'])
        self.assertIn('tags', first['results'][0]['matched_fields'])
        with self.assertRaises(RigError):
            self.index.search('cup', limit=1, cursor=first['next_cursor'])

    def test_selection_change_rejects_cursor_and_rebuild_sees_new_asset(self):
        self.add_asset('first', description='red bowl')
        self.add_asset('second', description='red bowl')
        self.index.rebuild()
        first = self.index.search('red bowl', limit=1)
        self.assertIsNotNone(first['next_cursor'])
        self.add_asset('third', description='red bowl')
        with self.assertRaises(RigError):
            self.index.search('red bowl', limit=1, cursor=first['next_cursor'])
        self.index.rebuild()
        self.assertEqual(len(self.index.search('red bowl', limit=10)['results']), 3)

    def test_missing_payload_fails_closed(self):
        ref = self.add_asset('vanished', description='green vase')
        self.index.rebuild()
        with sqlite3.connect(self.library.database) as db:
            digest = self.library.resolve(ref)['files'][0]['sha256']
            db.execute('DELETE FROM blobs WHERE sha256=?', (digest,))
        with self.assertRaises(RigError):
            self.index.search('green vase', limit=10)


if __name__ == '__main__':
    unittest.main()
