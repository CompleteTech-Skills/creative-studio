"""Acceptance coverage for read-only asset-library payload validation."""
from contextlib import closing
import sqlite3
import unittest

import test_asset_library as library_fixture
from rig_errors import RigError


class LibraryPayloadValidationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = library_fixture.AssetLibraryTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.reference = self.fixture.register()
        self.manifest = self.fixture.manifest
        self.payload_record = self.manifest['files'][0]
        self.original_payload = self.fixture.mesh.read_bytes()

    def assert_validation_preserves_manifest(self, expected_error=None):
        before = self.fixture.library.inspect(self.reference, verify_payloads=False)
        if expected_error is None:
            self.assertEqual(self.fixture.library.resolve(self.reference), self.manifest)
        else:
            with self.assertRaises(RigError) as rejected:
                self.fixture.library.resolve(self.reference)
            self.assertEqual(rejected.exception.report['code'], 'LIBRARY_CORRUPT')
            self.assertEqual(rejected.exception.report['asset'], self.payload_record['path'])
        after = self.fixture.library.inspect(self.reference, verify_payloads=False)
        self.assertEqual(before, self.manifest)
        self.assertEqual(after, self.manifest)

    def test_hash_bound_payload_validation_rejects_changes_and_missing_bytes_read_only(self):
        self.assert_validation_preserves_manifest()

        corrupted = bytes([self.original_payload[0] ^ 1]) + self.original_payload[1:]
        blob = self.fixture.library.storage.root / 'blobs' / self.payload_record['sha256']
        blob.write_bytes(corrupted)
        with closing(sqlite3.connect(self.fixture.library.database)) as db, db:
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?',
                       (corrupted, self.payload_record['sha256']))
        self.assert_validation_preserves_manifest(expected_error=True)

        blob.write_bytes(self.original_payload)
        with closing(sqlite3.connect(self.fixture.library.database)) as db, db:
            db.execute('DELETE FROM blobs WHERE sha256=?', (self.payload_record['sha256'],))
        self.assert_validation_preserves_manifest(expected_error=True)

        with closing(sqlite3.connect(self.fixture.library.database)) as db, db:
            db.execute('INSERT INTO blobs VALUES(?,?)',
                       (self.payload_record['sha256'], self.original_payload))
        self.assert_validation_preserves_manifest()


if __name__ == '__main__':
    unittest.main()
