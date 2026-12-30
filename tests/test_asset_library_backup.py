"""Offline verification of portable AssetLibrary backup receipts."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from asset_library import AssetLibrary
from asset_library_contracts import canonical_bytes, seal
from rig_errors import RigError
from asset_library_backup import verify_backup
import test_asset_library as foundation_fixture


class BackupReceiptTests(unittest.TestCase):
    def setUp(self):
        fixture = foundation_fixture.AssetLibraryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.library = fixture.library
        self.root = fixture.root

    def add_second_version(self):
        manifest = deepcopy(self.fixture.manifest)
        manifest['version'] = '2.0.0'
        return self.library.register(seal(manifest), self.fixture.sources)

    def backup_and_relocate(self, label='portable'):
        source = self.root / 'backup-source'
        receipt = self.library.backup(source)
        moved = self.root / label
        source.rename(moved)
        self.assertFalse(source.exists())
        return moved, receipt

    def test_real_moved_backup_recomputes_receipt_with_shared_blobs_annotations_and_events(self):
        reference = self.library.register(self.fixture.manifest, self.fixture.sources)
        self.add_second_version()
        self.library.update_annotations(reference, expected_revision=0,
                                        tags=['retained'], favorite=True, note='portable')
        self.library.append_event('lifecycle.triangle', expected_revision=0,
                                  document={'kind': 'reviewed'})
        moved, receipt = self.backup_and_relocate()
        self.assertEqual(receipt['blobs'], 2)  # Both versions share the same two blobs.
        self.assertEqual(verify_backup(moved, receipt), receipt)

    def test_missing_blob_is_reported_as_damaged_data(self):
        self.library.register(self.fixture.manifest, self.fixture.sources)
        moved, receipt = self.backup_and_relocate()
        blob = next((moved / 'records' / 'blobs').iterdir())
        blob.unlink()
        with self.assertRaises(RigError) as caught:
            verify_backup(moved, receipt)
        self.assertIn('damage', str(caught.exception).lower())

    def test_changed_supplied_receipt_is_distinguished_from_damaged_backup(self):
        self.library.register(self.fixture.manifest, self.fixture.sources)
        moved, receipt = self.backup_and_relocate()
        changed = dict(receipt, snapshot='0' * 64)
        with self.assertRaises(RigError) as caught:
            verify_backup(moved, changed)
        self.assertIn('receipt', str(caught.exception).lower())

    def test_receipt_fields_and_integer_types_are_exact(self):
        self.library.register(self.fixture.manifest, self.fixture.sources)
        moved, receipt = self.backup_and_relocate()
        for invalid in (dict(receipt, extra=True), dict(receipt, versions=True)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(RigError) as caught:
                    verify_backup(moved, invalid)
                self.assertIn('receipt', str(caught.exception).lower())

    def test_retained_receipt_path_is_bounded_and_verified(self):
        self.library.register(self.fixture.manifest, self.fixture.sources)
        moved, receipt = self.backup_and_relocate()
        retained = self.root / 'retained.json'
        retained.write_bytes(canonical_bytes(receipt))
        self.assertEqual(verify_backup(moved, retained), receipt)
        retained.write_bytes(b' ' * (16 * 1024 + 1))
        with self.assertRaises(RigError) as caught:
            verify_backup(moved, retained)
        self.assertIn('receipt', str(caught.exception).lower())

    def test_local_command_accepts_a_moved_backup_and_retained_receipt(self):
        self.library.register(self.fixture.manifest, self.fixture.sources)
        moved, receipt = self.backup_and_relocate()
        retained = self.root / 'retained.json'
        retained.write_bytes(canonical_bytes(receipt))
        environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts'))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / 'scripts' / 'asset_library_backup.py'),
             str(moved), str(retained)], capture_output=True, text=True, env=environment, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), receipt)

    def test_older_consistent_backup_with_equal_counts_does_not_match_newer_receipt(self):
        self.library.register(self.fixture.manifest, self.fixture.sources)
        old, old_receipt = self.backup_and_relocate('old-backup')
        newer_reference = self.add_second_version()
        current = self.root / 'current-backup'
        current_receipt = self.library.backup(current)
        self.assertEqual(old_receipt['blobs'], current_receipt['blobs'])
        self.assertEqual(old_receipt['versions'] + 1, current_receipt['versions'])
        with self.assertRaises(RigError):
            verify_backup(old, current_receipt)
        self.assertEqual(verify_backup(old, old_receipt), old_receipt)

    def test_annotation_only_change_changes_snapshot_even_when_counts_match(self):
        reference = self.library.register(self.fixture.manifest, self.fixture.sources)
        original, original_receipt = self.backup_and_relocate('before-annotation')
        self.library.update_annotations(reference, expected_revision=0,
                                        tags=['changed'], favorite=False, note='later')
        later = self.root / 'after-annotation'
        later_receipt = self.library.backup(later)
        self.assertEqual(original_receipt['versions'], later_receipt['versions'])
        self.assertEqual(original_receipt['blobs'], later_receipt['blobs'])
        self.assertNotEqual(original_receipt['snapshot'], later_receipt['snapshot'])
        with self.assertRaises(RigError):
            verify_backup(original, later_receipt)


if __name__ == '__main__':
    unittest.main()
