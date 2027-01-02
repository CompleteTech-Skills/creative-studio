"""Offline recovery of one exact file from explicitly supplied libraries."""
from contextlib import closing
from copy import deepcopy
import os
import sqlite3
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary, MAX_VERSIONS, file_record
from asset_library_contracts import seal
from asset_library_versions import AssetVersions
from asset_library_repair import recover_file
from rig_errors import RigError
import test_asset_library as foundation_fixture


class AssetLibraryRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        fixture = foundation_fixture.AssetLibraryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.destination = fixture.library
        self.reference = fixture.register()
        self.path = 'mesh/triangle.obj'
        self.payload = fixture.mesh.read_bytes()

    def donor(self, name, payload=None):
        root = self.root / name
        library = AssetLibrary(root, create=True)
        fixture = foundation_fixture.AssetLibraryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        if payload is not None:
            fixture.mesh.write_bytes(payload)
            revised = deepcopy(fixture.manifest)
            record = file_record(fixture.mesh, 'mesh/triangle.obj', 'geometry')
            revised['files'][0] = record
            revised['provenance']['sources'] = [record]
            manifest = seal(revised)
        else:
            manifest = fixture.manifest
        return library, library.register(manifest, fixture.sources)

    def corrupt_index_blob(self):
        with closing(sqlite3.connect(self.destination.database)) as db, db:
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?',
                       (b'corrupt local index payload', self.fixture.files[0]['sha256']))

    def test_valid_alternate_donor_repairs_exact_blob_and_reports_identity(self):
        self.corrupt_index_blob()
        donor, donor_ref = self.donor('alternate')
        result = recover_file(self.destination, self.reference, self.path, [donor])
        self.assertEqual(result['status'], 'repaired')
        self.assertEqual(result['donor'], donor_ref)
        self.assertEqual(self.destination.read_file(self.reference, self.path), self.payload)

    def test_repair_reports_target_repaired_when_sibling_blob_is_damaged(self):
        license_record = self.fixture.files[1]
        with closing(sqlite3.connect(self.destination.database)) as db, db:
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?',
                       (b'damaged requested payload', self.fixture.files[0]['sha256']))
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?',
                       (b'damaged sibling payload', license_record['sha256']))
        donor, _ = self.donor('sibling-damage-donor')

        result = recover_file(self.destination, self.reference, self.path, [donor])

        self.assertEqual(result['status'], 'repaired')
        self.assertTrue(result['file_verified'])
        self.assertFalse(result['dependency_closure_verified'])
        self.assertEqual(self.destination.read_own_file_payload(self.reference, self.path), self.payload)

    def test_max_version_bound_uses_library_limit_for_first_donor_query(self):
        self.corrupt_index_blob()
        donor, _ = self.donor('max-bound-donor')
        with patch.object(donor, 'list_references', wraps=donor.list_references) as list_refs:
            result = recover_file(self.destination, self.reference, self.path,
                                  [donor], max_versions=MAX_VERSIONS)

        self.assertEqual(list_refs.call_args.kwargs['limit'], MAX_VERSIONS)
        self.assertEqual(result['status'], 'repaired')

    def test_wrong_same_name_donor_is_rejected_without_mutation(self):
        self.corrupt_index_blob()
        wrong, _ = self.donor('wrong', b'different bytes with the same logical filename')
        result = recover_file(self.destination, self.reference, self.path, [wrong])
        self.assertEqual(result['status'], 'unrepaired')
        with self.assertRaises(RigError):
            self.destination.read_file(self.reference, self.path)

    def test_healthy_destination_is_left_unchanged(self):
        donor, _ = self.donor('unused')
        result = recover_file(self.destination, self.reference, self.path, [donor])
        self.assertEqual(result['status'], 'healthy')
        self.assertEqual(self.destination.read_file(self.reference, self.path), self.payload)

    def test_repair_reports_unrelated_dependency_failure(self):
        dependency_manifest = deepcopy(self.fixture.manifest)
        dependency_manifest['identity']['id'] = 'dependency-triangle'
        dependency_license = self.root / 'dependency-license.txt'
        dependency_license.write_bytes(b'unique dependency license evidence')
        license_record = file_record(dependency_license, 'source/license.txt', 'license', False)
        dependency_manifest['files'][1] = license_record
        dependency_manifest['provenance']['license_evidence'] = [license_record]
        dependency_manifest['provenance']['sources'] = [dependency_manifest['files'][0]]
        dependency = self.destination.register(seal(dependency_manifest),
                                               {**self.fixture.sources, 'source/license.txt': dependency_license})
        dependent_manifest = deepcopy(self.fixture.manifest)
        dependent_manifest['identity']['id'] = 'dependent-triangle'
        dependent_manifest['dependencies'] = [dict(target=dependency, purpose='mesh', required=True,
                                                   origin='authored', relationship='direct', capabilities=[])]
        dependent = self.destination.register(seal(dependent_manifest), self.fixture.sources)
        # Damage a blob used only by the pinned dependency, leaving the requested
        # file's own record identifiable from its manifest.
        with closing(sqlite3.connect(self.destination.database)) as db, db:
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?',
                       (b'damaged dependency payload', license_record['sha256']))
        self.corrupt_index_blob()
        donor, donor_ref = self.donor('dependency-donor')
        result = recover_file(self.destination, dependent, self.path, [donor])
        self.assertEqual(result['status'], 'repaired')
        self.assertEqual(result['donor'], donor_ref)
        self.assertIsNotNone(result['dependency_error'])
        with self.assertRaises(RigError):
            self.destination.read_file(dependent, self.path)

    def test_intact_target_with_damaged_dependency_skips_donor_search(self):
        dependency_manifest = deepcopy(self.fixture.manifest)
        dependency_manifest['identity']['id'] = 'dependency-triangle'
        dependency_license = self.root / 'dependency-license.txt'
        dependency_license.write_bytes(b'unique dependency license evidence')
        license_record = file_record(dependency_license, 'source/license.txt', 'license', False)
        dependency_manifest['files'][1] = license_record
        dependency_manifest['provenance']['license_evidence'] = [license_record]
        dependency_manifest['provenance']['sources'] = [dependency_manifest['files'][0]]
        dependency = self.destination.register(seal(dependency_manifest),
                                               {**self.fixture.sources, 'source/license.txt': dependency_license})
        dependent_manifest = deepcopy(self.fixture.manifest)
        dependent_manifest['identity']['id'] = 'dependent-triangle'
        dependent_manifest['dependencies'] = [dict(target=dependency, purpose='mesh', required=True,
                                                   origin='authored', relationship='direct', capabilities=[])]
        dependent = self.destination.register(seal(dependent_manifest), self.fixture.sources)
        with closing(sqlite3.connect(self.destination.database)) as db, db:
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?',
                       (b'damaged dependency payload', license_record['sha256']))
        donor, _ = self.donor('unused-dependency-donor')

        with patch.object(donor, 'read_own_file', wraps=donor.read_own_file) as donor_read:
            result = recover_file(self.destination, dependent, self.path, [donor])

        donor_read.assert_not_called()
        self.assertEqual(result['status'], 'healthy')
        self.assertFalse(result['repaired'])
        self.assertEqual(result['donor_versions_scanned'], 0)
        self.assertEqual(result['destination_status'], 'dependencies-incomplete')
        self.assertTrue(result['dependency_failures'])
        self.assertEqual(self.destination.read_own_file_payload(dependent, self.path), self.payload)

    def test_versions_and_promoted_selection_are_preserved(self):
        versions = AssetVersions(self.destination)
        versions.promote(self.reference, expected_revision=0)
        updated = deepcopy(self.fixture.manifest)
        updated['version'] = '2.0.0'
        updated['metadata']['description'] = 'Second retained version'
        second = self.destination.register(seal(updated), self.fixture.sources)
        before_history = self.destination.list_references()
        self.corrupt_index_blob()
        donor, _ = self.donor('preservation-donor')
        recover_file(self.destination, self.reference, self.path, [donor])
        self.assertEqual(self.destination.list_references(), before_history)
        self.assertEqual(versions.state('triangle')['promoted'], self.reference)
        self.assertIn(second, self.destination.list_references())

    # Public delivery treats unexpected skips as failures, and Windows accounts
    # may not create symlinks, so define this test only on POSIX.
    if os.name == 'posix':
        def test_repair_fixture_accepts_a_symlinked_temp_directory(self):
            temporary_directory = tempfile.TemporaryDirectory
            with tempfile.TemporaryDirectory() as outer:
                outer = Path(outer).resolve()
                link = outer / 'temp-link'
                link.symlink_to(outer, target_is_directory=True)

                class LinkedTemporaryDirectory:
                    def __init__(self):
                        self._actual = temporary_directory(dir=outer)
                        self.name = str(link / Path(self._actual.name).name)

                    def cleanup(self):
                        self._actual.cleanup()

                case = AssetLibraryRepairTests('test_repair_reports_unrelated_dependency_failure')
                with patch(__name__ + '.tempfile',
                           SimpleNamespace(TemporaryDirectory=LinkedTemporaryDirectory)):
                    case.setUp()
                    try:
                        case.test_repair_reports_unrelated_dependency_failure()
                    finally:
                        case.doCleanups()
