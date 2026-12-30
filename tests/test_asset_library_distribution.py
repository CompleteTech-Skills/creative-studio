"""Actionable distribution reports over exact library references."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_distribution import explain_distribution

ROOT = Path(__file__).resolve().parents[1]


class DistributionReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.manifest = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text())
        self.sources = {}
        for item in self.manifest['files']:
            source = self.root / item['path']
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes((ROOT / 'examples/asset-library-foundation' / item['path']).read_bytes())
            self.sources[item['path']] = source

    def register(self, manifest):
        return self.library.register(seal(manifest), self.sources)

    def test_restricted_ancestor_shared_dependency_and_fixture_are_reported_without_mutation(self):
        base = deepcopy(self.manifest)
        base['publication']['distribution'] = 'restricted'
        restricted = self.register(base)

        derived = deepcopy(base)
        derived['version'] = '1.0.1'
        derived['metadata']['description'] = 'Derived fixture with a shared ancestor'
        derived['dependencies'] = [dict(target=restricted, purpose='shared source', required=True,
                                        origin='imported', relationship='direct', capabilities=[])]
        derived['provenance']['parents'] = [restricted]
        derived_ref = self.register(derived)

        sibling = deepcopy(base)
        sibling['version'] = '1.0.2'
        sibling['metadata']['description'] = 'Another consumer of the same dependency'
        sibling['dependencies'] = [dict(target=restricted, purpose='shared source', required=True,
                                        origin='imported', relationship='direct', capabilities=[])]
        sibling_ref = self.register(sibling)

        before = [self.library.resolve(ref) for ref in (restricted, derived_ref, sibling_ref)]
        report = explain_distribution(self.library, [derived_ref, sibling_ref], 'share', max_assets=8)
        self.assertEqual(report['status'], 'blocked')
        findings = report['findings']
        self.assertTrue(any(x.get('status') == 'restricted' and x.get('reference') == restricted
                            for x in findings))
        self.assertTrue(any(x.get('status') == 'fixture' for x in findings))
        self.assertEqual(report, explain_distribution(self.library, [derived_ref, sibling_ref], 'share', max_assets=8))
        self.assertEqual(before, [self.library.resolve(ref) for ref in (restricted, derived_ref, sibling_ref)])

    def test_undeclared_use_is_distinct_from_distribution_restriction(self):
        reference = self.register(deepcopy(self.manifest))
        report = explain_distribution(self.library, [reference], 'commercial')
        self.assertEqual(report['status'], 'blocked')
        self.assertTrue(any(x.get('status') == 'undeclared-use' for x in report['findings']))
        self.assertFalse(any(x.get('status') == 'restricted' for x in report['findings']))

    def test_missing_permission_bytes_is_distinct_and_license_bytes_do_not_grant_rights(self):
        manifest = deepcopy(self.manifest)
        permission_path = self.root / 'permission.txt'
        permission_path.write_bytes(b'Permission evidence fixture; no legal evaluation is performed.\n')
        permission = file_record(permission_path, 'source/permission.txt', 'permission', False)
        manifest['files'].append(permission)
        manifest['publication']['inventory'].append(permission['path'])
        manifest['provenance']['permissions'] = [permission]
        sources = dict(self.sources, **{permission['path']: permission_path})
        reference = self.library.register(seal(manifest), sources)
        original = self.library.read_file

        def missing_permission(ref, path):
            if path == 'source/permission.txt':
                from rig_errors import RigError
                raise RigError('LIBRARY_MISSING', 'Fixture evidence unavailable.')
            return original(ref, path)

        with patch.object(self.library, 'read_file', side_effect=missing_permission):
            report = explain_distribution(self.library, [reference], 'share')
        self.assertEqual(report['status'], 'blocked')
        self.assertTrue(any(x.get('status') == 'missing-evidence' for x in report['findings']))
        self.assertFalse(any(x.get('status') == 'ready' for x in report['findings']))


if __name__ == '__main__':
    unittest.main()
