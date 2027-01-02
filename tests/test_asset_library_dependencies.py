"""Read-only exact dependency graph reports."""
from copy import deepcopy
import sqlite3
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary
from asset_library_contracts import seal
from asset_library_dependencies import dependency_report
import test_asset_library as foundation_fixture


class DependencyReportTests(unittest.TestCase):
    def setUp(self):
        fixture = foundation_fixture.AssetLibraryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.library = fixture.library

    def register(self, asset_id, *, version='1.0.0', dependencies=()):
        manifest = deepcopy(self.fixture.manifest)
        manifest['identity']['id'] = asset_id
        manifest['identity']['slug'] = asset_id
        manifest['version'] = version
        manifest['dependencies'] = [dict(target=ref, purpose=purpose, required=required,
            origin=origin, relationship=relationship, capabilities=[])
            for ref, purpose, required, origin, relationship in dependencies]
        return self.library.register(seal(manifest), self.fixture.sources)

    @staticmethod
    def edge(ref, purpose='input', required=True, origin='authored', relationship='direct'):
        return ref, purpose, required, origin, relationship

    def test_diamond_preserves_declared_edges_and_computes_consumers(self):
        texture = self.register('texture')
        prop_v1 = self.register('prop', version='1.0.0')
        prop_v2 = self.register('prop', version='2.0.0')
        left = self.register('left', dependencies=[self.edge(texture, 'albedo', True, 'imported')])
        right = self.register('right', dependencies=[self.edge(texture, 'normal', False, 'discovered')])
        scene = self.register('scene', dependencies=[self.edge(left, 'model'), self.edge(right, 'detail')])
        unrelated = self.register('unrelated')

        report = dependency_report(self.library, texture)

        self.assertTrue(report['complete'])
        self.assertEqual(report['cycles'], [])
        albedo = next(row for row in report['declared_edges'] if row['purpose'] == 'albedo')
        self.assertEqual((albedo['source'], albedo['target']), (left, texture))
        self.assertEqual((albedo['origin'], albedo['relationship'], albedo['required']),
                         ('imported', 'direct', True))
        self.assertEqual(report['reachable'], [])
        self.assertEqual(report['consumers'], [
            {'reference': left, 'distance': 1, 'kind': 'direct'},
            {'reference': right, 'distance': 1, 'kind': 'direct'},
            {'reference': scene, 'distance': 2, 'kind': 'transitive'},
        ])
        self.assertEqual(prop_v1['id'], prop_v2['id'])
        self.assertNotEqual(prop_v1['version'], prop_v2['version'])
        self.assertNotIn(prop_v2, [row['reference'] for row in report['consumers']])
        self.assertNotIn(unrelated, [row['reference'] for row in report['consumers']])
        self.assertEqual(report, dependency_report(self.library, texture))

    def test_root_reachability_conflicting_pins_and_missing_payload_path(self):
        prop_v1 = self.register('prop', version='1.0.0')
        prop_v2 = self.register('prop', version='2.0.0')
        root = self.register('scene', dependencies=[self.edge(prop_v1), self.edge(prop_v2)])
        digest = self.fixture.files[0]['sha256']
        with sqlite3.connect(self.library.database) as db:
            db.execute('DELETE FROM blobs WHERE sha256=?', (digest,))

        report = dependency_report(self.library, root)

        self.assertFalse(report['complete'])
        self.assertEqual(report['reachable'], [prop_v1, prop_v2])
        self.assertEqual(report['conflicts'], [{'id': 'prop', 'versions': ['1.0.0', '2.0.0']}])
        self.assertEqual(report['payload_missing'], [
            {'reference': prop_v1, 'files': ['mesh/triangle.obj']},
            {'reference': prop_v2, 'files': ['mesh/triangle.obj']},
            {'reference': root, 'files': ['mesh/triangle.obj']},
        ])
        self.assertEqual([row['path'] for row in report['missing_paths']],
                         [[root], [root, prop_v1], [root, prop_v2]])

    def test_reports_every_missing_payload_in_one_version(self):
        root = self.register('scene')
        with sqlite3.connect(self.library.database) as db:
            db.execute('DELETE FROM blobs WHERE sha256 IN (?, ?)',
                       (self.fixture.files[0]['sha256'], self.fixture.files[1]['sha256']))

        report = dependency_report(self.library, root)

        expected_paths = ['mesh/triangle.obj', 'source/license.txt']
        self.assertEqual(report['payload_missing'], [
            {'reference': root, 'files': expected_paths},
        ])
        self.assertEqual(report['missing_paths'], [
            {'path': [root], 'files': expected_paths},
        ])

    def test_malformed_cycle_is_reported_deterministically(self):
        a = self.register('a')
        b = self.register('b')
        original_inspect = self.library.inspect
        manifests = {a['id']: original_inspect(a), b['id']: original_inspect(b)}
        manifests['a']['dependencies'] = [dict(target=b, purpose='cycle', required=True,
            origin='authored', relationship='direct', capabilities=[])]
        manifests['b']['dependencies'] = [dict(target=a, purpose='cycle', required=True,
            origin='authored', relationship='direct', capabilities=[])]

        def malformed_inspect(reference, *, verify_payloads=True):
            return deepcopy(manifests[reference['id']])

        with patch.object(self.library, 'inspect', side_effect=malformed_inspect):
            report = dependency_report(self.library, a)
            again = dependency_report(self.library, a)

        self.assertEqual(report, again)
        self.assertEqual(report['cycles'], [{'path': [a, b, a]}])
        self.assertTrue(report['complete'])


if __name__ == '__main__':
    unittest.main()
