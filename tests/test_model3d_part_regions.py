"""Measured semantic face-region partition and reversible owner operations."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
from model3d_part_regions import split_regions, combine_regions
from model3d_validation import validate_document
from rig_errors import RigError
from test_model3d_contracts import asset_fixture
from rig_import import load_character_model


class Model3DPartRegions(unittest.TestCase):
    def setUp(self):
        cache = Path.home() / '.cache' / 'creative-studio' / 'tmp'
        cache.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.document = asset_fixture(self.root, 'regions')
        self.document['parts'][0]['material_ids'] = ['material-main']
        self.document['parts'][0]['visible_evidence'] = [deepcopy(self.document['geometry'])]
        self.document['materials'] = [dict(schema_version=1, kind='model3d-material', id='material-main',
            version='1.0.0', name='Fixture material', slot=0, base_color=[.5,.5,.5,1], metallic=0,
            roughness=.5, alpha_mode='OPAQUE', alpha_cutoff=.5, double_sided=False, textures={},
            provenance=deepcopy(self.document['provenance']), evidence_class='synthetic',
            texture_dimensions={}, procedural_parameters=[], projection_evidence=[])]
        self.geometry = load_character_model(self.root / 'regions.glb').geometry
        self.mesh_id = self.geometry.meshes[0].id
        self.face_count = len(self.geometry.meshes[0].triangles)
        # The source revision is explicit and binds the operation to this asset.
        self.revision = self.document['version']
        self.selections = {'body': list(range(self.face_count // 2)),
                           'detail': list(range(self.face_count // 2, self.face_count))}
        self.assertTrue(self.selections['body'] and self.selections['detail'])

    def test_split_and_combine_round_trip_preserves_asset_evidence_and_mesh(self):
        before = deepcopy(self.document)
        split = split_regions(self.document, self.geometry, mesh_id=self.mesh_id,
                              selections=self.selections, source_revision=self.revision)
        self.assertIsNot(split, self.document)
        self.assertEqual(split['parts'][0]['mesh_ids'], [])
        self.assertEqual(split['parts'][0]['mesh_regions'],
                         [dict(mesh_id=self.mesh_id, face_indices=self.selections['body'])])
        detail = next(p for p in split['parts'] if p['id'] == 'detail')
        self.assertEqual(detail['mesh_regions'], [dict(mesh_id=self.mesh_id,
                                                       face_indices=self.selections['detail'])])
        self.assertEqual(detail['material_ids'], before['parts'][0]['material_ids'])
        self.assertEqual(detail['visible_evidence'], before['parts'][0]['visible_evidence'])
        self.assertEqual(split['materials'], before['materials'])
        self.assertEqual(split['sources'], before['sources'])
        self.assertEqual(split['geometry'], before['geometry'])
        self.assertEqual(split['mesh_details'], before['mesh_details'])
        self.assertEqual(split['provenance'], before['provenance'])
        self.assertEqual(validate_document(split, self.root)['geometry_inspected'], True)

        combined = combine_regions(split, self.geometry, part_ids=['body', 'detail'],
                                   new_part='body', source_revision=self.revision)
        self.assertEqual([p['id'] for p in combined['parts']], ['body'])
        self.assertEqual(combined['parts'][0]['mesh_ids'], [self.mesh_id])
        self.assertEqual(combined['parts'][0]['mesh_regions'], [])
        self.assertEqual(combined['materials'], before['materials'])
        self.assertEqual(combined['sources'], before['sources'])
        self.assertEqual(combined['geometry'], before['geometry'])
        self.assertEqual(combined['mesh_details'], before['mesh_details'])
        self.assertEqual(combined['provenance'], before['provenance'])
        self.assertEqual(combined['parts'][0]['visible_evidence'], before['parts'][0]['visible_evidence'])
        self.assertEqual(validate_document(combined, self.root)['geometry_inspected'], True)

    def test_rejects_duplicate_missing_and_out_of_range_face_ownership(self):
        cases = [
            {'body': [0], 'detail': [0]},
            {'body': list(range(self.face_count - 1)), 'detail': []},
            {'body': list(range(self.face_count - 1)) + [self.face_count],
             'detail': list(range(self.face_count // 2, self.face_count))},
        ]
        for selections in cases:
            with self.subTest(selections=selections), self.assertRaises(RigError):
                split_regions(self.document, self.geometry, mesh_id=self.mesh_id,
                              selections=selections, source_revision=self.revision)

    def test_rejects_stale_revision_invalid_geometry_and_mismatched_measurements(self):
        with self.assertRaises(RigError):
            split_regions(self.document, self.geometry, mesh_id=self.mesh_id,
                          selections=self.selections, source_revision='older-revision')
        bad_geometry = deepcopy(self.geometry)
        bad_geometry.meshes[0].triangles = bad_geometry.meshes[0].triangles[:-1]
        with self.assertRaises(RigError):
            split_regions(self.document, bad_geometry, mesh_id=self.mesh_id,
                          selections=self.selections, source_revision=self.revision)
        shifted_geometry = deepcopy(self.geometry)
        shifted_geometry.meshes[0].positions[0, 0] += 10
        with self.assertRaises(RigError):
            split_regions(self.document, shifted_geometry, mesh_id=self.mesh_id,
                          selections=self.selections, source_revision=self.revision)
        with self.assertRaises(RigError):
            split_regions(self.document, self.geometry, mesh_id=self.mesh_id,
                          selections={'body': [0, 1], 'detail': list(range(2, self.face_count))},
                          source_revision=self.revision)

    def test_rejects_split_that_orphans_attachments_hierarchy_or_scoped_uncertainty(self):
        mutations = []
        attached = deepcopy(self.document)
        attached['parts'][0]['attachments'] = ['hand-anchor']
        mutations.append(attached)
        child = deepcopy(self.document)
        child['parts'].append({**deepcopy(child['parts'][0]), 'id': 'child', 'parent': 'body'})
        mutations.append(child)
        scoped = deepcopy(self.document)
        scoped['uncertainties'] = [dict(schema_version=1, kind='model3d-uncertainty', id='u-face',
            version='1.0.0', target=self.mesh_id, classification='procedurally-inferred',
            message='Fixture uncertainty is scoped to one face.', evidence=['original'], confidence=None,
            confidence_method=None, status='pending', scope=dict(level='faces', target=self.mesh_id, indices=[0]),
            inferred_method=None, missing_viewpoints=[], recommended_actions=[])]
        scoped['parts'][0]['uncertainty_ids'] = ['u-face']
        mutations.append(scoped)
        for document in mutations:
            with self.subTest(document=document), self.assertRaises(RigError):
                split_regions(document, self.geometry, mesh_id=self.mesh_id,
                              selections=self.selections, source_revision=self.revision)

    def test_combine_requires_compatible_regions_and_current_revision(self):
        split = split_regions(self.document, self.geometry, mesh_id=self.mesh_id,
                              selections=self.selections, source_revision=self.revision)
        with self.assertRaises(RigError):
            combine_regions(split, self.geometry, part_ids=['body', 'detail'],
                            new_part='body', source_revision='stale')
        incompatible = deepcopy(split)
        next(part for part in incompatible['parts'] if part['id'] == 'detail')['material_ids'] = []
        with self.assertRaises(RigError):
            combine_regions(incompatible, self.geometry, part_ids=['body', 'detail'],
                            new_part='body', source_revision=self.revision)
        orphaned = deepcopy(split)
        orphaned['uncertainties'] = [dict(schema_version=1, kind='model3d-uncertainty', id='detail-note',
            version='1.0.0', target='detail', classification='observed', message='Keep this part-level note.',
            evidence=['original'], confidence=None, confidence_method=None, status='pending',
            scope=dict(level='part', target='detail', indices=[]), inferred_method=None,
            missing_viewpoints=[], recommended_actions=[])]
        next(part for part in orphaned['parts'] if part['id'] == 'detail')['uncertainty_ids'] = ['detail-note']
        with self.assertRaises(RigError):
            combine_regions(orphaned, self.geometry, part_ids=['body', 'detail'],
                            new_part='body', source_revision=self.revision)


if __name__ == '__main__':
    unittest.main()
