"""Read-only verification of generated Scene3D environment projects in AssetLibrary."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from rig_errors import RigError
from scene3d_environment import create_environment
import asset_library_environment
from asset_library_environment import validate_environment


class EnvironmentVerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / 'room-project'
        create_environment(self.project, dict(
            id='test-room', version=1, seed=7, generator='rooms',
            parameters=dict(rooms=1, width=4, depth=6, height=3, thickness=.2,
                            windows=False, external_door=False), budget=16))
        self.library = AssetLibrary(self.root / 'library', create=True)

    def register(self, *, kind='environment', mutate=None):
        sources = {p.relative_to(self.project).as_posix(): p
                   for p in self.project.rglob('*') if p.is_file()}
        records = [file_record(path, name, 'project') for name, path in sorted(sources.items())]
        manifest = dict(
            schema_version=1, kind='asset-library-version',
            identity=dict(id='generated-' + kind, namespace='fixtures', library='test-library',
                          slug='generated-' + kind, name='Generated room', kind=kind, subtype='scene3d-project',
                          created_at='2026-10-23T00:00:00Z', attribution='Test author', owner='Test author'),
            version='1.0.0', files=records, dependencies=[],
            metadata=dict(description='Generated room fixture', category='environment', author='Test author',
                          publisher='Test author', source_url='local:test-fixture', license='CC0-1.0',
                          allowed_uses=['test'], keywords=['room'], style_refs=[], capabilities=['mesh'],
                          review_status='unreviewed'),
            compatibility=dict(coordinate_system='right-handed-y-up-z-forward', unit_scale=1,
                               rig_signature=[], skeleton_signature=[], material_capabilities=[],
                               texture_channels=[], animation_channels=[], renderers=[], formats=['json', 'obj'],
                               extensions=[], consumer_capabilities=[]), previews=[], provenance=dict(
                method='fixture', origin='Procedurally generated test room', fixture=True,
            sources=records, provider=[], tools=[], parents=[], edits=[], license_evidence=records[:1],
                permissions=[], uncertainty=['Visual review not performed']),
            publication=dict(visibility='private', distribution='not-evaluated',
                             license_evaluation='evidence-retained', inventory=list(sources),
                             verification='payload-verified', integration='not-exercised'))
        if mutate:
            mutate(manifest, sources)
        return self.library.register(seal(manifest), sources)

    def test_real_generated_room_has_independently_expected_dimensions(self):
        reference = self.register()
        report = validate_environment(self.library, reference)
        self.assertEqual(report['reference'], reference)
        geometry = report['geometry']
        self.assertGreater(geometry['mesh_node_count'], 0)
        self.assertGreater(geometry['vertex_count'], 0)
        self.assertGreater(geometry['triangle_count'], 0)
        # The room generator adds wall thickness outside the four by six
        # interior floor footprint and floor/ceiling thickness outside height.
        bounds = geometry['bounds']
        self.assertAlmostEqual(bounds['maximum'][0] - bounds['minimum'][0], 4.2, places=6)
        self.assertAlmostEqual(bounds['maximum'][1] - bounds['minimum'][1], 3.4, places=6)
        self.assertAlmostEqual(bounds['maximum'][2] - bounds['minimum'][2], 6.2, places=6)
        self.assertTrue(report['source_files'])
        self.assertEqual(report['review_status'], 'unreviewed')
        self.assertFalse(report['production_approved'])

    def test_missing_mesh_is_refused(self):
        reference = self.register()
        with patch.object(asset_library_environment, 'load_meshes', return_value={}), self.assertRaises(RigError):
            validate_environment(self.library, reference)

    def test_bad_content_reference_is_refused(self):
        reference = self.register()
        broken = dict(reference, sha256='0' * 64)
        with self.assertRaises(RigError):
            validate_environment(self.library, broken)

    def test_unrelated_category_and_excess_inventory_budget_are_refused(self):
        unrelated = self.register(kind='prop')
        with self.assertRaises(RigError):
            validate_environment(self.library, unrelated)
        environment = self.register()
        with self.assertRaises(RigError):
            validate_environment(self.library, environment, max_bytes=1)


if __name__ == '__main__':
    unittest.main()
