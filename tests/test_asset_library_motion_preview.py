"""Hash-bound timed previews of an exact stored native rig animation."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_motion_preview import create_motion_preview
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'examples/rig-3d/robotic/exports/character.glb'
IDENTITY = dict(id='robotic-preview', namespace='fixtures', library='test-library',
                slug='robotic-preview', name='Robotic preview fixture', kind='character',
                subtype='rig', created_at='2026-10-23T00:00:00Z',
                attribution='Creative Studio engineering fixture', owner='Test author')
METADATA = dict(description='Small skinned motion preview test asset', category='character',
                author='Test author', publisher='Test author', source_url='local:test-fixture',
                license='CC0-1.0', allowed_uses=['test'], keywords=[], style_refs=[],
                capabilities=[], review_status='unreviewed')


class AssetLibraryMotionPreviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.library.upgrade_storage()
        payload = self.root / 'character.glb'
        payload.write_bytes(SOURCE.read_bytes())
        license_file = self.root / 'license.txt'
        license_file.write_bytes(b'CC0-1.0 engineering fixture.\n')
        records = [file_record(payload, 'normalized.glb', 'payload'),
                   file_record(license_file, 'license.txt', 'license', False)]
        sources = {record['path']: path for record, path in zip(
            records, (payload, license_file), strict=True)}
        manifest = seal(dict(
            schema_version=1, kind='asset-library-version', identity=IDENTITY,
            version='1.0.0', files=records, dependencies=[], metadata=METADATA,
            compatibility=dict(coordinate_system='right-handed-y-up-z-forward', unit_scale=1,
                               rig_signature=[], skeleton_signature=[], material_capabilities=[],
                               texture_channels=[], animation_channels=['rotation', 'translation'],
                               renderers=[], formats=['glb'], extensions=[], consumer_capabilities=[]),
            previews=[],
            provenance=dict(method='fixture', origin='Stored robotic motion preview fixture',
                            fixture=True, sources=[records[0]], provider=[], tools=[], parents=[],
                            edits=[], license_evidence=[records[1]], permissions=[],
                            uncertainty=['Not visually reviewed']),
            publication=dict(visibility='private', distribution='not-evaluated',
                             license_evaluation='evidence-retained', inventory=list(sources),
                             verification='payload-verified', integration='not-exercised')))
        self.reference = self.library.register(manifest, sources)
        self.output = self.root / 'preview.png'

    def test_named_clip_renders_timed_cells_with_shared_view_and_hash_bound_provenance(self):
        report = create_motion_preview(
            self.library, self.reference, clip='gripper-slide', times=[0.0, 0.5, 1.0],
            destination=self.output, width=128, height=128, camera='front')

        self.assertEqual(report['clip'], 'gripper-slide')
        self.assertEqual(report['sample_times'], [0.0, 0.5, 1.0])
        self.assertEqual(report['source_reference'], self.reference)
        self.assertEqual(report['camera'], 'front')
        self.assertEqual(report['width'], 128)
        self.assertEqual(report['height'], 128)
        self.assertEqual(len(report['bounds']), 2)
        self.assertEqual(len(report['cells']), 3)
        self.assertEqual([cell['time'] for cell in report['cells']], [0.0, 0.5, 1.0])
        for cell in report['cells']:
            payload = (self.root / cell['path']).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), cell['sha256'])
        self.assertNotEqual(report['cells'][0]['sha256'], report['cells'][-1]['sha256'])
        self.assertEqual(hashlib.sha256(self.output.read_bytes()).hexdigest(), report['sheet_sha256'])
        self.assertTrue(report['fixture'])
        self.assertEqual(report['review_status'], 'unreviewed')

    def test_selected_clip_changes_the_rendered_cells(self):
        slide = create_motion_preview(
            self.library, self.reference, clip='gripper-slide', times=[0.5],
            destination=self.root / 'slide.png', width=128, height=128, camera='front')
        hinge = create_motion_preview(
            self.library, self.reference, clip='hinge-sweep', times=[0.5],
            destination=self.root / 'hinge.png', width=128, height=128, camera='front')
        self.assertNotEqual(slide['cells'][0]['sha256'], hinge['cells'][0]['sha256'])

    def test_missing_clip_is_rejected_without_creating_preview(self):
        with self.assertRaises(RigError):
            create_motion_preview(self.library, self.reference, clip='not-a-clip',
                                  times=[0.0], destination=self.output)
        self.assertFalse(self.output.exists())

    def test_corrupt_exact_library_payload_is_rejected(self):
        original_read = self.library.read_file

        def corrupt(reference, path):
            payload = original_read(reference, path)
            return payload[:-8] if path == 'normalized.glb' else payload

        self.library.read_file = corrupt
        with self.assertRaises(RigError):
            create_motion_preview(self.library, self.reference, clip='gripper-slide',
                                  times=[0.0], destination=self.output)
        self.assertFalse(self.output.exists())

    def test_excessive_request_is_rejected_before_deformation_or_sheet_allocation(self):
        from unittest.mock import patch

        with patch('asset_library_motion_preview.evaluate_deformation') as deform, \
             patch('asset_library_motion_preview.Image.new') as allocate:
            with self.assertRaises(RigError):
                create_motion_preview(
                    self.library, self.reference, clip='gripper-slide',
                    times=[0.0] * 1000, destination=self.output, width=2048, height=2048)
        deform.assert_not_called()
        allocate.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
