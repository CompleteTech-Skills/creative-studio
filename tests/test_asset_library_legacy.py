"""Pinned access to native 2D documents through AssetLibrary."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_legacy import inspect_legacy_asset
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]


class LegacyLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.cast = (ROOT / 'examples/production-pilot/cast.json').read_bytes()
        self.clip = (ROOT / 'examples/production-pilot/clips/milo-idle.json').read_bytes()
        self.profile = (ROOT / 'examples/production-pilot/acquisition/milo-profile.json').read_bytes()
        self.registration_count = 0

    def register(self, kind='legacy-cast', payload=None, files=None, review='unreviewed'):
        self.registration_count += 1
        payload = self.cast if payload is None else payload
        path = {'legacy-cast': 'native/cast.json', 'legacy-clip': 'native/clip.json',
                'legacy-pet': 'native/profile.json'}.get(kind, 'native/document.json')
        if files is None:
            source = self.root / Path(path).name
            source.write_bytes(payload)
            files = {path: source}
            if kind == 'legacy-cast':
                native = json.loads(payload)
                for character in native.get('characters', []):
                    for component in character.get('components', []):
                        for drawing in component.get('drawings', {}).values():
                            image_path = drawing.get('image', {}).get('path')
                            image_source = ROOT / 'examples/production-pilot' / image_path if image_path else None
                            if image_source and image_source.is_file():
                                files[image_path] = image_source
        records = [file_record(source, inventory_path,
                               'native-document' if inventory_path == path else 'drawing')
                   for inventory_path, source in files.items()]
        record = next(item for item in records if item['path'] == path)
        manifest = seal(dict(schema_version=1, kind='asset-library-version',
            identity=dict(id=f'milo-native-{self.registration_count}', namespace='fixtures', library='legacy-test',
                slug=f'milo-native-{self.registration_count}', name='Milo native fixture', kind=kind, subtype='2d-document',
                created_at='2026-10-23T00:00:00Z', attribution='Fixture authors', owner='Fixture authors'),
            version='3.0.0', files=records, dependencies=[],
            metadata=dict(description='Registered native fixture', category='legacy', author='Fixture authors',
                publisher='Fixture authors', source_url='local:test-fixture', license='CC0-1.0',
                allowed_uses=['test'], keywords=['legacy'], style_refs=[], capabilities=[], review_status=review),
            compatibility=dict(coordinate_system='legacy-2d', unit_scale=1, rig_signature=[],
                skeleton_signature=[], material_capabilities=[], texture_channels=[], animation_channels=[],
                renderers=[], formats=['json'], extensions=[], consumer_capabilities=[]), previews=[],
            provenance=dict(method='fixture', origin='Registered native test document', fixture=True,
                sources=[record], provider=[], tools=[], parents=[], edits=[], license_evidence=[record],
                permissions=[], uncertainty=[]),
            publication=dict(visibility='private', distribution='not-evaluated',
                license_evaluation='evidence-retained', inventory=[item['path'] for item in records], verification='payload-verified',
                integration='not-exercised')))
        reference = self.library.register(manifest, files)
        return reference, path, payload

    def test_cast_inspection_preserves_original_bytes_ids_and_review_status(self):
        reference, path, original = self.register()
        result = inspect_legacy_asset(self.library, reference, path)
        self.assertEqual(result['selection_bytes'], original)
        self.assertEqual(result['sha256'], hashlib.sha256(original).hexdigest())
        self.assertEqual(result['reference'], reference)
        self.assertEqual(result['kind'], 'legacy-cast')
        self.assertEqual(result['document']['characters'][0]['id'], 'milo')
        self.assertTrue(result['source_receipts'])
        self.assertTrue(any(item['path'].endswith('milo-parts.json') for item in result['source_receipts']))
        self.assertEqual(self.library.resolve(reference)['metadata']['review_status'], 'unreviewed')

    def test_profile_lists_original_states_drawing_refs_timing_style_and_receipts(self):
        ref, path, original = self.register('legacy-pet', self.profile, review='unreviewed')
        result = inspect_legacy_asset(self.library, ref, path)
        self.assertEqual(result['selection_bytes'], original)
        self.assertTrue(result['available_states'])
        self.assertIn('parts', result['available_states'])
        self.assertIn('timing', result)
        self.assertIn('style', result)
        self.assertIn('source_receipts', result)

    def test_cast_exposes_native_drawing_references(self):
        ref, path, _ = self.register()
        result = inspect_legacy_asset(self.library, ref, path)
        self.assertTrue(result['drawings'])
        self.assertTrue(any(item.get('reference') for item in result['drawings']))
        selected = inspect_legacy_asset(self.library, ref, path, drawing='default')
        self.assertEqual(selected['selection_path'], result['drawings'][0]['reference']['path'])
        # The production cast retains drawing references, but its original
        # component payload is absent from this checkout's inventory.
        self.assertIsNone(selected['selection_bytes'])
        self.assertTrue(selected['missing_dependencies'])

    def test_clip_structural_validation_does_not_claim_cast_semantics(self):
        ref, path, original = self.register('legacy-clip', self.clip)
        result = inspect_legacy_asset(self.library, ref, path)
        self.assertEqual(result['selection_bytes'], original)
        self.assertEqual(result['document']['kind'], 'clip')
        # The clip's cast binding is exposed as a missing dependency until a
        # pinned cast is explicitly supplied; structural validation still works.
        self.assertTrue(result.get('missing_dependencies'))
        cast_ref, cast_path, _ = self.register('legacy-cast', self.cast)
        fully_validated = inspect_legacy_asset(self.library, ref, path,
            cast_reference=cast_ref, cast_path=cast_path)
        self.assertEqual(fully_validated['selection_bytes'], original)
        self.assertFalse(any(item.get('kind') == 'legacy-cast'
                             for item in fully_validated['missing_dependencies']))

    def test_stale_hash_and_mismatched_kind_are_rejected(self):
        ref, path, _ = self.register()
        with self.assertRaises(RigError):
            inspect_legacy_asset(self.library, {**ref, 'sha256': '0' * 64}, path)
        clip_ref, clip_path, _ = self.register('legacy-cast', self.clip)
        with self.assertRaises(RigError):
            inspect_legacy_asset(self.library, clip_ref, clip_path)

    def test_missing_drawing_and_unsupported_native_records_are_rejected(self):
        ref, path, _ = self.register('legacy-pet', self.profile)
        with self.assertRaises(RigError):
            inspect_legacy_asset(self.library, ref, path, drawing='not-in-profile')
        bad, bad_path, _ = self.register('prop', b'{"kind":"other"}')
        with self.assertRaises(RigError):
            inspect_legacy_asset(self.library, bad, bad_path)


if __name__ == '__main__':
    unittest.main()
