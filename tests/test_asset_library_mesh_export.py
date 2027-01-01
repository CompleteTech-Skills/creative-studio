"""Exact canonical library version exports through the public local API."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_versions import AssetVersions
from asset_library_mesh_export import export_library_mesh
from rig_errors import RigError


class LibraryMeshExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.versions = AssetVersions(self.library)
        self.mesh_bytes = (b'o triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        self.license_bytes = b'Engineering fixture authored for test; CC0-1.0.\n'
        self.mesh = self.root / 'triangle.obj'
        self.mesh.write_bytes(self.mesh_bytes)
        self.license = self.root / 'license.txt'
        self.license.write_bytes(self.license_bytes)
        self.sources = {'mesh/triangle.obj': self.mesh, 'source/license.txt': self.license}
        self.files = [file_record(self.mesh, 'mesh/triangle.obj', 'geometry'),
                      file_record(self.license, 'source/license.txt', 'license', False)]
        self.manifest = seal(dict(
            schema_version=1, kind='asset-library-version',
            identity=dict(id='triangle', namespace='fixtures', library='test-library',
                          slug='triangle', name='Triangle', kind='prop', subtype='mesh',
                          created_at='2026-10-23T00:00:00Z', attribution='Test author', owner='Test author'),
            version='1.0.0', files=self.files, dependencies=[],
            metadata=dict(description='Procedural engineering triangle', category='geometry',
                          author='Test author', publisher='Test author', source_url='local:test-fixture',
                          license='CC0-1.0', allowed_uses=['test'], keywords=['triangle'],
                          style_refs=[], capabilities=[], review_status='unreviewed'),
            compatibility=dict(coordinate_system='right-handed-y-up-z-forward', unit_scale=1,
                               rig_signature=[], skeleton_signature=[], material_capabilities=[],
                               texture_channels=[], animation_channels=[], renderers=[], formats=['obj'],
                               extensions=[], consumer_capabilities=[]), previews=[],
            provenance=dict(method='fixture', origin='Procedurally authored test geometry', fixture=True,
                            sources=[self.files[0]], provider=[], tools=[], parents=[], edits=[],
                            license_evidence=[self.files[1]], permissions=[], uncertainty=['Not geometry-validated']),
            publication=dict(visibility='private', distribution='not-evaluated',
                             license_evaluation='evidence-retained', inventory=list(self.sources),
                             verification='payload-verified', integration='not-exercised')))
        self.first = self.library.register(self.manifest, self.sources)

    def _next_version(self, data, version='1.0.1'):
        source = self.root / 'changed.obj'
        source.write_bytes(data)
        files = [file_record(source, 'mesh/triangle.obj', 'geometry'), self.files[1]]
        manifest = deepcopy(self.manifest)
        manifest['version'] = version
        manifest['files'] = files
        manifest['provenance']['parents'] = [self.first]
        manifest['provenance']['sources'] = [files[0]]
        manifest = seal(manifest)
        return self.library.register(manifest, {**self.sources, 'mesh/triangle.obj': source})

    def test_exports_one_exact_version_and_records_source_reference(self):
        destination = self.root / 'export'
        result = export_library_mesh(self.library, self.first, destination)
        self.assertTrue((destination / 'inventory.json').is_file())
        self.assertTrue((destination / 'receipt.json').is_file())
        self.assertTrue((destination / 'model.glb').is_file())
        inventory = json.loads((destination / 'inventory.json').read_text())
        receipt = json.loads((destination / 'receipt.json').read_text())
        self.assertEqual(inventory['files']['source/mesh/triangle.obj']['sha256'],
                         hashlib.sha256(self.mesh_bytes).hexdigest())
        self.assertEqual(receipt['source_ref'], self.first)
        self.assertEqual(receipt['source_entry'], 'mesh/triangle.obj')
        self.assertIn('flatten', receipt['geometry_scope'].lower())
        self.assertEqual(result['source_ref'], self.first)
        self.assertEqual(self.mesh.read_bytes(), self.mesh_bytes)

    def test_two_versions_of_one_identity_export_only_selected_version(self):
        newer_bytes = self.mesh_bytes.replace(b'v 1 0 0', b'v 2 0 0')
        second = self._next_version(newer_bytes)
        old_out, new_out = self.root / 'old', self.root / 'new'
        export_library_mesh(self.library, self.first, old_out)
        export_library_mesh(self.library, second, new_out)
        old_receipt = json.loads((old_out / 'receipt.json').read_text())
        new_receipt = json.loads((new_out / 'receipt.json').read_text())
        self.assertEqual(old_receipt['source_ref'], self.first)
        self.assertEqual(new_receipt['source_ref'], second)
        self.assertNotEqual(old_receipt['source_sha256'], new_receipt['source_sha256'])

    def test_changed_source_bytes_are_rejected_and_destination_is_not_published(self):
        destination = self.root / 'out'
        original_read = self.library.read_file
        def changed_read(reference, path):
            data = original_read(reference, path)
            return data + b'# changed after registration\n' if path == 'mesh/triangle.obj' else data
        with patch.object(self.library, 'read_file', side_effect=changed_read):
            with self.assertRaises(RigError):
                export_library_mesh(self.library, self.first, destination)
        self.assertFalse(destination.exists())

    def test_failed_staged_comparison_is_rejected_without_publication(self):
        destination = self.root / 'out'
        with patch('asset_library_mesh_export._compare_geometry', return_value=False):
            with self.assertRaises(RigError):
                export_library_mesh(self.library, self.first, destination)
        self.assertFalse(destination.exists())

    def test_occupied_destination_is_preserved(self):
        destination = self.root / 'out'
        destination.mkdir()
        sentinel = destination / 'keep.txt'
        sentinel.write_text('preserve')
        with self.assertRaises(RigError):
            export_library_mesh(self.library, self.first, destination)
        self.assertEqual(sentinel.read_text(), 'preserve')

    def test_ambiguous_entry_requires_explicit_selection(self):
        second_mesh = self.root / 'second.obj'
        second_mesh.write_bytes(self.mesh_bytes.replace(b'triangle', b'other'))
        second_file = file_record(second_mesh, 'mesh/other.obj', 'geometry')
        manifest = deepcopy(self.manifest)
        manifest['version'] = '1.0.1'
        manifest['files'].insert(1, second_file)
        manifest['provenance']['parents'] = [self.first]
        manifest['provenance']['sources'] = [self.files[0], second_file]
        manifest['publication']['inventory'].append(second_file['path'])
        ref = self.library.register(seal(manifest), {**self.sources, second_file['path']: second_mesh})
        with self.assertRaises(RigError):
            export_library_mesh(self.library, ref, self.root / 'out')

    def test_animation_skin_and_unsupported_capabilities_are_refused(self):
        previous = self.first
        for index, (key, value) in enumerate((('animation_channels', ['translation']),
                                              ('rig_signature', ['b' * 64]),
                                              ('skeleton_signature', ['a' * 64]),
                                              ('extensions', ['VENDOR_required_extension'])), start=1):
            with self.subTest(key=key):
                manifest = deepcopy(self.manifest)
                manifest['version'] = f'1.0.{index}'
                manifest['provenance']['parents'] = [previous]
                manifest['compatibility'][key] = value
                reference = self.library.register(seal(manifest), self.sources)
                previous = reference
                with self.assertRaises(RigError):
                    export_library_mesh(self.library, reference, self.root / ('out-' + key))


if __name__ == '__main__':
    unittest.main()
