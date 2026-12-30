"""Exact, explicit bindings from verified decomposition components to Model3D parts."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from character_decomposition import create_decomposition
from decomposition_fixtures import make_fixture, FIXTURE_ORIGIN
from model3d_component_binding import apply_binding
from model3d_mesh_asset import build_asset
from model3d_primitives import primitive
from rig_errors import RigError
from rig_gltf import export_geometry


def _record(root, name, media_type):
    data = (root / name).read_bytes()
    return {'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'media_type': media_type}


def _provenance():
    return {'origin': 'procedural-fixture', 'fixture': True,
            'description': 'Authored engineering fixture; not production approval.', 'tools': [], 'evidence': [],
            'license': {'identifier': None, 'attribution': None, 'redistribution': 'unknown', 'evidence': None}}


class Model3DComponentBindingTests(unittest.TestCase):
    def setUp(self):
        cache = Path.home() / '.cache' / 'creative-studio' / 'tmp'
        cache.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        fixture = make_fixture(self.root / 'art', 'pixel')
        self.decomposition_root = self.root / 'decomposition'
        self.manifest = create_decomposition(fixture.source, self.decomposition_root,
                                             annotations=fixture.annotation, origin=FIXTURE_ORIGIN,
                                             fixture=True, pixel_art=True)
        geometry = primitive('box').geometry()
        second = primitive('sphere').geometry().meshes[0]
        second.id = 'sphere-mesh'
        second.name = 'sphere-mesh'
        geometry.meshes.append(second)
        export_geometry(geometry, self.root / 'multipart.glb', provenance={'fixture': True})
        encoded = _record(self.root, 'multipart.glb', 'model/gltf-binary')
        source = {'schema_version': 1, 'kind': 'model3d-source', 'id': 'original', 'version': '1.0.0',
                  'file': encoded, 'role': 'geometry', 'provenance': _provenance(),
                  'original_filename': 'multipart.glb', 'dimensions_px': None,
                  'acquisition': {'method': 'unknown', 'timestamp': None}, 'evidence_class': 'synthetic',
                  'mask': None, 'annotations': [], 'camera': {'status': 'unknown'}}
        self.asset = build_asset(self.root, encoded, asset_id='fixture-asset', version='1.0.0', category='prop',
                                 sources=[source], provenance=_provenance())
        self.bindings = [{'component_id': 'torso', 'part_id': 'part-0', 'mesh_id': 'box', 'face_indices': [0]},
                         {'component_id': 'head', 'part_id': 'part-1', 'mesh_id': 'sphere-mesh', 'face_indices': [0]}]

    def test_binds_real_decomposition_to_multipart_asset_without_mutating_inputs(self):
        before_asset = deepcopy(self.asset)
        result = apply_binding(self.asset, self.decomposition_root, self.bindings, asset_root=self.root)
        self.assertEqual(self.asset, before_asset)
        self.assertIsNot(result['asset'], self.asset)
        self.assertEqual(result['affected_ids']['parts'], ['part-0', 'part-1'])
        self.assertEqual(result['affected_ids']['components'], ['head', 'torso'])
        self.assertEqual(result['review_status'], 'pending')
        self.assertEqual(result['asset']['parts'][0]['decomposition_components'][0]['component_id'], 'torso')
        self.assertEqual(result['asset']['parts'][1]['decomposition_components'][0]['component_id'], 'head')
        refs = result['asset']['parts'][0]['decomposition_components'][0]
        manifest_path = self.decomposition_root / 'decomposition.json'
        manifest_bytes = manifest_path.read_bytes()
        self.assertEqual(refs['manifest'], {'path': 'decomposition/decomposition.json',
                                            'bytes': len(manifest_bytes),
                                            'sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                                            'media_type': 'application/json'})
        self.assertEqual(result['asset']['geometry'], self.asset['geometry'])
        self.assertEqual(result['asset']['provenance'], self.asset['provenance'])

    def test_correction_requires_expected_digest_and_preserves_other_parts(self):
        initial = apply_binding(self.asset, self.decomposition_root, self.bindings[:1], asset_root=self.root)
        before = initial['asset']
        corrected = apply_binding(before, self.decomposition_root,
                                  [{'component_id': 'torso', 'part_id': 'part-0', 'mesh_id': 'box'}],
                                  expected_prior_digest=initial['revision_digest'], asset_root=self.root)
        self.assertEqual(corrected['asset']['parts'][0]['decomposition_components'][0]['component_id'], 'torso')
        self.assertEqual(corrected['affected_ids']['parts'], ['part-0'])
        self.assertEqual(corrected['asset']['geometry'], before['geometry'])
        self.assertEqual(corrected['asset']['parts'][1], before['parts'][1])
        with self.assertRaises(RigError):
            apply_binding(before, self.decomposition_root, self.bindings[:1], expected_prior_digest='0' * 64, asset_root=self.root)

    def test_requires_explicit_existing_component_part_and_mesh_ids(self):
        for binding in ({'part_id': 'part-0', 'mesh_id': 'box'},
                        {'component_id': 'torso', 'mesh_id': 'box'},
                        {'component_id': 'torso', 'part_id': 'part-0'},
                        {'component_id': 'absent', 'part_id': 'part-0', 'mesh_id': 'box'},
                        {'component_id': 'torso', 'part_id': 'absent', 'mesh_id': 'box'},
                        {'component_id': 'torso', 'part_id': 'part-0', 'mesh_id': 'absent'}):
            with self.subTest(binding=binding), self.assertRaises((ValueError, RigError)):
                apply_binding(self.asset, self.decomposition_root, [binding], asset_root=self.root)

    def test_stale_decomposition_evidence_and_out_of_range_faces_are_rejected(self):
        import shutil
        stale = self.root / 'stale-decomposition'
        shutil.copytree(self.decomposition_root, stale)
        source_path = stale / self.manifest['source']['path']
        source_path.write_bytes(source_path.read_bytes() + b'changed')
        with self.assertRaises((ValueError, RigError)):
            apply_binding(self.asset, stale, self.bindings[:1], asset_root=self.root)
        invalid = [{'component_id': 'torso', 'part_id': 'part-0', 'mesh_id': 'box', 'face_indices': [999999]}]
        with self.assertRaises(RigError):
            apply_binding(self.asset, self.decomposition_root, invalid, asset_root=self.root)


if __name__ == '__main__':
    unittest.main()
