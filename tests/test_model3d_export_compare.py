"""Real local export comparisons through the native Model3D import authority."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_export_compare import compare_exports, main
from model3d_interchange import export_mesh
from rig_errors import RigError
from rig_models import Geometry, Mesh


def asymmetric_geometry():
    """Two named, differently bound UV meshes with deliberately uneven bounds."""
    left = Mesh('left', np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 1.]]),
                np.array([[0, 1, 2]]), name='Left panel', material=0)
    left.attributes = {'TEXCOORD_0': np.array([[.13, .21], [.87, .18], [.24, .91]])}
    right = Mesh('right', np.array([[2.5, .2, .4], [3.1, .2, .4], [2.7, 1.4, .9]]),
                 np.array([[0, 1, 2]]), name='Right tab', material=1)
    right.attributes = {'TEXCOORD_0': np.array([[.07, .32], [.71, .26], [.19, .83]])}
    materials = [
        dict(name='Warm', pbrMetallicRoughness=dict(baseColorFactor=[.8, .25, .1, 1.],
              metallicFactor=0., roughnessFactor=.65)),
        dict(name='Cool', pbrMetallicRoughness=dict(baseColorFactor=[.1, .3, .9, 1.],
              metallicFactor=0., roughnessFactor=.65)),
    ]
    return Geometry([left, right], materials)


class Model3DExportCompareTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write_pair(self, geometry=None):
        geometry = geometry or asymmetric_geometry()
        reference_dir = self.root / 'reference'
        export_mesh(geometry, reference_dir, format='glb')
        reference = reference_dir / 'model.glb'
        export_dir = self.root / 'export'
        export_mesh(geometry, export_dir, format='obj')
        return reference, export_dir / 'model.obj'

    def test_actual_glb_to_obj_comparison_records_hashes_tolerances_and_losses(self):
        reference, exported = self.write_pair()
        report = compare_exports(reference, exported)
        self.assertEqual(report['status'], 'match')
        self.assertEqual(report['triangle_coverage'], 1.0)
        self.assertEqual(report['files']['reference']['sha256'],
                         hashlib.sha256(reference.read_bytes()).hexdigest())
        self.assertEqual(report['files']['export']['sha256'],
                         hashlib.sha256(exported.read_bytes()).hexdigest())
        self.assertTrue(report['tolerances'])
        self.assertTrue(report['format_losses'])
        self.assertTrue(report['unverified_attributes'])
        self.assertEqual(report['mesh_identity']['matched'], ['Left panel', 'Right tab'])

    def test_reordered_vertices_and_triangle_list_still_match(self):
        reference_geometry = asymmetric_geometry()
        reordered = copy.deepcopy(reference_geometry)
        for mesh in reordered.meshes:
            order = np.array([2, 0, 1])
            inverse = np.empty(3, dtype=int)
            inverse[order] = np.arange(3)
            mesh.positions = mesh.positions[order]
            mesh.triangles = inverse[mesh.triangles]
            mesh.attributes = {key: value[order] for key, value in mesh.attributes.items()}
        ref_dir = self.root / 'reference'
        out_dir = self.root / 'reordered'
        export_mesh(reference_geometry, ref_dir, format='glb')
        export_mesh(reordered, out_dir, format='glb')
        report = compare_exports(ref_dir / 'model.glb', out_dir / 'model.glb')
        self.assertEqual(report['status'], 'match')
        self.assertEqual(report['triangle_coverage'], 1.0)

    def test_missing_surface_is_reported_as_mismatch(self):
        geometry = asymmetric_geometry()
        reference_dir = self.root / 'reference'
        truncated_dir = self.root / 'truncated'
        export_mesh(geometry, reference_dir, format='glb')
        export_mesh(Geometry([geometry.meshes[0]], geometry.materials), truncated_dir, format='glb')
        report = compare_exports(reference_dir / 'model.glb', truncated_dir / 'model.glb')
        self.assertEqual(report['status'], 'mismatch')
        self.assertEqual(report['triangle_coverage'], 0.5)
        self.assertTrue(report['missing_triangles'])

    def test_reversed_winding_is_reported_and_cli_fails(self):
        geometry = asymmetric_geometry()
        reversed_geometry = copy.deepcopy(geometry)
        for mesh in reversed_geometry.meshes:
            mesh.triangles = mesh.triangles[:, ::-1]
        reference_dir, export_dir = self.root / 'reference', self.root / 'reversed'
        export_mesh(geometry, reference_dir, format='glb')
        export_mesh(reversed_geometry, export_dir, format='glb')
        reference, exported = reference_dir / 'model.glb', export_dir / 'model.glb'
        report = compare_exports(reference, exported)
        self.assertEqual(report['status'], 'mismatch')
        self.assertEqual(report['winding_mismatches'], 2)
        self.assertEqual(report['triangle_coverage'], 0.0)
        self.assertEqual(main([str(reference), str(exported)]), 1)

    def test_cyclic_corner_rotation_preserves_winding(self):
        geometry = asymmetric_geometry()
        rotated = copy.deepcopy(geometry)
        for mesh in rotated.meshes:
            mesh.triangles = mesh.triangles[:, [1, 2, 0]]
        reference_dir, export_dir = self.root / 'reference', self.root / 'rotated'
        export_mesh(geometry, reference_dir, format='glb')
        export_mesh(rotated, export_dir, format='glb')
        report = compare_exports(reference_dir / 'model.glb', export_dir / 'model.glb')
        self.assertEqual(report['status'], 'match')
        self.assertEqual(report['winding_mismatches'], 0)

    def test_winding_counts_only_unmatched_duplicate_faces(self):
        geometry = asymmetric_geometry()
        geometry.meshes[0].triangles = np.array([[0, 1, 2], [0, 1, 2], [0, 2, 1]])
        changed = copy.deepcopy(geometry)
        changed.meshes[0].triangles = np.array([[0, 1, 2], [0, 2, 1], [0, 2, 1]])
        reference_dir, export_dir = self.root / 'reference', self.root / 'partial-reversal'
        export_mesh(geometry, reference_dir, format='glb')
        export_mesh(changed, export_dir, format='glb')
        report = compare_exports(reference_dir / 'model.glb', export_dir / 'model.glb')
        self.assertEqual(report['status'], 'mismatch')
        self.assertEqual(report['winding_mismatches'], 1)
        self.assertEqual(report['triangle_coverage'], .75)

    def test_swapped_material_binding_is_detected(self):
        geometry = asymmetric_geometry()
        reference_dir = self.root / 'reference'
        swapped_dir = self.root / 'swapped'
        export_mesh(geometry, reference_dir, format='glb')
        swapped = copy.deepcopy(geometry)
        swapped.meshes[0].material, swapped.meshes[1].material = 1, 0
        export_mesh(swapped, swapped_dir, format='glb')
        report = compare_exports(reference_dir / 'model.glb', swapped_dir / 'model.glb')
        self.assertEqual(report['status'], 'mismatch')
        self.assertTrue(report['material_mismatches'])

    def test_uv_change_is_distinguished_from_missing_surface(self):
        geometry = asymmetric_geometry()
        reference_dir = self.root / 'reference'
        changed_dir = self.root / 'uv-changed'
        export_mesh(geometry, reference_dir, format='glb')
        changed = copy.deepcopy(geometry)
        changed.meshes[0].attributes['TEXCOORD_0'][0, 0] += .2
        export_mesh(changed, changed_dir, format='glb')
        report = compare_exports(reference_dir / 'model.glb', changed_dir / 'model.glb')
        self.assertEqual(report['status'], 'mismatch')
        self.assertEqual(report['missing_triangles'], 0)
        self.assertTrue(report['uv_mismatches'])

    def test_explicit_coordinate_scale_is_applied_to_exported_file(self):
        geometry = asymmetric_geometry()
        reference_dir = self.root / 'reference'
        scaled_dir = self.root / 'scaled'
        export_mesh(geometry, reference_dir, format='glb')
        scaled = copy.deepcopy(geometry)
        for mesh in scaled.meshes:
            mesh.positions *= 100.
        export_mesh(scaled, scaled_dir, format='obj')
        report = compare_exports(reference_dir / 'model.glb', scaled_dir / 'model.obj', scale=.01)
        self.assertEqual(report['status'], 'match')

    def test_unsupported_format_is_rejected_explicitly(self):
        reference, _ = self.write_pair()
        unsupported = self.root / 'model.ply'
        unsupported.write_text('ply\nformat ascii 1.0\nend_header\n', encoding='ascii')
        with self.assertRaises(RigError):
            compare_exports(reference, unsupported)


if __name__ == '__main__':
    unittest.main()
