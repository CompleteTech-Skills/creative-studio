"""Detached static Model3D part transform and evaluated-view contracts."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from model3d_part_transforms import edit_part, reparent_part, evaluated_geometry
from rig_errors import RigError
from rig_models import Geometry, Mesh


def part(identifier, parent, meshes=()):
    return {'id': identifier, 'parent': parent, 'mesh_ids': list(meshes), 'mesh_regions': [],
            'local_transform': {'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]},
            'pivot_m': [0, 0, 0]}


def asset_fixture():
    return {'id': 'hinged-prop', 'generation_revision': '1.0.0',
            'geometry': {'path': 'mesh.glb', 'sha256': 'a' * 64},
            'files': [{'path': 'mesh.glb', 'sha256': 'a' * 64}],
            'parts': [part('root', None), part('arm', 'root', ['arm-mesh']),
                      part('tip', 'arm', ['tip-mesh']), part('other', 'root', ['other-mesh'])],
            'repair_history': [], 'provenance': {'source_record': 'retained'}}


def geometry_fixture():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    return Geometry([Mesh('arm-mesh', points.copy(), np.array([[0, 1, 2]]),
                          attributes={'NORMAL': np.tile([1., 0., 0.], (3, 1))}),
                     Mesh('tip-mesh', points.copy() + [0, 0, 1], np.array([[0, 1, 2]])),
                     Mesh('other-mesh', points.copy() + [2, 0, 0], np.array([[0, 1, 2]]))], [{}])


class Model3DPartTransformsTests(unittest.TestCase):
    def test_edit_is_detached_digest_bound_and_records_descendants(self):
        source = asset_fixture()
        before = deepcopy(source)
        revised = edit_part(source, 'arm', 'a' * 64,
                            rotation_delta=[0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)], pivot_m=[1, 0, 0])
        self.assertEqual(source, before)
        self.assertIsNot(revised, source)
        self.assertEqual(revised['repair_history'][-1]['changed_parts'], ['arm', 'tip'])
        self.assertEqual(revised['provenance'], source['provenance'])

    def test_invalid_id_singular_transform_and_stale_digest_are_rejected(self):
        asset = asset_fixture()
        with self.assertRaises(RigError):
            edit_part(asset, 'missing', 'a' * 64)
        with self.assertRaises(RigError):
            edit_part(asset, 'arm', '0' * 64)
        singular = {'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [0, 1, 1]}
        with self.assertRaises(RigError):
            edit_part(asset, 'arm', 'a' * 64, local_transform=singular)

    def test_pivot_rotation_keeps_hinge_point_fixed(self):
        asset = asset_fixture()
        arm = next(p for p in asset['parts'] if p['id'] == 'arm')
        arm['local_transform']['scale'] = [2, 1, 1]
        revised = edit_part(asset, 'arm', 'a' * 64,
                            rotation_delta=[0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)], pivot_m=[1, 0, 0])
        changed = next(p for p in revised['parts'] if p['id'] == 'arm')
        transform = changed['local_transform']
        qz = 2 * np.arctan2(transform['rotation'][2], transform['rotation'][3])
        point = np.asarray(transform['translation']) + np.array([2 * np.cos(qz), 2 * np.sin(qz), 0])
        np.testing.assert_allclose(point, [2, 0, 0], atol=1e-10)

    def test_reparent_keeps_world_placement_and_rejects_cycles(self):
        asset = asset_fixture()
        next(p for p in asset['parts'] if p['id'] == 'arm')['local_transform']['translation'] = [1, 2, 0]
        next(p for p in asset['parts'] if p['id'] == 'tip')['local_transform']['translation'] = [0, 0, 1]
        next(p for p in asset['parts'] if p['id'] == 'other')['local_transform']['translation'] = [-3, 0, 0]
        before = evaluated_geometry(asset, geometry_fixture())
        revised = reparent_part(asset, 'tip', 'other', 'a' * 64)
        self.assertEqual(next(p for p in revised['parts'] if p['id'] == 'tip')['parent'], 'other')
        self.assertEqual(revised['repair_history'][-1]['changed_parts'], ['tip'])
        after = evaluated_geometry(revised, geometry_fixture())
        for mesh_id in before.by_id():
            np.testing.assert_allclose(after.by_id()[mesh_id].positions,
                                       before.by_id()[mesh_id].positions, atol=1e-10)
        self.assertEqual(revised['geometry'], asset['geometry'])
        moved_root = reparent_part(asset, 'arm', 'other', 'a' * 64)
        self.assertEqual(moved_root['repair_history'][-1]['changed_parts'], ['arm', 'tip'])
        with self.assertRaises(RigError):
            reparent_part(asset, 'root', 'tip', 'a' * 64)

    def test_evaluated_view_transforms_positions_and_normals_without_mutating_input(self):
        asset = edit_part(asset_fixture(), 'arm', 'a' * 64,
                          rotation_delta=[0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        geometry = geometry_fixture()
        original = [m.positions.copy() for m in geometry.meshes]
        view = evaluated_geometry(asset, geometry)
        np.testing.assert_allclose(view.by_id()['arm-mesh'].positions[1], [0, 1, 0], atol=1e-10)
        np.testing.assert_allclose(view.by_id()['arm-mesh'].attributes['NORMAL'],
                                   np.tile([0, 1, 0], (3, 1)), atol=1e-10)
        self.assertEqual(asset['geometry']['sha256'], 'a' * 64)
        for mesh, positions in zip(geometry.meshes, original):
            np.testing.assert_array_equal(mesh.positions, positions)

    def test_rejects_rigged_and_ambiguous_regional_bindings(self):
        asset = asset_fixture()
        asset['parts'][1]['mesh_regions'] = [{'mesh_id': 'arm-mesh', 'face_indices': [0]}]
        with self.assertRaises(RigError):
            edit_part(asset, 'arm', 'a' * 64, rotation_delta=[0, 0, 0, 1])
        asset = asset_fixture()
        asset['rig'] = {'skeleton': 'present'}
        with self.assertRaises(RigError):
            edit_part(asset, 'arm', 'a' * 64, rotation_delta=[0, 0, 0, 1])

    def test_rejects_transform_that_requires_unrepresentable_shear(self):
        asset = asset_fixture()
        shear = {'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1],
                 'matrix': [[1, .25, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
        with self.assertRaises(RigError):
            edit_part(asset, 'arm', 'a' * 64, local_transform=shear)


if __name__ == '__main__':
    unittest.main()
