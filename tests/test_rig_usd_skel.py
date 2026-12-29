"""Numerical tests for the stage-independent UsdSkel data conversion."""
from copy import deepcopy
import unittest
import numpy as np

from rig_errors import RigError
from rig_models import Geometry, Mesh, RigAsset, SkinWeights
from rig_skeleton import evaluate_fk, skeleton_from_heads
from usd_skel import convert_rig


def fixture():
    skeleton = skeleton_from_heads([
        dict(id='parent', role='root', parent=None, head=[2, 3, 0], tail=[1, 3, 0]),
        dict(id='child', role='child', parent='parent', head=[1, 4, 0], tail=[1, 5, 0]),
    ])
    # Exercise hierarchy sorting even when the input lists a child first.
    skeleton['bones'].reverse()
    world = evaluate_fk(skeleton)
    meshes = [Mesh(name, np.array([[2., 3., 0.], [1., 4., 0.], [1.5, 3.5, 1.]]),
                   np.array([[0, 1, 2]])) for name in ('a', 'b')]
    weights = {}
    for mesh, palette in zip(meshes, (['child', 'parent'], ['parent', 'child'])):
        indices = np.array([[0, 1], [1, 0], [0, 1]], dtype=np.uint16)
        values = np.array([[.25, .75], [.6, .4], [.5, .5]])
        weights[mesh.id] = SkinWeights(mesh.id, palette, indices, values,
                                       np.array([np.linalg.inv(world[j]) for j in palette]))
    return RigAsset({'skeleton': skeleton}, Geometry(meshes), weights)


class UsdSkelTests(unittest.TestCase):
    def test_reconstruct_centers_and_vertices_with_reordered_palettes(self):
        rig = fixture()
        result = convert_rig(rig)
        self.assertEqual(result['joints'], ['parent', 'parent/child'])
        rest, bind = result['rest_transforms'], result['bind_transforms']
        world = [rest[0], rest[1] @ rest[0]]
        np.testing.assert_allclose([np.array([0, 0, 0, 1]) @ m for m in world],
                                   [[2, 3, 0, 1], [1, 4, 0, 1]], atol=.005)
        np.testing.assert_allclose(bind, world, atol=1e-10)
        for mesh in rig.geometry.meshes:
            skin = rig.weights[mesh.id]
            converted = result['skins'][mesh.id]
            self.assertEqual(converted['joint_indices'].shape, (3, 4))
            self.assertEqual(converted['joint_weights'].shape, (3, 4))
            np.testing.assert_allclose(converted['joint_weights'].sum(axis=1), 1, atol=1e-12)
            for vertex, indices, weights, original_indices, original_weights in zip(
                    mesh.positions, converted['joint_indices'], converted['joint_weights'], skin.indices, skin.weights):
                self.assertEqual([result['joints'][i].split('/')[-1] for i in indices[:2]],
                                 [skin.joints[i] for i in original_indices])
                # Independent row-vector skinning at an arbitrary translated pose.
                posed = [m.copy() for m in world]
                posed[1] = posed[1] @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [.3, -.2, .1, 1]])
                actual = sum(w * (np.r_[vertex, 1] @ np.linalg.inv(bind[i]) @ posed[i])
                             for i, w in zip(indices, weights))
                expected = np.r_[vertex + original_weights[list(skin.joints[i] for i in original_indices).index('child')]
                                 * np.array([.3, -.2, .1]), 1]
                np.testing.assert_allclose(actual, expected, atol=.005)

    def test_reject_ambiguous_paths_binds_and_excess_influences(self):
        rig = fixture()
        rig.skeleton['bones'][0]['id'] = 'bad/name'
        with self.assertRaises((RigError, ValueError)):
            convert_rig(rig)
        rig = fixture()
        rig.weights['a'].inverse_bind[0, 0, 3] += .1
        with self.assertRaises((RigError, ValueError)):
            convert_rig(rig)
        rig = fixture()
        rig.weights['a'].indices = np.zeros((3, 5), dtype=np.uint16)
        rig.weights['a'].weights = np.full((3, 5), .2)
        with self.assertRaises((RigError, ValueError)):
            convert_rig(rig)

    def test_eight_wide_zero_padding_is_supported(self):
        rig = fixture()
        skin = rig.weights['a']
        skin.indices = np.pad(skin.indices, ((0, 0), (0, 6)))
        skin.weights = np.pad(skin.weights, ((0, 0), (0, 6)))
        self.assertEqual(convert_rig(rig)['skins']['a']['joint_indices'].shape, (3, 4))
