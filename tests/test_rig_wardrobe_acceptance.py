"""The fitted garment and body must meet in the same coordinate frame."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_attachments import socket_world
from rig_models import Geometry, Mesh, SkinWeights
from wardrobe_fit import fit_wearable
from wardrobe_weights import transfer_weights
from test_rig_wardrobe_fit import fixture


class WardrobeAcceptanceTests(unittest.TestCase):
    def test_fitted_positions_drive_weight_projection_across_scales(self):
        _, reference_span = fixture()
        garment = Geometry([Mesh('garment', np.array([
            [0., 0., .02], [.1, 0., .02], [0., .1, .02]]),
            np.array([[0, 1, 2]]))])
        original_garment = deepcopy(garment)
        # The three target vertices have one distinct joint each. The remote
        # triangle has a fourth joint and catches projection in garment space.
        expected = np.array([[1/3, 1/3, 1/3, 0],
                             [1/6, 1/2, 1/3, 0],
                             [1/6, 1/3, 1/2, 0]])
        normalized_positions = []
        for scale in (.75, 1.35):
            with self.subTest(scale=scale):
                rig, _ = fixture(scale)
                rig.manifest['attachments'][0]['transform']['translation'] = (
                    np.array([.15, .1, .05]) * scale).tolist()
                socket = socket_world(rig, None, 'shoulder')
                local_triangle = np.array([[-.2, -.2, 0], [.4, -.2, 0], [-.2, .4, 0]])
                target = (local_triangle * scale) @ socket[:3, :3].T + socket[:3, 3]
                decoy = np.array([[-1., -1., 0], [1., -1., 0], [-1., 1., 0]])
                body = Mesh('arm', np.vstack((target, decoy)), np.array([[0, 1, 2], [3, 4, 5]]))
                rig.geometry = Geometry([body])
                joints = [bone['id'] for bone in rig.skeleton['bones'][:4]]
                rig.weights['arm'] = SkinWeights('arm', joints, np.array([[0], [1], [2], [3], [3], [3]]),
                                                  np.ones((6, 1)), np.repeat(np.eye(4)[None], 4, axis=0))
                before = deepcopy(rig)
                skin = rig.weights['arm']
                wrong_indices, wrong_weights = transfer_weights(
                    garment.meshes[0].positions, body.positions, body.triangles, skin.indices, skin.weights)
                np.testing.assert_array_equal(wrong_indices[:, 0], [3, 3, 3])
                np.testing.assert_allclose(wrong_weights[:, 0], 1, atol=1e-12)
                results = []
                for _ in range(2):
                    fitted, attachment = fit_wearable(rig, garment, 'shoulder', reference_span, .08,
                                                       body_meshes=['arm'])
                    points = fitted.meshes[0].positions
                    indices, weights = transfer_weights(points, body.positions, body.triangles,
                                                        skin.indices, skin.weights)
                    dense = np.zeros((len(points), 4))
                    for row in range(len(points)):
                        np.add.at(dense[row], indices[row], weights[row])
                    self.assertTrue(np.isfinite(weights).all())
                    self.assertTrue((weights >= 0).all())
                    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12)
                    np.testing.assert_allclose(dense, expected, atol=1e-12)
                    np.testing.assert_allclose(attachment, socket, atol=1e-12)
                    results.append((points.copy(), indices.copy(), weights.copy()))
                for first, second in zip(*results):
                    np.testing.assert_array_equal(first, second)
                normalized_positions.append(points / scale)
                np.testing.assert_array_equal(body.positions, before.geometry.meshes[0].positions)
                np.testing.assert_array_equal(body.triangles, before.geometry.meshes[0].triangles)
                np.testing.assert_array_equal(skin.indices, before.weights['arm'].indices)
                np.testing.assert_array_equal(skin.weights, before.weights['arm'].weights)
                np.testing.assert_array_equal(skin.inverse_bind, before.weights['arm'].inverse_bind)
        np.testing.assert_allclose(*normalized_positions, atol=1e-12)
        np.testing.assert_array_equal(garment.meshes[0].positions, original_garment.meshes[0].positions)
        np.testing.assert_array_equal(garment.meshes[0].triangles, original_garment.meshes[0].triangles)


if __name__ == '__main__':
    unittest.main()
