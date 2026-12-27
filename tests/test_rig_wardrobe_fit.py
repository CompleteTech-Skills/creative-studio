"""Socket fitting uses measured proportions in the native rest frame."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_demo import tube
from rig_errors import RigError
from rig_math import axis_angle, qmatrix
from rig_models import Geometry, Mesh, RigAsset
from rig_skeleton import skeleton_from_heads
from rig_templates import load_rig_template
from wardrobe_fit import fit_wearable


def fixture(scale=1., radius=.08, rotation=None, side='left'):
    specs = deepcopy(load_rig_template('humanoid')['bones'])
    for bone in specs:
        bone['head'] = (np.asarray(bone['head']) * scale).tolist()
        bone['tail'] = (np.asarray(bone['tail']) * scale).tolist()
    skeleton = skeleton_from_heads(specs)
    bone = next(b for b in skeleton['bones'] if b['id'] == 'upper-arm.' + side)
    body = tube('arm', [bone['head'], bone['tail']], radius * scale, 0, subdivisions=4)
    socket = dict(id='shoulder', bone=bone['id'], transform=dict(
        translation=[0, 0, 0], rotation=rotation or [0, 0, 0, 1], scale=[1, 1, 1]))
    return RigAsset(dict(skeleton=skeleton, attachments=[socket]), Geometry([body])), bone['length']


def wearable():
    return Geometry([Mesh('armor', np.array([[0., 0., 0.], [.08, 0, 0], [0, .1, 0]]),
                          np.array([[0, 1, 2]]), attributes={'NORMAL': np.array([[1., 1., 0.]] * 3)})])


class WardrobeFitTests(unittest.TestCase):
    def test_scaled_humanoid_placement_and_uniform_proportions(self):
        base, reference_span = fixture()
        for side in ('left', 'right'):
            for factor in (.6, 1.4):
                rig, _ = fixture(factor, side=side)
                original = wearable(); before = deepcopy(original); manifest = deepcopy(rig.manifest)
                fitted, socket = fit_wearable(rig, original, 'shoulder', reference_span, .08,
                                              body_meshes=['arm'])
                self.assertLess(np.linalg.norm(fitted.meshes[0].positions[0] - socket[:3, 3]), .002)
                self.assertAlmostEqual(np.linalg.norm(fitted.meshes[0].positions[1] - socket[:3, 3]), .08 * factor)
                self.assertAlmostEqual(np.linalg.norm(fitted.meshes[0].positions[2] - socket[:3, 3]), .1 * factor)
                np.testing.assert_array_equal(original.meshes[0].positions, before.meshes[0].positions)
                self.assertEqual(rig.manifest, manifest)

    def test_anisotropic_rotated_socket_and_normals(self):
        rotation = axis_angle([0, 0, 1], np.pi / 2).tolist()
        rig, span = fixture(radius=.16, rotation=rotation)
        item = wearable()
        fitted, socket = fit_wearable(rig, item, 'shoulder', span, .08,
                                      mode='anisotropic_bone_span', body_meshes=['arm'])
        # Socket-local X is the bone axis after this socket rotation.
        linear = socket[:3, :3] @ np.diag([1., 2., 2.])
        np.testing.assert_allclose(fitted.meshes[0].positions, item.meshes[0].positions @ linear.T + socket[:3, 3], atol=1e-8)
        normal = np.array([1., .5, 0.]); normal /= np.linalg.norm(normal)
        np.testing.assert_allclose(fitted.meshes[0].attributes['NORMAL'][0], socket[:3, :3] @ normal, atol=1e-8)

    def test_missing_socket_and_degenerate_references(self):
        rig, span = fixture()
        for socket, refspan, radius in [('missing', span, .08), ('shoulder', 0, .08), ('shoulder', span, 0)]:
            with self.subTest(socket=socket, span=refspan, radius=radius), self.assertRaises(RigError):
                fit_wearable(rig, wearable(), socket, refspan, radius, body_meshes=['arm'])
        bone = next(b for b in rig.skeleton['bones'] if b['id'] == 'upper-arm.left')
        bone['tail'] = bone['head'][:]
        with self.assertRaises(RigError):
            fit_wearable(rig, wearable(), 'shoulder', span, .08, body_meshes=['arm'])


if __name__ == '__main__':
    unittest.main()
