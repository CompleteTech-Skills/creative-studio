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
from rig_models import Geometry, Mesh, RigAsset, validate_geometry
from rig_skeleton import skeleton_from_heads, validate_skeleton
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
    def test_rotated_socket_on_nonuniformly_scaled_bone(self):
        skeleton = skeleton_from_heads([dict(id='root', parent=None, role='root',
                                              head=[0, 0, 0], tail=[0, 1, 0])])
        skeleton['bones'][0]['rest']['scale'] = [2, 1, 1]
        validate_skeleton(skeleton)
        rotation = axis_angle([0, 0, 1], np.pi / 4).tolist()
        attachment = dict(id='socket', bone='root', transform=dict(
            translation=[.2, .3, 0], rotation=rotation, scale=[1, 1, 1]))
        body = tube('body', [[0, 0, 0], [0, 1, 0]], .2, 0, subdivisions=4)
        rig = RigAsset(dict(skeleton=skeleton, attachments=[attachment]), Geometry([body]))
        item = wearable()
        item.meshes[0].morphs = {'shape': {'POSITION': np.array([[.01, .02, 0.]] * 3)}}
        before = deepcopy(item)
        orient = qmatrix(rotation)
        for mode, radial in [('rigid_uniform', 1.), ('anisotropic_bone_span', 2.)]:
            with self.subTest(mode=mode):
                fitted, socket = fit_wearable(rig, item, 'socket', 1., .1,
                                              mode=mode, body_meshes=['body'])
                # The orientation is the bone rotation followed by the socket
                # rotation; scaling uses the world bone axis, not socket shear.
                linear = np.diag([radial, 1., radial]) @ orient
                np.testing.assert_allclose(socket[:3, 3], [.4, .3, 0], atol=1e-8)
                np.testing.assert_allclose(fitted.meshes[0].positions,
                                           item.meshes[0].positions @ linear.T + socket[:3, 3], atol=1e-8)
                normal = item.meshes[0].attributes['NORMAL'] @ np.linalg.inv(linear)
                normal /= np.linalg.norm(normal, axis=1, keepdims=True)
                np.testing.assert_allclose(fitted.meshes[0].attributes['NORMAL'], normal, atol=1e-8)
                np.testing.assert_allclose(fitted.meshes[0].morphs['shape']['POSITION'],
                                           item.meshes[0].morphs['shape']['POSITION'] @ linear.T, atol=1e-8)
        np.testing.assert_array_equal(item.meshes[0].positions, before.meshes[0].positions)

    def test_duplicate_socket_uses_last_bone_for_scale(self):
        rig, span = fixture()
        other = next(b for b in rig.skeleton['bones'] if b['id'] == 'forearm.left')
        self.assertNotAlmostEqual(span, other['length'])
        socket = deepcopy(rig.manifest['attachments'][0])
        socket['bone'] = other['id']
        rig.manifest['attachments'].append(socket)
        item = wearable()
        fitted, matrix = fit_wearable(rig, item, 'shoulder', other['length'], .08, body_meshes=['arm'])
        np.testing.assert_allclose(fitted.meshes[0].positions,
                                   item.meshes[0].positions @ matrix[:3, :3].T + matrix[:3, 3], atol=1e-8)

    def test_shared_attributes_and_morphs_transform_once(self):
        rig, span = fixture()
        item = wearable()
        first = item.meshes[0]
        first.attributes['TANGENT'] = np.array([[1., 0., 0., 1.]] * 3)
        target = {'POSITION': np.array([[.01, 0., 0.]] * 3),
                  'NORMAL': np.array([[0., .02, 0.]] * 3),
                  'TANGENT': np.array([[0., .03, 0.]] * 3)}
        first.morphs = {'a': target, 'b': target}
        second = deepcopy(first)
        second.id = 'second'
        second.attributes = first.attributes
        second.morphs = first.morphs
        item.meshes.append(second)
        item.materials = [{}]
        validate_geometry(item)
        before = deepcopy(item)
        fitted, socket = fit_wearable(rig, item, 'shoulder', span / 2, .08, body_meshes=['arm'])
        rotation = socket[:3, :3]
        for mesh in fitted.meshes:
            for name in ('a', 'b'):
                np.testing.assert_allclose(mesh.morphs[name]['POSITION'], target['POSITION'] @ rotation.T * 2, atol=1e-8)
                for semantic in ('NORMAL', 'TANGENT'):
                    base_length = np.linalg.norm(first.attributes[semantic][0, :3])
                    np.testing.assert_allclose(mesh.morphs[name][semantic], target[semantic] @ rotation.T / base_length, atol=1e-8)
            for semantic in ('NORMAL', 'TANGENT'):
                np.testing.assert_allclose(mesh.attributes[semantic], fitted.meshes[0].attributes[semantic], atol=1e-8)
        for mesh, original in zip(item.meshes, before.meshes):
            for semantic in first.attributes:
                np.testing.assert_array_equal(mesh.attributes[semantic], original.attributes[semantic])
            for name in ('a', 'b'):
                for semantic in target:
                    np.testing.assert_array_equal(mesh.morphs[name][semantic], original.morphs[name][semantic])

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
