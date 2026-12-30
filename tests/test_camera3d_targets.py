"""Camera3D target resolution against immutable evaluated scene frames."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_targets as targets


PIN = {'id': 'scene-main', 'version': '1.0.0', 'path': 'scene.json',
       'sha256': 'a' * 64, 'kind': 'scene3d-scene'}


def matrix(position=(0, 0, 0), angle=0, axis='y'):
    c, s = np.cos(angle), np.sin(angle)
    rotation = {'x': [[1, 0, 0], [0, c, -s], [0, s, c]],
                'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result.tolist()


def target(node='aim', space='node', offset=(0, 0, -1), attachment=None):
    return {'schema_version': 1, 'kind': 'camera3d-target', 'id': 'target-main',
            'version': '1.0.0', 'scene': dict(PIN), 'node': node,
            'attachment': attachment, 'offset_m': list(offset), 'space': space}


def frame(nodes=None, attachments=None):
    return {'scene_pin': dict(PIN), 'nodes': nodes or {}, 'attachments': attachments or {}}


class Camera3DTargetTests(unittest.TestCase):
    def resolve(self, value, f, **kwargs):
        return np.asarray(targets.resolve_target(value, f, **kwargs), dtype=float)

    def test_node_offset_uses_rotated_parent_world_matrix(self):
        parent = np.asarray(matrix((4, 2, 0), np.pi / 2))
        local_child = np.asarray(matrix((1, 0, 0)))
        child_world = parent @ local_child
        f = frame({'aim': {'world_matrix': child_world.tolist()}})
        actual = self.resolve(target(offset=(0, 0, -2)), f)
        expected = child_world @ np.array([0, 0, -2, 1])
        np.testing.assert_allclose(actual, expected[:3], atol=1e-9)

    def test_socket_uses_current_socket_world_transform_and_actual_owner(self):
        socket_id = 'hand-socket'
        f1 = frame({'aim': {'world_matrix': matrix((90, 0, 0))},
                    'arm': {'world_matrix': matrix((0, 0, 0))}},
                   {socket_id: {'owner': 'arm', 'world_matrix': matrix((1, 0, 0))}})
        f2 = frame({'aim': {'world_matrix': matrix((90, 0, 0))},
                    'arm': {'world_matrix': matrix((0, 0, 0))}},
                   {socket_id: {'owner': 'arm', 'world_matrix': matrix((8, 3, 0))}})
        aimed = target('aim', 'socket', (0, 0, -1), socket_id)
        np.testing.assert_allclose(self.resolve(aimed, f1), [1, 0, -1])
        np.testing.assert_allclose(self.resolve(aimed, f2), [8, 3, -1])

    def test_bone_target_uses_evaluated_pose_and_explicit_blender_conversion(self):
        # Blender basis maps canonical (x,y,z) to (x,-z,y).
        posed_blender = matrix((2, 3, 4), np.pi / 2, 'z')
        f = frame({'rig-node': {'world_matrix': matrix((99, 0, 0))}})
        actual = self.resolve(target('rig-node', 'bone', (1, 0, 0), 'hand'), f,
                              evaluated_rig={'rig-node': {'basis': 'blender',
                                                         'bones': {'hand': posed_blender}}})
        b = np.asarray(posed_blender)
        # Blender-from-canonical basis from the rig contract, applied by conjugation.
        blender_from_canonical = np.array([[1, 0, 0, 0], [0, 0, -1, 0],
                                           [0, 1, 0, 0], [0, 0, 0, 1]])
        convert = blender_from_canonical.T
        expected = convert @ b @ blender_from_canonical @ np.array([1, 0, 0, 1])
        np.testing.assert_allclose(actual, expected[:3], atol=1e-9)

    def test_world_offset_does_not_rotate_with_node(self):
        f = frame({'aim': {'world_matrix': matrix((2, 3, 4), np.pi / 2)}})
        np.testing.assert_allclose(self.resolve(target(offset=(1, 0, 0), space='world'), f),
                                   [1, 0, 0])

    def test_rejects_scene_pin_mismatch_missing_attachment_and_missing_pose(self):
        f = frame({'aim': {'world_matrix': matrix()}})
        wrong = target()
        wrong['scene']['sha256'] = 'b' * 64
        with self.assertRaises(ValueError):
            self.resolve(wrong, f)
        with self.assertRaises(ValueError):
            self.resolve(target('aim', 'socket', attachment='missing'), f)
        owner_missing = frame({'aim': {'world_matrix': matrix()}},
                              {'socket': {'owner': 'gone', 'world_matrix': matrix()}})
        with self.assertRaises(ValueError):
            self.resolve(target('aim', 'socket', attachment='socket'), owner_missing)
        with self.assertRaises(ValueError):
            self.resolve(target('aim', 'bone', attachment='hand'), f, evaluated_rig={})

    def test_parallel_up_fallback_is_deterministic_for_both_vertical_directions(self):
        for point in ([0, 5, 0], [0, -5, 0]):
            quat, status = targets.aim([0, 0, 0], point, up=(0, 1, 0))
            self.assertEqual(status, 'fallback-up-x')
            np.testing.assert_allclose(quat, targets.aim([0, 0, 0], point, up=(0, 1, 0))[0])
            rotation = np.asarray(__import__('rig_math').qmatrix(quat))
            np.testing.assert_allclose(-rotation[:, 2], np.asarray(point) / 5, atol=1e-8)
        quat, status = targets.aim([0, 0, 0], [5, 0, 0], up=(1, 0, 0))
        self.assertEqual(status, 'fallback-up-y')
        rotation = np.asarray(__import__('rig_math').qmatrix(quat))
        np.testing.assert_allclose(-rotation[:, 2], [1, 0, 0], atol=1e-8)

    def test_coincident_target_reports_no_direction(self):
        self.assertEqual(targets.aim([1, 2, 3], [1, 2, 3]), (None, 'coincident'))

    def test_out_of_order_repeated_frame_evaluation_has_no_stale_target_cache(self):
        moving = target('aim', 'node', (0, 0, -1))
        f_a = frame({'aim': {'world_matrix': matrix((1, 0, 0), np.pi / 2)}})
        f_b = frame({'aim': {'world_matrix': matrix((0, 2, 0), -np.pi / 2)}})
        a1 = self.resolve(moving, f_a)
        b = self.resolve(moving, f_b)
        a2 = self.resolve(moving, f_a)
        np.testing.assert_allclose(a1, a2)
        np.testing.assert_allclose(a1, [0, 0, 0], atol=1e-9)
        np.testing.assert_allclose(b, [1, 2, 0], atol=1e-9)

    def test_camera_forward_tracks_independently_transformed_targets(self):
        camera = np.array([2.0, 1.0, 3.0])
        world_matrices = [matrix((5.0, 2.0, -1.0), np.pi / 3),
                          matrix((-2.0, 4.0, 1.0), -np.pi / 4, 'x')]
        for index, world in enumerate(world_matrices):
            f = frame({f'aim-{index}': {'world_matrix': world}})
            value = target(f'aim-{index}', 'node', (0.25, 0.5, -1.5))
            resolved = self.resolve(value, f)
            independently_transformed = np.asarray(world) @ np.array([0.25, 0.5, -1.5, 1.0])
            np.testing.assert_allclose(resolved, independently_transformed[:3], atol=1e-9)
            point = independently_transformed[:3]
            q, state = targets.aim(camera, point, up=(0, 1, 0))
            self.assertEqual(state, 'ok')
            rotation = np.asarray(__import__('rig_math').qmatrix(q))
            forward = -rotation[:, 2]
            expected = (point - camera) / np.linalg.norm(point - camera)
            np.testing.assert_allclose(forward, expected, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
