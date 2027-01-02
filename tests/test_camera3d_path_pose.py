"""Focused tests for Camera3D path pose evaluation."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np

import camera3d_math as cam_math
import rig_math
from rig_errors import RigError
from camera3d_path_pose import PathPoseSampler, sample_path_pose


def make_path(**overrides):
    path = {
        'schema_version': 1,
        'kind': 'camera3d-path',
        'id': 'orbit-path',
        'version': '1.0.0',
        'space': 'world',
        'interpolation': 'bezier',
        'closed': False,
        'control_points_m': [[0, 0, 0], [0, 0, -4], [4, 0, -4], [4, 0, 0]],
        'duration_frames': 24,
        'fps': {'numerator': 24, 'denominator': 1},
        'orientation': 'tangent',
        'target': None,
        'speed': 'arc-length',
        'metadata': {
            'name': 'Orbit path',
            'description': 'Test path for Camera3D pose evaluation.',
            'provenance': {
                'origin': 'procedural-fixture',
                'fixture': True,
                'attribution': 'repo test fixture',
                'license': 'Apache-2.0',
                'inputs': [],
            },
        },
    }
    path.update(overrides)
    return path


def make_target_ref():
    return {
        'id': 'hero-target',
        'version': '1.0.0',
        'path': 'targets/hero.json',
        'sha256': '0' * 64,
        'kind': 'camera3d-target',
    }


def parent_matrix(translation=(0, 0, 0), axis=(0, 1, 0), angle_rad=0.0):
    q = rig_math.axis_angle(axis, angle_rad)
    return cam_math.world_transform({
        'translation': list(translation),
        'rotation': q.tolist(),
        'scale': [1, 1, 1],
    })


def camera_forward(world_matrix):
    m = np.asarray(world_matrix, dtype=np.float64)
    return m[:3, :3] @ np.array([0.0, 0.0, -1.0])


def assert_vec_close(test, actual, expected, atol=1e-6):
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float64),
                               np.asarray(expected, dtype=np.float64),
                               atol=atol, rtol=0.0)


class Camera3DPathPoseTests(unittest.TestCase):
    def test_exact_endpoints_and_explicit_terminal_flag(self):
        path = make_path(
            interpolation='linear',
            control_points_m=[[0, 0, 0], [10, 0, 0]],
            duration_frames=12,
            fps={'numerator': 24, 'denominator': 1},
        )
        sampler = PathPoseSampler(path)

        start = sampler.sample({'frame': 0, 'subframe_ticks': 0})
        self.assertEqual(start['fraction'], Fraction(0))
        self.assertEqual(start['seconds'], Fraction(0))
        self.assertEqual(start['duration_seconds'], Fraction(1, 2))
        self.assertFalse(start['terminal'])
        assert_vec_close(self, start['transform']['translation'], [0, 0, 0])
        assert_vec_close(self, start['forward'], [1, 0, 0])

        with self.assertRaises(RigError) as ctx:
            sampler.sample({'frame': 12, 'subframe_ticks': 0})
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_SHOT')

        end = sampler.sample({'frame': 12, 'subframe_ticks': 0}, terminal=True)
        self.assertEqual(end['fraction'], Fraction(1))
        self.assertEqual(end['seconds'], Fraction(1, 2))
        self.assertTrue(end['terminal'])
        assert_vec_close(self, end['transform']['translation'], [10, 0, 0])
        assert_vec_close(self, end['forward'], [1, 0, 0])

    def test_curved_path_forward_axis_follows_tangent(self):
        path = make_path(
            interpolation='bezier',
            control_points_m=[[0, 0, 0], [0, 0, -4], [4, 0, -4], [4, 0, 0]],
            orientation='tangent',
            speed='arc-length',
            duration_frames=24,
        )
        sampler = PathPoseSampler(path)

        samples = [
            sampler.sample({'frame': 0, 'subframe_ticks': 0}),
            sampler.sample({'frame': 6, 'subframe_ticks': 0}),
            sampler.sample({'frame': 12, 'subframe_ticks': 0}),
            sampler.sample({'frame': 18, 'subframe_ticks': 0}),
            sampler.sample({'frame': 24, 'subframe_ticks': 0}, terminal=True),
        ]

        # At t=0 the tangent points along -Z, at midpoint along +X, at end along +Z.
        assert_vec_close(self, samples[0]['forward'], [0, 0, -1], atol=1e-6)
        assert_vec_close(self, samples[2]['forward'], [1, 0, 0], atol=1e-6)
        assert_vec_close(self, samples[4]['forward'], [0, 0, 1], atol=1e-6)

        for pose in samples:
            assert_vec_close(self, pose['forward'], pose['local_tangent'], atol=1e-6)
            assert_vec_close(self, camera_forward(pose['world_matrix']), pose['forward'], atol=1e-6)
            assert_vec_close(self, pose['up'], [0, 1, 0], atol=1e-6)

    def test_moving_target_orientation_tracks_resolved_target(self):
        path = make_path(
            interpolation='linear',
            control_points_m=[[0, 0, 5], [0, 0, 5]],
            orientation='target',
            target=make_target_ref(),
            speed='parameter',
            duration_frames=10,
        )
        sampler = PathPoseSampler(path)

        targets = [
            ([0, 0, 0], [0, 0, -1]),
            ([5, 0, 5], [1, 0, 0]),
            ([0, 5, 0], [0, 1 / math.sqrt(2), -1 / math.sqrt(2)]),
        ]
        for idx, (target_pos, expected_forward) in enumerate(targets):
            pose = sampler.sample({'frame': idx * 3, 'subframe_ticks': 0}, target_position=target_pos)
            assert_vec_close(self, pose['forward'], expected_forward, atol=1e-6)
            assert_vec_close(self, camera_forward(pose['world_matrix']), expected_forward, atol=1e-6)

    def test_authored_rotation_world_and_parent_space(self):
        rot = rig_math.axis_angle([0, 1, 0], math.pi / 2).tolist()
        world_path = make_path(
            space='world',
            interpolation='linear',
            control_points_m=[[1, 2, 3], [5, 2, 3]],
            orientation='authored',
            speed='parameter',
            duration_frames=4,
        )
        pose = sample_path_pose(world_path, {'frame': 2, 'subframe_ticks': 0}, rotation=rot)
        assert_vec_close(self, pose['transform']['translation'], [3, 2, 3])
        assert_vec_close(self, pose['forward'], [-1, 0, 0], atol=1e-6)

        parent = parent_matrix(translation=(10, 0, -2), axis=(0, 1, 0), angle_rad=math.pi / 2)
        parent_path = make_path(
            space='parent',
            interpolation='linear',
            control_points_m=[[1, 2, 3], [5, 2, 3]],
            orientation='authored',
            speed='parameter',
            duration_frames=4,
        )
        ppose = sample_path_pose(
            parent_path,
            {'frame': 2, 'subframe_ticks': 0},
            parent_transform=parent,
            rotation=rot,
        )
        expected_world = cam_math.world_transform(
            {'translation': [3, 2, 3], 'rotation': rot, 'scale': [1, 1, 1]},
            parent=parent,
        )
        assert_vec_close(self, ppose['world_matrix'], expected_world, atol=1e-6)
        assert_vec_close(self, ppose['transform']['translation'], expected_world[:3, 3], atol=1e-6)
        assert_vec_close(self, ppose['forward'], camera_forward(expected_world), atol=1e-6)

    def test_rotated_parent_transforms_position_and_tangent_forward(self):
        parent = parent_matrix(translation=(2, 1, -3), axis=(0, 1, 0), angle_rad=math.pi / 2)
        path = make_path(
            space='parent',
            interpolation='bezier',
            control_points_m=[[0, 0, 0], [0, 0, -4], [4, 0, -4], [4, 0, 0]],
            orientation='tangent',
            speed='arc-length',
            duration_frames=16,
        )
        sampler = PathPoseSampler(path)
        for frame in (0, 8, 16):
            pose = sampler.sample(
                {'frame': frame, 'subframe_ticks': 0},
                terminal=(frame == 16),
                parent_transform=parent,
            )
            expected_pos = parent[:3, :3] @ np.asarray(pose['local_position']) + parent[:3, 3]
            expected_fwd = parent[:3, :3] @ np.asarray(pose['local_tangent'])
            assert_vec_close(self, pose['transform']['translation'], expected_pos, atol=1e-6)
            assert_vec_close(self, pose['forward'], expected_fwd, atol=1e-6)
            assert_vec_close(self, camera_forward(pose['world_matrix']), expected_fwd, atol=1e-6)

        # Midpoint local tangent is +X; rotated +90 deg around +Y gives -Z.
        mid = sampler.sample({'frame': 8, 'subframe_ticks': 0}, parent_transform=parent)
        assert_vec_close(self, mid['forward'], [0, 0, -1], atol=1e-6)

    def test_closed_seam_matches_start_and_terminal_end(self):
        path = make_path(
            interpolation='linear',
            closed=True,
            control_points_m=[[0, 0, 0], [2, 0, 0], [2, 0, -2]],
            orientation='tangent',
            speed='arc-length',
            duration_frames=24,
        )
        sampler = PathPoseSampler(path)
        start = sampler.sample({'frame': 0, 'subframe_ticks': 0})
        end = sampler.sample({'frame': 24, 'subframe_ticks': 0}, terminal=True)

        assert_vec_close(self, start['transform']['translation'], end['transform']['translation'], atol=1e-9)
        assert_vec_close(self, start['transform']['rotation'], end['transform']['rotation'], atol=1e-9)
        assert_vec_close(self, start['forward'], end['forward'], atol=1e-9)
        assert_vec_close(self, start['world_matrix'], end['world_matrix'], atol=1e-9)
        self.assertFalse(start['terminal'])
        self.assertTrue(end['terminal'])

    def test_fractional_frame_rate_and_subframes(self):
        fps = {'numerator': 24000, 'denominator': 1001}
        path = make_path(
            interpolation='linear',
            control_points_m=[[0, 0, 0], [10, 0, 0]],
            orientation='tangent',
            speed='arc-length',
            duration_frames=10,
            fps=fps,
        )
        pose = sample_path_pose(path, {'frame': 2, 'subframe_ticks': 500_000})
        self.assertEqual(pose['fraction'], Fraction(1, 4))
        self.assertEqual(pose['seconds'], Fraction(25025, 240000))
        self.assertEqual(pose['duration_seconds'], Fraction(1001, 2400))
        assert_vec_close(self, pose['transform']['translation'], [2.5, 0, 0], atol=1e-7)

    def test_shuffled_request_order_is_identical(self):
        path = make_path(
            interpolation='catmull-rom',
            control_points_m=[[0, 0, 0], [2, 0, -2], [4, 1, -3], [6, 0, 0]],
            orientation='tangent',
            speed='arc-length',
            duration_frames=12,
        )
        requests = [
            ({'frame': 0, 'subframe_ticks': 0}, False),
            ({'frame': 3, 'subframe_ticks': 250_000}, False),
            ({'frame': 6, 'subframe_ticks': 500_000}, False),
            ({'frame': 9, 'subframe_ticks': 750_000}, False),
            ({'frame': 12, 'subframe_ticks': 0}, True),
        ]
        sampler = PathPoseSampler(path)
        ordered = {
            (t['frame'], t['subframe_ticks'], term): sampler.sample(t, terminal=term)
            for t, term in requests
        }
        shuffled = list(requests)
        random.Random(10).shuffle(shuffled)
        for t, term in shuffled:
            actual = sampler.sample(t, terminal=term)
            expected = ordered[(t['frame'], t['subframe_ticks'], term)]
            self.assertEqual(actual['fraction'], expected['fraction'])
            assert_vec_close(self, actual['world_matrix'], expected['world_matrix'], atol=1e-12)
            assert_vec_close(self, actual['forward'], expected['forward'], atol=1e-12)

    def test_diagnostics_for_unresolved_orientation_and_degenerate_tangent(self):
        # Degenerate zero-length tangent
        zero_path = make_path(
            interpolation='linear',
            control_points_m=[[1, 2, 3], [1, 2, 3]],
            orientation='tangent',
            speed='arc-length',
        )
        with self.assertRaises(RigError) as ctx:
            sample_path_pose(zero_path, {'frame': 0, 'subframe_ticks': 0})
        self.assertEqual(ctx.exception.report['code'], 'CAMERA_PATH_TANGENT')

        # Tangent parallel to default world up (+Y)
        vertical_path = make_path(
            interpolation='linear',
            control_points_m=[[0, 0, 0], [0, 5, 0]],
            orientation='tangent',
            speed='arc-length',
        )
        with self.assertRaises(RigError) as ctx:
            sample_path_pose(vertical_path, {'frame': 1, 'subframe_ticks': 0})
        self.assertEqual(ctx.exception.report['code'], 'RIG_DIRECTION')

        # Custom up resolves a vertical tangent cleanly
        pose = sample_path_pose(vertical_path, {'frame': 1, 'subframe_ticks': 0}, up=(0, 0, 1))
        assert_vec_close(self, pose['forward'], [0, 1, 0], atol=1e-6)

        # Missing authored rotation
        authored_path = make_path(orientation='authored')
        with self.assertRaises(RigError) as ctx:
            sample_path_pose(authored_path, {'frame': 0, 'subframe_ticks': 0})
        self.assertEqual(ctx.exception.report['code'], 'CAMERA_PATH_ORIENTATION')

        # Missing resolved target position
        target_path = make_path(orientation='target', target=make_target_ref())
        with self.assertRaises(RigError) as ctx:
            sample_path_pose(target_path, {'frame': 0, 'subframe_ticks': 0})
        self.assertEqual(ctx.exception.report['code'], 'CAMERA_PATH_TARGET')

        # Missing parent transform for parent-space path
        parent_path = make_path(space='parent', orientation='tangent')
        with self.assertRaises(RigError) as ctx:
            sample_path_pose(parent_path, {'frame': 0, 'subframe_ticks': 0})
        self.assertEqual(ctx.exception.report['code'], 'CAMERA_PATH_PARENT')

        # Unexpected parent transform for world-space path
        world_path = make_path(space='world', orientation='tangent')
        with self.assertRaises(RigError) as ctx:
            sample_path_pose(world_path, {'frame': 0, 'subframe_ticks': 0}, parent_transform=parent_matrix())
        self.assertEqual(ctx.exception.report['code'], 'CAMERA_PATH_SPACE')

        # Unknown orientation mode bypassing schema validation fails with diagnostic
        bad_path = deepcopy(world_path)
        bad_path['orientation'] = 'roll-only'
        with self.assertRaises(ValueError):
            PathPoseSampler(bad_path)


if __name__ == '__main__':
    unittest.main()
