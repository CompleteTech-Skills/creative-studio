"""Tests for constant-speed world-space path motion baking."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / 'scripts'),
    str(Path(__file__).resolve().parent),
]

from animation3d_contracts import validate_track
from animation3d_path_motion import bake_path_motion
from camera3d_rail import RailSampler
from rig_errors import RigError
from rig_math import qangle, qmatrix, quaternion, slerp
from rig_test_helpers import fixture


def _eval_translation_track(track: dict, frame: float) -> np.ndarray:
    keys = track['keys']
    times = [k['time']['frame'] + k['time'].get('subframe_ticks', 0) / 1_000_000 for k in keys]
    if frame <= times[0]:
        return np.asarray(keys[0]['value'], dtype=float)
    if frame >= times[-1]:
        return np.asarray(keys[-1]['value'], dtype=float)
    for i in range(len(times) - 1):
        if times[i] <= frame <= times[i + 1]:
            u = (frame - times[i]) / (times[i + 1] - times[i])
            a = np.asarray(keys[i]['value'], dtype=float)
            b = np.asarray(keys[i + 1]['value'], dtype=float)
            return a * (1.0 - u) + b * u
    raise AssertionError('Unreachable frame interpolation')


def _eval_rotation_track(track: dict, frame: float) -> np.ndarray:
    keys = track['keys']
    times = [k['time']['frame'] + k['time'].get('subframe_ticks', 0) / 1_000_000 for k in keys]
    if frame <= times[0]:
        return quaternion(keys[0]['value'])
    if frame >= times[-1]:
        return quaternion(keys[-1]['value'])
    for i in range(len(times) - 1):
        if times[i] <= frame <= times[i + 1]:
            u = (frame - times[i]) / (times[i + 1] - times[i])
            return slerp(keys[i]['value'], keys[i + 1]['value'], u)
    raise AssertionError('Unreachable rotation interpolation')


def _bezier_point(pts, t):
    u = 1.0 - t
    return np.array([
        u**3 * pts[0][j] + 3 * u**2 * t * pts[1][j]
        + 3 * u * t**2 * pts[2][j] + t**3 * pts[3][j]
        for j in range(3)
    ], dtype=float)


def _bezier_tangent(pts, t):
    u = 1.0 - t
    d = np.array([
        3 * u**2 * (pts[1][j] - pts[0][j])
        + 6 * u * t * (pts[2][j] - pts[1][j])
        + 3 * t**2 * (pts[3][j] - pts[2][j])
        for j in range(3)
    ], dtype=float)
    return d / np.linalg.norm(d)


def _independent_bezier_arclength_table(pts, n=20000):
    ts = np.linspace(0.0, 1.0, n + 1)
    samples = np.array([_bezier_point(pts, float(t)) for t in ts])
    segs = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(segs)))
    return ts, cum


class Animation3DPathMotionTests(unittest.TestCase):
    def _fps(self, num=24, den=1):
        return {'numerator': num, 'denominator': den}

    def test_equal_traveled_distance_over_unequally_spaced_controls(self):
        path = {
            'interpolation': 'linear',
            'closed': False,
            'control_points_m': [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [10.0, 0.0, 0.0]],
        }
        result = bake_path_motion(
            actor_id='hero',
            path=path,
            fps=self._fps(10, 1),
            start_frame=0,
            end_frame=10,
            speed_mps=10.0,
            forward_axis=[1.0, 0.0, 0.0],
        )
        t_track = result['tracks']['translation']
        r_track = result['tracks']['rotation']
        validate_track(t_track, duration_frames=10)
        validate_track(r_track, duration_frames=10)
        self.assertEqual(len(t_track['keys']), 11)
        self.assertEqual(len(r_track['keys']), 11)

        positions = [np.asarray(k['value']) for k in t_track['keys']]
        step_distances = [float(np.linalg.norm(b - a)) for a, b in zip(positions, positions[1:])]
        for d in step_distances:
            self.assertAlmostEqual(d, 1.0, places=6)
        np.testing.assert_allclose(positions[0], [0.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(positions[-1], [10.0, 0.0, 0.0], atol=1e-9)

    def test_curved_bezier_playback_matches_independent_trajectory_and_heading(self):
        pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [4.0, 0.0, 4.0], [4.0, 0.0, 0.0]]
        path = {'interpolation': 'bezier', 'closed': False, 'control_points_m': pts}
        ts, cum = _independent_bezier_arclength_table(pts, n=20000)
        total_len = float(cum[-1])
        fps = self._fps(24, 1)
        end_frame = 48
        duration_s = end_frame / 24.0
        speed_mps = total_len / duration_s

        result = bake_path_motion(
            actor_id='walker',
            path=path,
            fps=fps,
            start_frame=0,
            end_frame=end_frame,
            step_frames=4,
            speed_mps=speed_mps,
            forward_axis=[0.0, 0.0, 1.0],
            align_heading=True,
        )
        t_track = result['tracks']['translation']
        r_track = result['tracks']['rotation']
        validate_track(t_track, duration_frames=end_frame)
        validate_track(r_track, duration_frames=end_frame)

        # Endpoint sampling must always include start_frame and end_frame
        self.assertEqual(t_track['keys'][0]['time']['frame'], 0)
        self.assertEqual(t_track['keys'][-1]['time']['frame'], end_frame)

        # Compare playback at keyframe and sub-frame positions against independent table
        for frame in (0, 6, 12, 24, 36, 48):
            expected_s = (frame / 24.0) * speed_mps
            t_param = float(np.interp(expected_s, cum, ts))
            expected_pos = _bezier_point(pts, t_param)
            expected_tan = _bezier_tangent(pts, t_param)
            expected_tan[1] = 0.0
            expected_tan /= np.linalg.norm(expected_tan)

            pos = _eval_translation_track(t_track, frame)
            rot = _eval_rotation_track(r_track, frame)
            actual_fwd = qmatrix(rot) @ np.array([0.0, 0.0, 1.0])

            np.testing.assert_allclose(pos, expected_pos, atol=0.05)
            np.testing.assert_allclose(actual_fwd, expected_tan, atol=0.05)

    def test_endpoint_sampling_with_nondivisible_step(self):
        path = {
            'interpolation': 'linear',
            'closed': False,
            'control_points_m': [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        }
        result = bake_path_motion(
            actor_id='runner',
            path=path,
            fps=self._fps(10, 1),
            start_frame=5,
            end_frame=15,
            step_frames=4,
            speed_mps=10.0,
            forward_axis=[1.0, 0.0, 0.0],
        )
        frames = [k['time']['frame'] for k in result['tracks']['translation']['keys']]
        self.assertEqual(frames, [5, 9, 13, 15])
        np.testing.assert_allclose(result['tracks']['translation']['keys'][-1]['value'], [10.0, 0.0, 0.0], atol=1e-9)

    def test_quaternion_sign_continuity_over_closed_loop(self):
        # Square loop in XZ plane guarantees > 180 degree total heading sweep
        path = {
            'interpolation': 'catmull-rom',
            'closed': True,
            'control_points_m': [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 2.0],
                [0.0, 0.0, 2.0],
            ],
        }
        rail = RailSampler(path)
        fps = self._fps(24, 1)
        speed_mps = rail.length / 2.0
        result = bake_path_motion(
            actor_id='looper',
            path=path,
            fps=fps,
            start_frame=0,
            end_frame=48,
            speed_mps=speed_mps,
            forward_axis=[0.0, 0.0, 1.0],
            align_heading=True,
        )
        quats = [np.asarray(k['value']) for k in result['tracks']['rotation']['keys']]
        for prev, curr in zip(quats, quats[1:]):
            self.assertGreaterEqual(float(np.dot(prev, curr)), 0.0)
        # Start and end positions wrap cleanly to the seam
        np.testing.assert_allclose(
            result['tracks']['translation']['keys'][0]['value'],
            result['tracks']['translation']['keys'][-1]['value'],
            atol=1e-6,
        )

    def test_initial_offset_and_local_clip_preserved_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            rig = fixture(tmp, animated=True)
            clip = next(iter(rig.clips.values()))
            clip_before = deepcopy(clip)
            path = {
                'interpolation': 'linear',
                'closed': False,
                'control_points_m': [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            }
            initial_transform = {
                'position': [1.0, 0.5, -2.0],
                'rotation': [0.0, 0.0, 0.0, 1.0],
                'scale': [1.0, 1.0, 1.0],
            }
            result = bake_path_motion(
                actor_id='pet',
                path=path,
                fps=self._fps(int(clip['fps']), 1),
                start_frame=0,
                end_frame=24,
                speed_mps=2.0 / (24 / int(clip['fps'])),
                forward_axis=[1.0, 0.0, 0.0],
                initial_transform=initial_transform,
                local_clip=clip,
                align_heading=False,
            )
            self.assertEqual(clip, clip_before)
            self.assertTrue(result['local_clip_preserved'])
            np.testing.assert_allclose(
                result['tracks']['translation']['keys'][0]['value'],
                [1.0, 0.5, -2.0],
                atol=1e-9,
            )
            np.testing.assert_allclose(
                result['tracks']['translation']['keys'][-1]['value'],
                [3.0, 0.5, -2.0],
                atol=1e-9,
            )
            for key in result['tracks']['rotation']['keys']:
                self.assertAlmostEqual(qangle(key['value'], [0.0, 0.0, 0.0, 1.0]), 0.0, places=9)

    def test_reports_vertical_heading_and_zero_length_spans(self):
        vertical_path = {
            'interpolation': 'linear',
            'closed': False,
            'control_points_m': [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]],
        }
        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='climber',
                path=vertical_path,
                fps=self._fps(24, 1),
                start_frame=0,
                end_frame=24,
                speed_mps=1.0,
                align_heading=True,
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_VERTICAL_HEADING')

        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='climber',
                path={
                    'interpolation': 'linear',
                    'closed': False,
                    'control_points_m': [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
                },
                fps=self._fps(24, 1),
                start_frame=0,
                end_frame=24,
                speed_mps=1.0,
                forward_axis=[0.0, 1.0, 0.0],
                align_heading=True,
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_VERTICAL_HEADING')

        zero_path = {
            'interpolation': 'linear',
            'closed': False,
            'control_points_m': [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        }
        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='still',
                path=zero_path,
                fps=self._fps(24, 1),
                start_frame=0,
                end_frame=24,
                speed_mps=1.0,
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_ZERO_LENGTH')

        ambiguous_span = {
            'interpolation': 'linear',
            'closed': False,
            'control_points_m': [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        }
        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='paused',
                path=ambiguous_span,
                fps=self._fps(2, 1),
                start_frame=0,
                end_frame=2,
                speed_mps=2.0,
                forward_axis=[1.0, 0.0, 0.0],
                align_heading=True,
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_AMBIGUOUS_SPAN')

    def test_rejects_incompatible_rates_and_spaces_unless_converted(self):
        path = {
            'interpolation': 'linear',
            'closed': False,
            'control_points_m': [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        }
        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='hero',
                path=path,
                path_space='local',
                fps=self._fps(24, 1),
                start_frame=0,
                end_frame=24,
                speed_mps=1.0,
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_SPACE')

        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='hero',
                path=path,
                path_units='centimeters',
                fps=self._fps(24, 1),
                start_frame=0,
                end_frame=24,
                speed_mps=1.0,
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_SPACE')

        unit_converted = bake_path_motion(
            actor_id='hero',
            path={
                'interpolation': 'linear',
                'closed': False,
                'control_points_m': [[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]],
            },
            path_units='centimeters',
            unit_scale=0.01,
            fps=self._fps(24, 1),
            start_frame=0,
            end_frame=24,
            speed_mps=5.0,
            forward_axis=[1.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(
            unit_converted['tracks']['translation']['keys'][-1]['value'],
            [5.0, 0.0, 0.0],
            atol=1e-9,
        )

        # Explicitly providing a conversion matrix converts local path into world space
        shift = np.eye(4)
        shift[:3, 3] = [10.0, 0.0, 0.0]
        converted = bake_path_motion(
            actor_id='hero',
            path=path,
            path_space='local',
            path_to_world=shift,
            fps=self._fps(24, 1),
            start_frame=0,
            end_frame=24,
            speed_mps=1.0,
            forward_axis=[1.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(
            converted['tracks']['translation']['keys'][0]['value'],
            [10.0, 0.0, 0.0],
            atol=1e-9,
        )

        # Incompatible clip fps must be rejected unless explicit conversion is requested
        fake_clip = {'id': 'walk', 'fps': 30, 'duration': 2.0, 'tracks': []}
        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='hero',
                path=path,
                fps=self._fps(24, 1),
                start_frame=0,
                end_frame=24,
                speed_mps=1.0,
                local_clip=fake_clip,
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_RATE_MISMATCH')

        allowed = bake_path_motion(
            actor_id='hero',
            path=path,
            fps=self._fps(24, 1),
            start_frame=0,
            end_frame=24,
            speed_mps=1.0,
            local_clip=fake_clip,
            allow_rate_conversion=True,
        )
        self.assertEqual(allowed['fps'], {'numerator': 24, 'denominator': 1})
        self.assertEqual(allowed['local_clip_rate_converted'], True)

    def test_open_path_overflow_errors_by_default_and_can_clamp(self):
        path = {
            'interpolation': 'linear',
            'closed': False,
            'control_points_m': [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        }
        with self.assertRaises(RigError) as ctx:
            bake_path_motion(
                actor_id='hero',
                path=path,
                fps=self._fps(10, 1),
                start_frame=0,
                end_frame=10,
                speed_mps=5.0,
                forward_axis=[1.0, 0.0, 0.0],
            )
        self.assertEqual(ctx.exception.report['code'], 'ANIMATION_PATH_RANGE')

        clamped = bake_path_motion(
            actor_id='hero',
            path=path,
            fps=self._fps(10, 1),
            start_frame=0,
            end_frame=10,
            speed_mps=5.0,
            forward_axis=[1.0, 0.0, 0.0],
            overflow='clamp',
        )
        np.testing.assert_allclose(
            clamped['tracks']['translation']['keys'][-1]['value'],
            [2.0, 0.0, 0.0],
            atol=1e-9,
        )


if __name__ == '__main__':
    unittest.main()
