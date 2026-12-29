"""Offline registry-to-native rotation track orientation oracle."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_registry import TargetRegistry, sample_track
from rig_test_helpers import fixture


def z_rotation(angle):
    return [0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]


def basis_images(quaternion):
    x, y, z, w = quaternion
    matrix = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])
    return matrix @ np.eye(3)


class Animation3DRotationTrackOracleTests(unittest.TestCase):
    def test_registry_samples_shortest_arc_rotation_segments_repeatably(self):
        with tempfile.TemporaryDirectory() as directory:
            rig = fixture(Path(directory), animated=False)
            registry = TargetRegistry.from_rig(rig.root, 'actor')
            track = {
                'id': 'bone-turn',
                'target': {'kind': 'bone', 'actor_id': 'actor', 'bone_id': 'b1', 'property': 'rotation'},
                'value_type': 'quaternion',
                'default_value': z_rotation(0),
                'keys': [
                    {'time': {'frame': 2}, 'value': z_rotation(0.4), 'interpolation': 'quaternion-slerp'},
                    {'time': {'frame': 6}, 'value': z_rotation(1.2), 'interpolation': 'quaternion-slerp'},
                    {'time': {'frame': 10}, 'value': [-v for v in z_rotation(2.0)], 'interpolation': 'quaternion-slerp'},
                ],
                'extrapolation_before': 'hold', 'extrapolation_after': 'hold', 'enabled': True,
            }
            registry.validate_track(track)

            # Angles are literal expectations from the selected short arcs: 0.4,
            # then 0.4 + fraction * 0.8, then 1.2 + fraction * 0.8 radians.
            samples = [
                ({'frame': 2}, 0.4), ({'frame': 3}, 0.6), ({'frame': 4}, 0.8),
                ({'frame': 5, 'subframe_ticks': 500000}, 1.1),
                ({'frame': 6}, 1.2), ({'frame': 7}, 1.4), ({'frame': 8}, 1.6),
                ({'frame': 9}, 1.8), ({'frame': 10}, 2.0),
            ]
            results = {}
            for time, angle in samples:
                result = basis_images(sample_track(track, time, registry))
                expected = np.array([[math.cos(angle), -math.sin(angle), 0],
                                     [math.sin(angle), math.cos(angle), 0],
                                     [0, 0, 1]])
                np.testing.assert_allclose(result, expected @ np.eye(3), atol=1e-12)
                results[(time['frame'], time.get('subframe_ticks', 0))] = result

            # Same orientation when the second segment's endpoint uses q or -q.
            positive = dict(track)
            positive['keys'] = [dict(key) for key in track['keys']]
            positive['keys'][-1]['value'] = z_rotation(2.0)
            for time, _ in samples:
                negated_result = basis_images(sample_track(track, time, registry))
                positive_result = basis_images(sample_track(positive, time, registry))
                np.testing.assert_allclose(negated_result, positive_result, atol=1e-12)

            # Nonsequential calls reproduce the same orientation at each time.
            for time in ({'frame': 9}, {'frame': 3}, {'frame': 7}, {'frame': 4},
                         {'frame': 9}, {'frame': 2}, {'frame': 8},
                         {'frame': 5, 'subframe_ticks': 500000}):
                key = (time['frame'], time.get('subframe_ticks', 0))
                np.testing.assert_allclose(
                    basis_images(sample_track(track, time, registry)), results[key], atol=1e-12)
