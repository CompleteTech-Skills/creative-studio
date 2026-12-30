"""Native Animation3D Hermite sampling against an independent basis oracle."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_registry import TargetRegistry, sample_track
from rig_test_helpers import fixture


def hermite_oracle(p0, p1, m0, m1, t, duration):
    """Cubic Hermite basis; m values are derivatives per frame."""
    t2, t3 = t * t, t * t * t
    h00, h10 = 2*t3 - 3*t2 + 1, t3 - 2*t2 + t
    h01, h11 = -2*t3 + 3*t2, t3 - t2
    return (h00 * np.asarray(p0) + h10 * duration * np.asarray(m0)
            + h01 * np.asarray(p1) + h11 * duration * np.asarray(m1))


class HermiteSubframeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rig = fixture(Path(self.tmp.name), animated=False)
        self.registry = TargetRegistry.from_rig(self.rig.root, 'robot')

    def track(self, start):
        return {
            'id': 'asymmetric-translation',
            'target': {'kind': 'bone', 'actor_id': 'robot', 'bone_id': 'b0', 'property': 'translation'},
            'value_type': 'vec3', 'default_value': [9, 9, 9],
            'keys': [
                {'time': {'frame': start}, 'value': [-1.5, 2.25, 0.75],
                 'interpolation': 'hermite', 'out_tangent': [0.8, -0.35, 0.2]},
                {'time': {'frame': start + 7}, 'value': [3.0, -0.5, 2.25],
                 'in_tangent': [-0.25, 0.6, -0.45]},
            ],
            'extrapolation_before': 'hold', 'extrapolation_after': 'hold', 'enabled': True,
        }

    def test_exact_subframes_match_oracle_at_zero_and_large_absolute_frames(self):
        by_start = {}
        for start in (40, 9_999_990):
            track = self.track(start)
            self.registry.validate_track(track)
            offsets = [6.75, 0.125, 3.5, 0.001, 6.999, 2.25, 5.875]
            results = {}
            for offset in offsets:
                frame = start + int(offset)
                ticks = round((offset - int(offset)) * 1_000_000)
                results[offset] = sample_track(track, {'frame': frame, 'subframe_ticks': ticks}, self.registry)
                expected = hermite_oracle(track['keys'][0]['value'], track['keys'][1]['value'],
                                          track['keys'][0]['out_tangent'], track['keys'][1]['in_tangent'],
                                          offset / 7, 7)
                np.testing.assert_allclose(results[offset], expected, rtol=0, atol=1e-12)
            by_start[start] = results
            self.assertEqual(results[6.75], sample_track(track, {'frame': start + 6, 'subframe_ticks': 750000}, self.registry))
            np.testing.assert_allclose(sample_track(track, {'frame': start - 1}, self.registry), track['keys'][0]['value'])
            np.testing.assert_allclose(sample_track(track, {'frame': start + 7}, self.registry), track['keys'][1]['value'])
            np.testing.assert_allclose(sample_track(track, {'frame': start + 8}, self.registry), track['keys'][1]['value'])
        for offset in by_start[40]:
            np.testing.assert_allclose(by_start[40][offset], by_start[9_999_990][offset], rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
