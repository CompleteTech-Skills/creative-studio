"""Cut velocity measurements use real Scene3D evaluations at exact times."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scene3d_example import build_example
from continuity_velocity import measure_cut_velocity


class CutVelocityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        self.bundle = build_example(self.root)
        self.scene = self.bundle['documents']['example-scene.json']
        self.out = self.bundle['documents']['example-shot.json']
        self.inc = deepcopy(self.out)
        self.inc['id'] = 'incoming-shot'
        self.inc['name'] = 'Incoming shot'
        self.bundle['documents']['incoming-shot.json'] = self.inc

    @staticmethod
    def track(target, start, end, first, last):
        return dict(target=target, property='translation', interpolation='linear',
                    keys=[dict(frame=start, value=list(first)), dict(frame=end, value=list(last))])

    def side(self, shot, fps, target, track, sample_times):
        shot['fps'] = dict(numerator=fps, denominator=1)
        # Keep the final track key just inside the shot's half-open duration.
        shot['duration_frames'] = fps + 1
        shot['tracks'] = [track]
        return dict(scene='example-scene', shot=shot['id'], node=target,
                    sample_times=list(sample_times))

    def measure(self, outgoing, incoming, mapping=None, tolerance=1e-8):
        return measure_cut_velocity(self.bundle, dict(
            outgoing=outgoing, incoming=incoming,
            mapping=(mapping if mapping is not None else np.eye(4).tolist()),
            tolerance=tolerance, units='m/s'), source_root=self.root)

    def test_equal_motion_different_frame_rates_and_evidence(self):
        # Both tracks describe 2 m/s despite having different frame rates.
        out = self.side(self.out, 24, 'mesh', self.track('mesh', 0, 24, [2, 0, 0], [4, 0, 0]),
                        [Fraction(11, 12), Fraction(23, 24)])
        inc = self.side(self.inc, 48, 'mesh', self.track('mesh', 0, 48, [4, 0, 0], [6, 0, 0]),
                        [Fraction(0), Fraction(1, 48)])
        result = self.measure(out, inc)
        self.assertTrue(result['available'])
        self.assertEqual(result['status'], 'measured')
        self.assertEqual(result['measurement_kind'], 'finite-difference')
        self.assertEqual(result['units'], 'm/s')
        self.assertEqual(result['tolerance'], 1e-8)
        np.testing.assert_allclose(result['outgoing']['velocity'], [2, 0, 0])
        np.testing.assert_allclose(result['incoming']['velocity'], [2, 0, 0])
        self.assertAlmostEqual(result['residual_magnitude'], 0)
        self.assertTrue(result['within_tolerance'])
        self.assertEqual(result['outgoing']['last_sample_used']['time'],
                         dict(numerator=23, denominator=24))
        self.assertEqual(result['outgoing']['last_sample_used']['frame'],
                         dict(numerator=23, denominator=1))
        self.assertEqual(result['outgoing']['samples'][-1]['evaluation']['shot']['id'], 'example-shot')

    def test_rotated_world_mapping_excludes_translation(self):
        out = self.side(self.out, 24, 'mesh', self.track('mesh', 0, 24, [2, 0, 0], [3, 0, 0]),
                        [Fraction(0), Fraction(1, 24)])
        inc = self.side(self.inc, 24, 'mesh', self.track('mesh', 0, 24, [5, 0, 0], [5, 1, 0]),
                        [Fraction(0), Fraction(1, 24)])
        mapping = [[0, -1, 0, 91], [1, 0, 0, -37], [0, 0, 1, 12], [0, 0, 0, 1]]
        result = self.measure(out, inc, mapping)
        np.testing.assert_allclose(result['mapped_outgoing_velocity'], [0, 1, 0], atol=1e-8)
        self.assertLess(result['residual_magnitude'], 1e-8)

    def test_moving_parent_is_measured_from_world_positions(self):
        self.scene['nodes'][1]['parent'] = 'moving-parent'
        parent = deepcopy(self.scene['nodes'][0])
        parent.update(id='moving-parent', name='moving-parent', parent=None)
        self.scene['nodes'].append(parent)
        self.scene['nodes'][1]['parent'] = 'moving-parent'
        self.scene['roots'] = ['root', 'moving-parent']
        out = self.side(self.out, 24, 'mesh', self.track('moving-parent', 0, 24, [0, 0, 0], [1, 0, 0]),
                        [Fraction(0), Fraction(1, 24)])
        inc = self.side(self.inc, 24, 'mesh', self.track('moving-parent', 0, 24, [3, 0, 0], [4, 0, 0]),
                        [Fraction(0), Fraction(1, 24)])
        result = self.measure(out, inc)
        np.testing.assert_allclose(result['outgoing']['velocity'], [1, 0, 0], atol=1e-8)
        np.testing.assert_allclose(result['incoming']['velocity'], [1, 0, 0], atol=1e-8)

    def test_reversed_trajectory_reports_nonzero_residual(self):
        out = self.side(self.out, 24, 'mesh', self.track('mesh', 0, 24, [2, 0, 0], [3, 0, 0]),
                        [Fraction(0), Fraction(1, 24)])
        inc = self.side(self.inc, 24, 'mesh', self.track('mesh', 0, 24, [5, 0, 0], [4, 0, 0]),
                        [Fraction(0), Fraction(1, 24)])
        result = self.measure(out, inc)
        np.testing.assert_allclose(result['incoming']['velocity'], [-1, 0, 0], atol=1e-8)
        self.assertAlmostEqual(result['residual_magnitude'], 2)
        self.assertFalse(result['within_tolerance'])

    def test_gap_jump_insufficient_samples_and_unsupported_mapping_unavailable(self):
        base_out = self.side(self.out, 24, 'mesh', self.track('mesh', 0, 24, [2, 0, 0], [3, 0, 0]),
                             [Fraction(0), Fraction(1, 24)])
        base_inc = self.side(self.inc, 24, 'mesh', self.track('mesh', 0, 24, [3, 0, 0], [4, 0, 0]),
                             [Fraction(0), Fraction(1, 24)])
        for reason, outgoing, incoming, mapping in (
            ('gap', {**base_out, 'available': False}, base_inc, np.eye(4).tolist()),
            ('jump', base_out, {**base_inc, 'discontinuity': 'jump'}, np.eye(4).tolist()),
            ('insufficient-samples', {**base_out, 'sample_times': [Fraction(1, 24)]}, base_inc,
             np.eye(4).tolist()),
            ('unsupported-mapping', base_out, base_inc,
             [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]),
        ):
            with self.subTest(reason=reason):
                result = self.measure(outgoing, incoming, mapping)
                self.assertFalse(result['available'])
                self.assertEqual(result['status'], 'unavailable')
                self.assertEqual(result['reason'], reason)


if __name__ == '__main__':
    unittest.main()
