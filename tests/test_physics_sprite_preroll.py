"""Continuous spring-chain pre-roll and measured loop seam behavior."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_sprite_preroll import preroll_spring_chain


class SpringSpritePrerollTests(unittest.TestCase):
    def setUp(self):
        # One complete sampled motion period. Repetition exercises state carry
        # across the last-to-first root transition.
        self.roots = np.array([
            [0., 0., 0.], [.18, 0., 0.], [.31, .04, 0.],
            [.18, .08, 0.], [0., .08, 0.], [-.12, .04, 0.],
        ])
        self.rest = np.array([[0., -1., 0.], [0., -.7, 0.]])
        self.options = dict(
            fps=30, substeps=4, stiffness=35., drag=1., damping=3.,
            max_angle_rad=.7, gravity=(0., 0., 0.),
            blend_window_frames=3, position_threshold=10.,
        )

    def run_preroll(self, warmup_cycles, **options):
        return preroll_spring_chain(
            self.roots, self.rest, warmup_cycles=warmup_cycles,
            **(self.options | options))

    def test_matches_independently_sliced_continuous_solve(self):
        from physics_spring_chain import solve_chain

        warmup = 3
        result = self.run_preroll(warmup)
        # Each cycle contains the same frame cadence; solving the concatenated
        # roots in one call independently establishes that state was retained.
        all_roots = np.tile(self.roots, (warmup + 1, 1))
        samples = solve_chain(all_roots, self.rest, **{
            key: self.options[key] for key in
            ('fps', 'substeps', 'stiffness', 'drag', 'damping', 'max_angle_rad', 'gravity')
        })
        count = len(self.roots)
        np.testing.assert_array_equal(result.previous_positions, samples[-2 * count:-count])
        np.testing.assert_array_equal(result.final_positions, samples[-count:])
        raw = np.max(np.linalg.norm(result.final_positions[-1] - result.final_positions[0], axis=1))
        self.assertAlmostEqual(result.raw_seam_error, raw)
        self.assertAlmostEqual(result.blended_seam_error, result.blend_result.position_error)

    def test_warm_start_differs_from_cold_and_repeatable(self):
        warm = self.run_preroll(3)
        cold = self.run_preroll(0)
        self.assertFalse(np.array_equal(warm.final_positions, cold.final_positions))
        again = self.run_preroll(3)
        np.testing.assert_array_equal(warm.final_positions, again.final_positions)
        np.testing.assert_array_equal(warm.blend_result.positions, again.blend_result.positions)
        self.assertEqual(warm.raw_seam_error, again.raw_seam_error)
        self.assertEqual(warm.blended_seam_error, again.blended_seam_error)

    def test_failed_threshold_is_returned_as_visible_result(self):
        result = self.run_preroll(2, position_threshold=0.)
        self.assertGreater(result.raw_seam_error, 0.)
        self.assertGreater(result.blended_seam_error, 0.)
        self.assertFalse(result.passed)
        self.assertFalse(result.blend_result.passed)

    def test_invalid_window_and_work_limits(self):
        for window in (0, 1, len(self.roots), len(self.roots) + 1, True):
            with self.subTest(window=window), self.assertRaises(ValueError):
                self.run_preroll(1, blend_window_frames=window)
        # The period itself is bounded and solver segment/substep work remains
        # subject to solve_chain's existing cap.
        too_many_roots = np.zeros((10001, 3))
        with self.assertRaises(ValueError):
            preroll_spring_chain(too_many_roots, self.rest, warmup_cycles=1,
                                 **self.options)
        with self.assertRaises(ValueError):
            self.run_preroll(10000, substeps=128)

        # Stay within the root frame cap while exceeding the spring solver's
        # segment-update work bound through repeated-cycle expansion.
        work_roots = np.array([[0., 0., 0.], [.01, 0., 0.], [0., 0., 0.]])
        work_rest = np.tile([[0., -1., 0.]], (64, 1))
        work_options = self.options | dict(substeps=128, blend_window_frames=2)
        with self.assertRaisesRegex(ValueError, 'integration work limit exceeded'):
            preroll_spring_chain(work_roots, work_rest, warmup_cycles=3332,
                                 **work_options)


if __name__ == '__main__':
    unittest.main()
