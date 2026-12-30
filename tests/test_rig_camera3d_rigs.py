"""Offline critically damped Camera3D subject following."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import camera3d_math
import camera3d_rigs as rigs

FPS = {'numerator': 24, 'denominator': 1}


def samples(positions, fps=FPS, times=None):
    if times is None:
        times = [{'frame': i, 'subframe_ticks': 0} for i in range(len(positions))]
    return [dict(time=t, translation=list(p), rotation=[0, 0, 0, 1]) for t, p in zip(times, positions)]


def follow(path, **kwargs):
    return rigs.steadicam_follow(path, FPS, **kwargs)


class SteadicamFollowTests(unittest.TestCase):
    def test_stationary_target_initializes_camera_offset_and_aims_at_target(self):
        target = [2.0, 1.0, -3.0]
        offset = [0.0, 0.0, 5.0]
        result = follow(samples([target] * 6), damping=4.0, camera_offset=offset)
        self.assertEqual(len(result), 6)
        self.assertEqual([s['time'] for s in result], [s['time'] for s in samples([target] * 6)])
        for out in result:
            self.assertEqual(set(out), {'time', 'translation', 'rotation'})
            np.testing.assert_allclose(out['translation'], np.array(target) + offset, atol=1e-9)
            direction = np.array(target) - np.array(out['translation'])
            world = camera3d_math.world_transform(dict(translation=out['translation'], rotation=out['rotation'], scale=[1, 1, 1]))
            np.testing.assert_allclose(world[:3, 2], -direction / np.linalg.norm(direction), atol=1e-7)

    def test_step_response_is_monotone_without_overshoot(self):
        positions = [[0, 0, 0]] * 2 + [[1, 0, 0]] * 40
        result = follow(samples(positions), damping=5.0, camera_offset=[0, 0, 2])
        x = [s['translation'][0] for s in result[1:]]
        self.assertTrue(all(a <= b + 1e-12 for a, b in zip(x, x[1:])))
        self.assertTrue(all(0 <= value <= 1 for value in x))
        self.assertGreater(x[-1], .99)

    def test_alternating_input_jitter_is_smoothed(self):
        positions = [[(-1) ** i * .2, 0, 0] for i in range(40)]
        result = follow(samples(positions), damping=3.0, camera_offset=[0, 0, 3])
        input_span = max(p[0] for p in positions) - min(p[0] for p in positions)
        output_span = max(s['translation'][0] for s in result) - min(s['translation'][0] for s in result)
        self.assertLess(output_span, input_span * .5)

    def test_held_target_has_equal_elapsed_time_at_different_sample_rates(self):
        coarse = samples([[0, 0, 0]] + [[1, 0, 0]] * 24)
        fine_times = [{'frame': i, 'subframe_ticks': 0} for i in range(49)]
        fine = samples([[0, 0, 0]] * 2 + [[1, 0, 0]] * 47,
                       {'numerator': 48, 'denominator': 1}, fine_times)
        # Both paths describe one second, with a step at t=1/24 second.
        a = rigs.steadicam_follow(coarse, FPS, damping=4.0, camera_offset=[0, 0, 2])[-1]
        b = rigs.steadicam_follow(fine, {'numerator': 48, 'denominator': 1}, damping=4.0, camera_offset=[0, 0, 2])[-1]
        self.assertAlmostEqual(a['translation'][0], b['translation'][0], places=8)

    def test_coincident_aim_point_is_defined_and_rigid(self):
        result = follow(samples([[0, 0, 0]] * 3), damping=2.0, camera_offset=[0, 0, 0])
        for sample in result:
            world = camera3d_math.world_transform(dict(translation=sample['translation'], rotation=sample['rotation'], scale=[1, 1, 1]))
            np.testing.assert_allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-8)

    def test_converging_to_coincident_aim_keeps_finite_unit_rotation(self):
        result = rigs.steadicam_follow(
            samples([[0, 0, 0]] * 170), FPS, damping=4.0,
            camera_offset=[0, 0, 0], initial_position=[0, 0, 5])
        for sample in result:
            self.assertTrue(np.isfinite(sample['translation']).all())
            self.assertTrue(np.isfinite(sample['rotation']).all())
            self.assertAlmostEqual(float(np.linalg.norm(sample['rotation'])), 1.0, places=8)

    def test_quaternion_signs_remain_continuous(self):
        positions = [[0, 0, 0], [0, 0, 0], [.2, .1, 0], [-.2, .1, 0], [0, 0, 0]]
        result = follow(samples(positions), damping=3.0, camera_offset=[0, 0, 3])
        dots = [float(np.dot(a['rotation'], b['rotation'])) for a, b in zip(result, result[1:])]
        self.assertTrue(all(value >= -1e-12 for value in dots))

    def test_invalid_parameters_samples_and_overlong_sequences_are_rejected(self):
        path = samples([[0, 0, 0], [1, 0, 0]])
        for value in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(damping=value), self.assertRaises(ValueError):
                follow(path, damping=value)
        bad = samples([[0, 0, 0], [float('nan'), 0, 0]])
        with self.assertRaises(ValueError):
            follow(bad, damping=2)
        with self.assertRaises(ValueError):
            follow(samples([[0, 0, 0]] * (rigs.MAX_SAMPLES + 1)), damping=2)


if __name__ == '__main__':
    unittest.main()
