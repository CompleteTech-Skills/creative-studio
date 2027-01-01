"""Bounded, explicitly approximate cinematic motion-vector preview."""
import array
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_vector_blur import preview_motion_blur

FPS = {'numerator': 24, 'denominator': 1}


def stamp(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1_000_000}


def buffers(width, height, *, vx=0.0, vy=0.0, frame=4, pixel=None):
    count = width * height
    rgba = [[0.0, 0.0, 0.0, 0.0] for _ in range(count)]
    if pixel is not None:
        rgba[pixel] = [1.0, 0.5, 0.25, 1.0]
    channels = {name: array.array('f', [px[i] for px in rgba])
                for i, name in enumerate(('R', 'G', 'B', 'A'))}
    vector = {'X': array.array('f', [vx] * count), 'Y': array.array('f', [vy] * count)}
    def plane(kind, values):
        return {'kind': kind, 'width': width, 'height': height, 'camera': 'cam',
                'frame': frame, 'view_layer': 'main', 'channels': values}
    return {'beauty': plane('rgba', channels), 'motion': plane('vector', vector)}


def run(data, *, sample_count=4, shutter_width=2, frame=None, start=0, end=10,
        allow_approximation=True, max_work=16_777_216):
    return preview_motion_blur(
        {'beauty': ('rgba', ('R', 'G', 'B', 'A')),
         'motion': ('vector', ('X', 'Y'))}, data,
        frame=stamp(4) if frame is None else frame,
        shot_start=stamp(start), shot_end=stamp(end), fps=FPS,
        sample_count=sample_count, shutter_width=shutter_width,
        allow_approximation=allow_approximation, max_work=max_work)


class VectorBlurTests(unittest.TestCase):
    def test_horizontal_and_vertical_motion_spread_a_patch(self):
        w = h = 9
        center = 4 * w + 4
        horizontal = run(buffers(w, h, vx=1, pixel=center))
        vertical = run(buffers(w, h, vy=1, pixel=center))
        self.assertTrue(horizontal['approximate'])
        self.assertFalse(horizontal['rendered'])
        self.assertGreater(sum(px[3] > 0 for px in horizontal['pixels']), 1)
        self.assertGreater(sum(px[3] > 0 for px in vertical['pixels']), 1)
        self.assertAlmostEqual(sum(px[3] for px in horizontal['pixels']), 1.0)
        self.assertAlmostEqual(sum(px[3] for px in vertical['pixels']), 1.0)

    def test_zero_motion_and_zero_shutter_are_identity(self):
        source = buffers(5, 3, pixel=7)
        expected = tuple(tuple(px) for px in [[0, 0, 0, 0]] * 15)
        expected = list(expected)
        expected[7] = (1.0, 0.5, 0.25, 1.0)
        result = run(source)
        self.assertEqual(result['pixels'], tuple(expected))
        moved = buffers(5, 3, vx=2, pixel=7)
        closed = run(moved, shutter_width=0)
        self.assertEqual(closed['pixels'], tuple(expected))

    def test_transparent_border_stays_premultiplied_and_clipped(self):
        result = run(buffers(7, 1, vx=1, pixel=3))
        self.assertEqual((result['width'], result['height']), (7, 1))
        for r, g, b, a in result['pixels']:
            self.assertGreaterEqual(a, 0)
            self.assertLessEqual(a, 1)
            self.assertGreaterEqual(r, 0)
            self.assertGreaterEqual(g, 0)
            self.assertGreaterEqual(b, 0)
            self.assertLessEqual(r, a + 1e-7)
            self.assertLessEqual(g, a + 1e-7)
            self.assertLessEqual(b, a + 1e-7)
        self.assertEqual(result['pixels'][0], (0, 0, 0, 0))

    def test_rejects_missing_approximation_permission(self):
        with self.assertRaisesRegex(ValueError, 'approx'):
            run(buffers(2, 2, pixel=0), allow_approximation=False)

    def test_rejects_frame_mismatch_and_shutter_crossing_cut(self):
        with self.assertRaises(ValueError):
            run(buffers(2, 2, frame=5, pixel=0))
        with self.assertRaises(ValueError):
            run(buffers(2, 2, pixel=0), frame=stamp(0, 100_000), start=0, end=1,
                shutter_width=1)

    def test_rejects_excessive_work(self):
        with self.assertRaisesRegex(ValueError, 'work|limit|bound|budget'):
            run(buffers(4, 4, pixel=5), max_work=1)


if __name__ == '__main__':
    unittest.main()
