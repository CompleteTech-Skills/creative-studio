"""Synthetic numerical checks only; these are not render evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_focus_metrics import measure_rack_focus


def inputs(scales=(3, 2, 1)):
    h, w = 8, 24
    masks = {name: [[(x // 8 == i) for x in range(w)] for y in range(h)]
             for i, name in enumerate(('near', 'focal', 'far'))}
    frame = [[scales[x // 8] * ((x + y) % 2) for x in range(w)] for y in range(h)]
    return frame, masks


class FocusMetricsTests(unittest.TestCase):
    def test_blur_order_and_reversal(self):
        first, masks = inputs((3, 2, 1))
        second, _ = inputs((1, 2, 3))
        result = measure_rack_focus(first, second, masks)
        self.assertEqual(result['frames'][0]['ranking'], [['near'], ['focal'], ['far']])
        self.assertEqual(result['frames'][1]['ranking'], [['far'], ['focal'], ['near']])
        self.assertTrue(result['ranking_changed'])
        self.assertGreater(result['frames'][0]['regions']['near']['sharpness'],
                           result['frames'][0]['regions']['focal']['sharpness'])
        self.assertFalse(result['backend_verified'])

    def test_known_box_blur_order(self):
        # A periodic checker convolved with a 3x3 box loses 8/9 of its
        # contrast per pass; generate the actual filtered periodic patches.
        patch = [[float((x + y) % 2) for x in range(8)] for y in range(8)]
        def blur(src):
            return [[sum(src[(y + dy) % 8][(x + dx) % 8]
                         for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
                     for x in range(8)] for y in range(8)]
        once = blur(patch)
        twice = blur(once)
        def join(parts):
            return [sum((p[y] for p in parts), []) for y in range(8)]
        _, masks = inputs()
        result = measure_rack_focus(join((patch, once, twice)),
                                    join((twice, once, patch)), masks)
        self.assertEqual(result['frames'][0]['ranking'], [['near'], ['focal'], ['far']])
        self.assertEqual(result['frames'][1]['ranking'], [['far'], ['focal'], ['near']])
        self.assertLess(result['sharpness_changes']['near'], 0)
        self.assertGreater(result['sharpness_changes']['far'], 0)

    def test_flat_ties_and_external_edges(self):
        frame, masks = inputs()
        flat = [[0 for x in row] for row in frame]
        changed = deepcopy(flat)
        for y in range(8):
            changed[y][8] = 1000
        # The edge is outside the near mask and must not contribute to it.
        result = measure_rack_focus(flat, changed, masks)
        self.assertEqual(result['frames'][0]['ranking'], [['near', 'focal', 'far']])
        self.assertEqual(result['frames'][1]['regions']['near']['sharpness'], 0)
        self.assertTrue(result['ranking_changed'])
        self.assertFalse(measure_rack_focus(flat, flat, masks)['ranking_changed'])

    def test_coverage_is_excluded_in_both_frames(self):
        frame, masks = inputs()
        coverage = [[True] * 24 for _ in range(8)]
        coverage[3][3] = False
        result = measure_rack_focus(frame, frame, masks, valid_second=coverage)
        self.assertEqual(result['frames'][0]['regions']['near']['interior_pixels'],
                         result['frames'][1]['regions']['near']['interior_pixels'])
        self.assertLess(result['frames'][0]['regions']['near']['interior_pixels'], 36)

    def test_reject_bad_inputs(self):
        frame, masks = inputs()
        other = deepcopy(frame)
        other[0].pop()
        bad_masks = deepcopy(masks)
        bad_masks['near'][0].pop()
        tiny = deepcopy(masks)
        tiny['near'] = [[x == 1 and y == 1 for x in range(24)] for y in range(8)]
        nan = deepcopy(frame)
        nan[0][0] = float('nan')
        inf = deepcopy(frame)
        inf[0][0] = float('inf')
        for args in [(frame, other, masks), (frame, frame, bad_masks),
                     (frame, frame, tiny), (nan, frame, masks), (frame, inf, masks),
                     (frame, frame, {'near': masks['near']}),
                     (frame, frame, masks, [[True]])]:
            with self.subTest(args=len(args)), self.assertRaises(ValueError):
                measure_rack_focus(*args)


if __name__ == '__main__':
    unittest.main()
