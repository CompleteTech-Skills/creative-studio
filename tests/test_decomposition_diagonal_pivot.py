"""Tiny mask regressions for geometric pivot suggestions, not anatomy."""
import copy
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_pivots import suggest_pivot


def mask(mode, size, points):
    image = Image.new(mode, size, 0)
    for x, y in points:
        image.putpixel((x, y), 255 if mode == 'L' else 1)
    return image


class DiagonalPivotTests(unittest.TestCase):
    def records(self):
        return ({'id': 'body', 'category': 'body', 'parent_id': None, 'pivot': None},
                {'id': 'tip', 'category': 'tail', 'parent_id': 'body', 'pivot': None})

    def test_diagonal_only_contact_and_modes_preserve_evidence(self):
        for mode in ('L', '1'):
            with self.subTest(mode=mode):
                parent = mask(mode, (5, 5), {(1, 1)})
                child = mask(mode, (5, 5), {(2, 2)})
                records = self.records()
                snapshots = parent.tobytes(), child.tobytes(), copy.deepcopy(records)
                result = suggest_pivot(*records, parent, child)
                self.assertEqual((result['status'], result['point']), ('suggested', [2, 2]))
                self.assertEqual(result['evidence']['kind'], 'contact')
                self.assertEqual(result['evidence']['regions'], 1)
                self.assertEqual(result['evidence']['pixels'], 1)
                self.assertEqual((parent.tobytes(), child.tobytes(), records), snapshots)

    def test_connected_mixed_contact_prefers_asymmetric_overlap_centroid(self):
        parent = mask('L', (6, 5), {(1, 1), (2, 1), (3, 1)})
        child = mask('L', (6, 5), {(2, 1), (3, 1), (4, 2)})
        records = self.records()
        snapshots = parent.tobytes(), child.tobytes(), copy.deepcopy(records)
        result = suggest_pivot(*records, parent, child)
        # Overlap pixels (2, 1) and (3, 1) have centroid (2.5, 1),
        # so the deterministic tie break selects the lower-index pixel (2, 1).
        self.assertEqual((result['status'], result['point']), ('suggested', [2, 1]))
        self.assertEqual(result['evidence']['kind'], 'overlap')
        self.assertEqual(result['evidence']['regions'], 1)
        self.assertEqual(result['evidence']['pixels'], 2)
        self.assertEqual((parent.tobytes(), child.tobytes(), records), snapshots)

    def test_separate_diagonal_islands_and_single_pixel_gap_are_uncertain(self):
        parent = mask('L', (7, 5), {(1, 1), (5, 1)})
        islands = mask('L', (7, 5), {(2, 2), (4, 2)})
        parent_before, child_before = parent.tobytes(), islands.tobytes()
        records = self.records()
        records_before = copy.deepcopy(records)
        result = suggest_pivot(*records, parent, islands)
        self.assertEqual(result['status'], 'uncertain')
        self.assertIsNone(result['point'])
        self.assertEqual(result['evidence']['regions'], 2)
        self.assertEqual((parent.tobytes(), islands.tobytes()), (parent_before, child_before))
        self.assertEqual(records, records_before)
        gap_child = mask('L', (7, 5), {(3, 1)})
        gap_child_before = gap_child.tobytes()
        result = suggest_pivot(*records, parent, gap_child)
        self.assertEqual(result['status'], 'uncertain')
        self.assertIsNone(result['point'])
        self.assertEqual(result['evidence']['regions'], 0)
        self.assertEqual((parent.tobytes(), islands.tobytes(), gap_child.tobytes()),
                         (parent_before, child_before, gap_child_before))
        self.assertEqual(records, records_before)


if __name__ == '__main__':
    unittest.main()
