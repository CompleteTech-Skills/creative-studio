"""Offline, source-space attachment suggestions never alter input evidence."""
import copy
from pathlib import Path
import sys
import unittest

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_pivots import suggest_pivot, MAX_PIVOT_PIXELS


def component(name, parent=None, pivot=None):
    return {'id': name, 'category': name, 'parent_id': parent, 'pivot': pivot}


def mask(size, rectangles):
    image = Image.new('L', size)
    draw = ImageDraw.Draw(image)
    for rectangle in rectangles:
        draw.rectangle(rectangle, fill=255)
    return image


class PivotTests(unittest.TestCase):
    def setUp(self):
        self.parent = component('body')
        self.child = component('tail', 'body')

    def test_curved_tail_contact_and_inputs_unchanged(self):
        body = mask((30, 24), [(2, 3, 8, 12)])
        tail = mask((30, 24), [(9, 9, 13, 10), (13, 9, 14, 20), (14, 19, 27, 20)])
        snapshots = body.tobytes(), tail.tobytes(), copy.deepcopy((self.parent, self.child))
        result = suggest_pivot(self.parent, self.child, body, tail)
        self.assertEqual(result['status'], 'suggested')
        self.assertEqual(result['point'], [9, 9])
        self.assertEqual(result['evidence']['kind'], 'contact')
        self.assertNotEqual(result['point'], [18, 14])
        self.assertEqual((body.tobytes(), tail.tobytes(), (self.parent, self.child)), snapshots)

    def test_mirrored_wings_and_overlap(self):
        body = mask((21, 15), [(8, 4, 12, 10)])
        wing = mask((21, 15), [(2, 5, 8, 9)])
        left = suggest_pivot(self.parent, component('wing', 'body'), body, wing)
        right = suggest_pivot(self.parent, component('wing', 'body'), ImageOps.mirror(body), ImageOps.mirror(wing))
        self.assertEqual(left['evidence']['kind'], 'overlap')
        self.assertEqual(left['point'], [8, 7])
        self.assertEqual(right['point'], [20 - left['point'][0], left['point'][1]])

    def test_disconnected_contacts_and_gap_are_uncertain(self):
        body = mask((20, 15), [(5, 2, 10, 12)])
        accessory = mask((20, 15), [(11, 3, 13, 4), (11, 10, 13, 11)])
        result = suggest_pivot(self.parent, component('accessory', 'body'), body, accessory)
        self.assertEqual(result['status'], 'uncertain')
        self.assertIsNone(result['point'])
        self.assertEqual(result['evidence']['regions'], 2)
        result = suggest_pivot(self.parent, self.child, body, mask((20, 15), [(12, 4, 14, 8)]))
        self.assertEqual(result['status'], 'uncertain')
        self.assertEqual(result['evidence']['regions'], 0)
        self.assertIsNone(result['point'])

    def test_manual_pivot_is_preserved(self):
        self.child['pivot'] = [4, 5]
        result = suggest_pivot(self.parent, self.child, mask((10, 10), []), mask((10, 10), []))
        self.assertEqual(result['status'], 'existing')
        self.assertEqual(result['point'], [4, 5])
        self.assertEqual(self.child['pivot'], [4, 5])
        result['point'][0] = 0
        self.assertEqual(self.child['pivot'], [4, 5])

    def test_invalid_masks_relationships_and_bounds(self):
        good = mask((10, 10), [(1, 1, 2, 2)])
        for bad in (Image.new('RGB', (10, 10)), Image.new('L', (9, 10)), Image.new('L', (10, 10), 2)):
            with self.subTest(bad=bad.mode), self.assertRaises(ValueError):
                suggest_pivot(self.parent, self.child, good, bad)
        with self.assertRaises(ValueError):
            suggest_pivot(self.parent, component('tail', 'other'), good, good)
        with self.assertRaises(ValueError):
            suggest_pivot(self.parent, self.child, Image.new('1', (MAX_PIVOT_PIXELS + 1, 1)), Image.new('1', (MAX_PIVOT_PIXELS + 1, 1)))
        with self.assertRaises(ValueError):
            suggest_pivot(component('unassigned'), component('tail', 'unassigned'), good, good)


if __name__ == '__main__':
    unittest.main()
