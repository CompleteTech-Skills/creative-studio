"""Placement contracts for pre-compensated simple polygons."""
import unittest

from scripts.cad_sheet_nest import nest, polygons_overlap


def rect(w, h):
    return [(0, 0), (w, 0), (w, h), (0, h)]


def inside(point, polygon):
    # Independent even-odd oracle, used at cell centers for orthogonal fixtures.
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2-x1)*(y-y1)/(y2-y1)+x1:
            hit = not hit
    return hit


class NestTests(unittest.TestCase):
    def assert_grid_clear(self, result, width, height):
        for sheet in range(result['sheets_used']):
            polygons = [p['polygon'] for p in result['placements'] if p['sheet'] == sheet]
            for x in range(width):
                for y in range(height):
                    self.assertLessEqual(sum(inside((x+.5, y+.5), p) for p in polygons), 1)

    def test_concave_repeatability_and_sheets(self):
        parts = [{'id': 'L', 'polygon': [(0,0),(4,0),(4,1),(1,1),(1,4),(0,4)]},
                 {'id': 'square', 'polygon': rect(3,3)},
                 {'id': 'extra', 'polygon': rect(4,4)}]
        result = nest(parts, 4, 4, rotations=[0])
        self.assertEqual(result, nest(parts, 4, 4, rotations=[0]))
        self.assertEqual(result['sheets_used'], 2)
        self.assertEqual({p['id'] for p in result['placements']}, {'L', 'square', 'extra'})
        self.assertEqual(len(result['placements']), 3)
        self.assertAlmostEqual(result['material_utilization_pct'], 100)
        self.assert_grid_clear(result, 4, 4)

    def test_rotation_required(self):
        result = nest([{'id': 'a', 'polygon': rect(3, 2)}], 2, 3, rotations=[0, 90])
        self.assertEqual(result['placements'][0]['rotation'], 90)
        self.assert_grid_clear(result, 2, 3)

    def test_touching_and_containment(self):
        a = rect(2, 2)
        self.assertFalse(polygons_overlap(a, [(2,0),(4,0),(4,2),(2,2)]))
        self.assertTrue(polygons_overlap(rect(5,5), [(1,1),(2,1),(2,2),(1,2)]))
        result = nest([{'id': 'a', 'polygon': a}, {'id': 'b', 'polygon': a}], 4, 2)
        self.assertEqual(result['sheets_used'], 1)
        self.assert_grid_clear(result, 4, 2)

    def test_oversize_margin_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            nest([{'id': 'a', 'polygon': rect(3,3)}], 2, 2)
        result = nest([{'id': 'a', 'polygon': rect(2,2)}], 4, 4, margin=1)
        self.assertEqual(result['placements'][0]['translation'], (1, 1))
        with self.assertRaises(ValueError):
            nest([{'id': 'a', 'polygon': rect(1,1)}]*2, 4, 4)
        with self.assertRaises(ValueError):
            nest([{'id': 'a', 'polygon': [(0,0),(2,2),(0,2),(2,0)]}], 4, 4)
        with self.assertRaises(ValueError):
            nest([], 4, 4, rotations=[])

if __name__ == '__main__':
    unittest.main()
