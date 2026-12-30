"""Nominal-contour kerf compensation contracts."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cad_sheet_nest
from cad_sheet_nest import nest_kerf, polygons_overlap


def rect(x, y, width, height):
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


def bounds(ring):
    return (min(x for x, _ in ring), min(y for _, y in ring),
            max(x for x, _ in ring), max(y for _, y in ring))


class KerfNestingTests(unittest.TestCase):
    def test_rectangle_outer_and_hole_compensation_is_analytical(self):
        result = nest_kerf(
            [{'id': 'plate', 'outer': rect(0, 0, 10, 8),
              'holes': [rect(2, 2, 4, 3)]}],
            20, 20, kerf=0.4)
        self.assertAlmostEqual(result['material_utilization_pct'], 17.0)
        placement = result['placements'][0]
        ox1, oy1, ox2, oy2 = bounds(placement['polygon'])
        hx1, hy1, hx2, hy2 = bounds(placement['holes'][0])
        self.assertAlmostEqual(ox2 - ox1, 10.4)
        self.assertAlmostEqual(oy2 - oy1, 8.4)
        self.assertAlmostEqual(hx2 - hx1, 3.6)
        self.assertAlmostEqual(hy2 - hy1, 2.6)

    def test_concave_cut_uses_offset_intersections(self):
        l_shape = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)]
        placement = nest_kerf([{'id': 'L', 'outer': l_shape, 'holes': []}],
                             10, 10, kerf=1)['placements'][0]
        # A 0.5 mm miter offset extends the arms and moves the re-entrant
        # corner to the intersection of the two independently offset runs.
        expected = {(-0.5, -0.5), (4.5, -0.5), (4.5, 1.5),
                    (1.5, 1.5), (1.5, 4.5), (-0.5, 4.5)}
        dx, dy = placement['translation']
        self.assertEqual({(x - dx, y - dy) for x, y in placement['polygon']}, expected)

    def test_sharp_bevel_keeps_previous_edge_end_and_contains_nominal_ring(self):
        triangle = [(0, 0), (10, 0), (10, 1)]
        offset = cad_sheet_nest._offset_ring(triangle, 0.5)
        self.assertEqual(len(offset), 4)
        self.assertAlmostEqual(offset[0][0], -0.049751859510498875)
        self.assertAlmostEqual(offset[0][1], 0.4975185951049945)
        self.assertEqual(offset[1], (0.0, -0.5))
        self.assertEqual(offset[2], (10.5, -0.5))
        self.assertAlmostEqual(offset[3][0], 10.5)
        self.assertAlmostEqual(offset[3][1], 1.5524937810560445)

        spike = [(0, 0), (10, 0), (10, 10), (5.5, 10),
                 (5, 20), (4.5, 10), (0, 10)]
        for nominal in (triangle, spike):
            placement = nest_kerf([{'id': 'sharp', 'outer': nominal}],
                                  30, 30, kerf=1)['placements'][0]
            dx, dy = placement['translation']
            compensated = [(x - dx, y - dy) for x, y in placement['polygon']]
            self.assertTrue(all(cad_sheet_nest._point_in_ring(point, compensated)
                                for point in nominal))

    def test_deep_reflex_notch_keeps_intersection_instead_of_bevel(self):
        notch = [(0, 0), (10, 0), (10, 10), (6, 10),
                 (5, 2), (4, 10), (0, 10)]
        placement = nest_kerf([{'id': 'notched', 'outer': notch}],
                              20, 20, kerf=1)['placements'][0]
        dx, dy = placement['translation']
        compensated = [(x - dx, y - dy) for x, y in placement['polygon']]
        self.assertTrue(any(math.isclose(x, 5.0, abs_tol=1e-9)
                            and math.isclose(y, 6.031128874149275, abs_tol=1e-9)
                            for x, y in compensated))
        self.assertTrue(all(cad_sheet_nest._point_in_ring(point, compensated)
                            for point in notch))

    def test_reversed_outer_and_hole_winding_gives_same_compensation(self):
        outer = rect(0, 0, 10, 8)
        hole = rect(2, 2, 4, 3)
        normal = nest_kerf([{'id': 'part', 'outer': outer, 'holes': [hole]}],
                          20, 20, kerf=0.4)['placements'][0]
        reversed_rings = nest_kerf(
            [{'id': 'part', 'outer': list(reversed(outer)),
              'holes': [list(reversed(hole))]}], 20, 20, kerf=0.4)['placements'][0]
        self.assertEqual(normal['polygon'], reversed_rings['polygon'])
        self.assertEqual(normal['holes'], reversed_rings['holes'])

    def test_zero_kerf_preserves_nominal_rings(self):
        outer = [(1, 1), (7, 1), (7, 5), (1, 5)]
        hole = [(3, 2), (5, 2), (5, 4), (3, 4)]
        placement = nest_kerf([{'id': 'part', 'outer': outer, 'holes': [hole]}],
                             12, 10, kerf=0)['placements'][0]
        dx, dy = placement['translation']
        self.assertEqual(placement['polygon'], [(x + dx, y + dy) for x, y in outer])
        self.assertEqual(placement['holes'], [[(x + dx, y + dy) for x, y in hole]])

    def test_narrow_slot_reports_collapsed_hole_and_part_id(self):
        part = {'id': 'slot-part', 'outer': rect(0, 0, 8, 4),
                'holes': [rect(2, 1, 0.3, 2)]}
        with self.assertRaisesRegex(ValueError, 'slot-part'):
            nest_kerf([part], 20, 20, kerf=0.4)

    def test_multi_sheet_margin_and_rotated_pairwise_clearance(self):
        parts = [
            {'id': 'wide', 'outer': rect(0, 0, 5, 2), 'holes': []},
            {'id': 'tall', 'outer': rect(0, 0, 2, 5), 'holes': []},
            {'id': 'square', 'outer': rect(0, 0, 3, 3), 'holes': []},
        ]
        result = nest_kerf(parts, 7, 7, kerf=0.2, rotations=[0, 90], margin=0.5)
        self.assertGreater(result['sheets_used'], 1)
        self.assertEqual(len(result['placements']), len(parts))
        for placement in result['placements']:
            x1, y1, x2, y2 = bounds(placement['polygon'])
            self.assertGreaterEqual(x1, 0.5)
            self.assertGreaterEqual(y1, 0.5)
            self.assertLessEqual(x2, 6.5)
            self.assertLessEqual(y2, 6.5)
        for i, a in enumerate(result['placements']):
            for b in result['placements'][i + 1:]:
                if a['sheet'] == b['sheet']:
                    self.assertFalse(polygons_overlap(a['polygon'], b['polygon']))

    def test_every_hole_replays_same_rotation_and_translation(self):
        outer = rect(0, 0, 4, 2)
        holes = [rect(0.5, 0.5, 0.5, 0.5), rect(2.5, 0.5, 0.5, 0.5)]
        placement = nest_kerf([{'id': 'bar', 'outer': outer, 'holes': holes}],
                             3, 6, kerf=0, rotations=[90])['placements'][0]
        self.assertEqual(placement['rotation'], 90)
        self.assertEqual(len(placement['holes']), 2)
        for original, carried in zip(holes, placement['holes']):
            # The nesting contract rotates around the input origin before
            # applying the placement translation.
            dx, dy = placement['translation']
            expected = [(-y + dx, x + dy) for x, y in original]
            self.assertEqual(carried, expected)

    def test_repeated_runs_are_deterministic(self):
        parts = [
            {'id': 'one', 'outer': rect(0, 0, 4, 2), 'holes': [rect(1, 0.5, 1, 0.5)]},
            {'id': 'two', 'outer': rect(0, 0, 3, 2), 'holes': []},
        ]
        args = (parts, 6, 6)
        options = {'kerf': 0.25, 'rotations': [0, 90], 'margin': 0.25}
        self.assertEqual(nest_kerf(*args, **options), nest_kerf(*args, **options))

    def test_invalid_hole_topology_names_owning_part(self):
        crossing = rect(7, 7, 2, 2)
        with self.assertRaisesRegex(ValueError, 'part-A'):
            nest_kerf([{'id': 'part-A', 'outer': rect(0, 0, 5, 5),
                        'holes': [crossing]}], 20, 20, kerf=0.2)

    def test_simple_and_separate_rings_are_required(self):
        bow_tie = [(0, 0), (4, 4), (0, 4), (4, 0)]
        with self.assertRaisesRegex(ValueError, 'part-B'):
            nest_kerf([{'id': 'part-B', 'outer': bow_tie, 'holes': []}],
                      20, 20, kerf=0)
        with self.assertRaisesRegex(ValueError, 'part-B'):
            nest_kerf([{'id': 'part-B', 'outer': rect(0, 0, 8, 5),
                        'holes': [rect(1, 1, 2, 2), rect(3, 1, 2, 2)]}],
                      20, 20, kerf=0)


if __name__ == '__main__':
    unittest.main()
