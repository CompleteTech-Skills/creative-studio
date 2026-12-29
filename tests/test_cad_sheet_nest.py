"""Placement contracts for pre-compensated simple polygons."""
import math
import subprocess
import sys
import tracemalloc
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cad_sheet_nest
from cad_sheet_nest import nest, polygons_overlap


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
    def test_lossy_coordinates_are_rejected_before_geometry_checks(self):
        n = 2**53
        distorted = [(n+3, 0), (n+6, 0), (n+6, 1), (n+3, 1)]
        other = [(n, 0), (n+4, 0), (n+4, 1), (n, 1)]
        with self.assertRaisesRegex(ValueError, 'precision'):
            nest([{'id': 'wide', 'polygon': distorted}], 2, 1)
        with self.assertRaisesRegex(ValueError, 'precision'):
            polygons_overlap(other, distorted)
        with self.assertRaisesRegex(ValueError, 'precision'):
            polygons_overlap(rect(1, 1), [(0, 0), (Fraction(1, 3), 0), (0, 1)])
        self.assertFalse(polygons_overlap(other, [(n+4, 0), (n+6, 0),
                                                   (n+6, 1), (n+4, 1)]))

    def test_lossy_sheet_dimensions_and_margin_are_rejected(self):
        n = 2**53
        for width, height, margin in [(n+3, 10, 0), (10, n+3, 0), (n+8, n+8, n+3)]:
            with self.subTest(width=width, height=height, margin=margin):
                with self.assertRaisesRegex(ValueError, 'precision'):
                    nest([], width, height, margin=margin)

    def test_lossy_rotations_are_rejected_before_placement(self):
        parts = [{'id': 'bar', 'polygon': rect(100, 1)}]
        full_turns = 360 * 2**45
        for rotations in ([full_turns + 1], [0, Fraction(1, 3)]):
            with self.subTest(rotations=rotations):
                with self.assertRaisesRegex(ValueError, 'precision'):
                    nest(parts, 100, 1, rotations=rotations)
        result = nest(parts, 100, 1, rotations=[full_turns])
        self.assertEqual(result['placements'][0]['rotation'], full_turns)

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

    def test_strip_across_internal_diagonal(self):
        square = [(1, 0), (1, 1), (0, 1), (0, 0)]
        t = 1.2e-9
        strip = [(0, t), (t, 0), (1, 1-t), (1-t, 1)]
        self.assertTrue(polygons_overlap(square, strip))
        result = nest([{'id': 'square', 'polygon': square},
                       {'id': 'strip', 'polygon': strip}], 1, 1)
        self.assertEqual(result['sheets_used'], 2)

    def test_contact_and_narrow_intersections(self):
        self.assertFalse(polygons_overlap([(0, 0), (1, 0), (1, 1)],
                                          [(0, 0), (1, 1), (0, 1)]))
        self.assertTrue(polygons_overlap(rect(1, 1),
                                         [(1-1e-12, 0), (2, 0), (2, 1), (1-1e-12, 1)]))

    def test_nearly_collinear_intersection(self):
        # The penetrating vertex has determinant one, lost in float products.
        n = 2**30
        a = [(0, 0), (n, n+1), (0, n)]
        b = [(n-1, n), (n-1, 0), (2*n, 0)]
        self.assertTrue(polygons_overlap(a, b))

    def test_shallow_corner_overlap_and_replay(self):
        bump = [(0, 0), (2, 0), (2, 1), (1, 1.0000000005), (0, 1)]
        above = [(x, y+1) for x, y in rect(2, 1)]
        with self.subTest('overlap'):
            self.assertTrue(polygons_overlap(bump, above))
        parts = [{'id': 'bump', 'polygon': bump}, {'id': 'bar', 'polygon': rect(2, 1)}]
        result = nest(parts, 2, 2)
        for part, placement in zip(parts, result['placements']):
            dx, dy = placement['translation']
            self.assertEqual(placement['polygon'],
                             [(x+dx, y+dy) for x, y in part['polygon']])
        self.assertEqual(result['sheets_used'], 2)

    def test_small_sheet_bounds(self):
        square = rect(2e-9, 2e-9)
        parts = [{'id': name, 'polygon': square} for name in ('a', 'b')]
        with self.subTest('oversized'), self.assertRaisesRegex(ValueError, 'does not fit'):
            nest(parts[:1], 1.25e-9, 1.25e-9)
        with self.subTest('occupied'):
            self.assertEqual(nest(parts, 3.5e-9, 2e-9)['sheets_used'], 2)
        with self.subTest('margin'):
            # The rounded top coordinate plus the exact margin exceeds 3e-9.
            with self.assertRaises(ValueError):
                nest(parts, 4.5e-9, 3e-9, margin=5e-10)
            result = nest(parts, 4.5e-9, math.nextafter(3e-9, math.inf), margin=5e-10)
            self.assertEqual(result['sheets_used'], 2)

    def test_collinear_midpoint_replay(self):
        margin = 2**53
        side = 2*margin + 8
        lower = [(0, 0), (6, 0), (6, 2)]
        upper = [(0, 0), (3, 1), (6, 2), (0, 4)]
        parts = [{'id': 'lower', 'polygon': lower},
                 {'id': 'upper', 'polygon': [upper[0], *upper[2:]]}]
        result = nest(parts, side, side, margin=margin)
        self.assertEqual(result['sheets_used'], 1)
        replay = []
        for ring, placement in zip((lower, upper), result['placements']):
            dx, dy = placement['translation']
            replay.append([(x+dx, y+dy) for x, y in ring])
        self.assertTrue(polygons_overlap(*replay))
        parts[1]['polygon'] = upper
        with self.assertRaisesRegex(ValueError, 'representable'):
            nest(parts, side, side, margin=margin)
        # A midpoint that stays on the diagonal still permits contact.
        self.assertEqual(nest(parts, 8, 8)['sheets_used'], 1)

    def test_rotated_rectangle_with_midpoint(self):
        ring = [(0, 0), (1, 0), (2, 0), (2, 1), (0, 1)]
        result = nest([{'id': 'bar', 'polygon': ring}], 10, 10, rotations=[45])
        placement = result['placements'][0]
        self.assertEqual(placement['rotation'], 45)
        self.assertEqual(result['material_utilization_pct'], 2)
        c, s = math.cos(math.pi/4), math.sin(math.pi/4)
        dx, dy = placement['translation']
        self.assertEqual(placement['polygon'],
                         [(x*c-y*s+dx, x*s+y*c+dy) for x, y in ring])

    def test_flipped_ear_at_margin(self):
        # Translation turns the shallow convex corner into a concave one.
        ring = [(0.1, 0.3), (1, 3), (1, 4), (0, 4), (0, 0)]
        for start in (0, 1):
            with self.subTest(start=start):
                points = ring[start:] + ring[:start]
                result = nest([{'id': 'upper', 'polygon': points}], 10, 12, margin=4)
                placement = result['placements'][0]
                self.assertEqual(placement['translation'], (4, 4))
                self.assertEqual(placement['polygon'], [(x+4, y+4) for x, y in points])

    def test_flipped_ear_contact_in_both_orders(self):
        # The two parts share the bent edge. The old diagonal would cut
        # through the lower part after translation.
        upper = {'id': 'upper', 'polygon': [(0.1, 0.3), (1, 3), (1, 4), (0, 4), (0, 0)]}
        lower = {'id': 'lower', 'polygon': [(0, 0), (1, 0), (1, 3), (0.1, 0.3)]}
        for parts in ([upper, lower], [lower, upper]):
            with self.subTest(first=parts[0]['id']):
                result = nest(parts, 9, 12, margin=4)
                self.assertEqual(result['sheets_used'], 1)
                a, b = result['placements']
                self.assertEqual((a['translation'], b['translation']), ((4, 4), (4, 4)))
                self.assertFalse(polygons_overlap(a['polygon'], b['polygon']))

    def test_flattened_ear_at_margin(self):
        ring = [(0.1, math.nextafter(0.1, 0)), (1, 1), (1, 2), (0, 2), (0, 0)]
        result = nest([{'id': 'upper', 'polygon': ring}], 9, 10, margin=4)
        self.assertEqual(result['placements'][0]['polygon'], [(5, 5), (5, 6), (4, 6), (4, 4)])

    def test_midpoint_drift_below_edge_tolerance(self):
        margin = 2**20
        # The endpoint survives translation, but the midpoint loses half an ulp.
        rise = 1 + math.ulp(margin)
        ring = [(0, 0), (1.5, rise/2), (3, rise), (0, 4)]
        upper = {'id': 'upper', 'polygon': ring}
        lower = {'id': 'lower', 'polygon': [(0, 0), (3, 0), (3, rise)]}
        self.assertFalse(polygons_overlap(ring, lower['polygon']))
        for parts in ([upper, lower], [lower, upper]):
            with self.subTest(first=parts[0]['id']):
                result = nest(parts, 2*margin + 3, 2*margin + 4, margin=margin)
                self.assertEqual(result['sheets_used'], 2)
                placed = {p['id']: p['polygon'] for p in result['placements']}
                self.assertEqual(placed['upper'], [(x+margin, y+margin) for x, y in ring])
                self.assertTrue(polygons_overlap(placed['upper'], placed['lower']))

    def test_midpoint_drift_changes_area(self):
        margin = 2**20
        side = 2*margin + 8
        rise = 0.125 + math.ulp(margin)
        # The same displacement is too large relative to this thin triangle's area.
        ring = [(0, 0), (1.5, rise/2), (3, rise), (0, 0.0625)]
        with self.assertRaisesRegex(ValueError, 'representable'):
            nest([{'id': 'upper', 'polygon': ring}], side, side, margin=margin)

    def test_no_extra_material_at_large_sheet_edges(self):
        for width, height in ((2**53, 2), (2, 2**53)):
            with self.subTest(width=width):
                parts = [{'id': 'full', 'polygon': rect(width, height)},
                         {'id': 'extra', 'polygon': rect(2, 2)}]
                result = nest(parts, width, height)
                self.assertEqual(result['sheets_used'], 2)

    def test_bounds_at_large_margin(self):
        margin = 2**53
        side = 2*margin + 4
        parts = [{'id': 'full', 'polygon': rect(4, 4)},
                 {'id': 'extra', 'polygon': rect(2, 2)}]
        self.assertEqual(nest(parts, side, side, margin=margin)['sheets_used'], 2)

    def test_thin_triangle_determinant(self):
        n = 2**30
        triangle = [(0, 0), (n, n+1), (n-10, n-9)]
        result = nest([{'id': 'thin', 'polygon': triangle}], n+1, n+1)
        self.assertEqual(result['placements'][0]['polygon'], triangle)
        self.assertEqual(result['material_utilization_pct'], 500 / (n+1)**2)

    def test_area_preserving_shear(self):
        for margin, leg in ((2**53, 4), (2**20, 4 * 2**-32)):
            side = 2*margin + 8
            # Half an ulp rounds away at the margin without changing the area.
            triangle = [(0, 0), (leg, 0), (math.ulp(margin)/2, leg)]
            with self.subTest(margin=margin), self.assertRaisesRegex(ValueError, 'representable'):
                nest([{'id': 'triangle', 'polygon': triangle}], side, side, margin=margin)

    def test_large_utilization(self):
        w, h = 2**512, 2**511
        result = nest([{"id": "full", "polygon": rect(w, h)}], w, h)
        self.assertEqual(result["material_utilization_pct"], 100)
        for exponent, count, width_factor in [(509, 1, 1), (511, 4, 1), (511, 1, 4), (512, 1, 1)]:
            with self.subTest(exponent=exponent, count=count, width_factor=width_factor):
                side = 2**exponent
                parts = [{'id': str(i), 'polygon': rect(side, side)} for i in range(count)]
                result = nest(parts, width_factor*side, side)
                self.assertEqual(result['material_utilization_pct'], 100 / width_factor)

    def test_small_polygon_overlap(self):
        self.assertTrue(polygons_overlap(rect(.00002, .0001), rect(.00004, .00004)))

    def test_tiny_scaled_polygons(self):
        for side in (5e-10, 1e-200):
            with self.subTest(side=side):
                square = rect(side, side)
                clockwise = list(reversed(square))
                overlap = [(x + side/2, y) for x, y in square]
                touching = [(x + side, y) for x, y in square]
                self.assertTrue(polygons_overlap(clockwise, overlap))
                self.assertFalse(polygons_overlap(square, touching))
                result = nest([{'id': 'tiny', 'polygon': clockwise}], 2*side, 2*side)
                self.assertEqual(result['sheets_used'], 1)
                self.assertEqual(result['material_utilization_pct'], 25)

        with self.assertRaisesRegex(ValueError, 'zero area'):
            polygons_overlap([(0, 0), (1e-200, 0), (2e-200, 0)], rect(1, 1))

    def test_small_polygon_placement(self):
        a, b = rect(.00002, .0001), rect(.00004, .00004)
        result = nest([{'id': 'a', 'polygon': a}, {'id': 'b', 'polygon': b}], 1, 1)
        placed = result['placements']
        self.assertTrue(placed[0]['sheet'] != placed[1]['sheet'] or
                        min(x for x, _ in placed[1]['polygon']) >= .00002 - 1e-12 or
                        min(y for _, y in placed[1]['polygon']) >= .0001 - 1e-12)

    def test_translated_area_and_fit(self):
        n = 100000000
        square = [(n+x, n+y) for x, y in rect(1, 1)]
        result = nest([{'id': 'square', 'polygon': square}], 1, 1)
        self.assertEqual(result['sheets_used'], 1)
        self.assertAlmostEqual(result['material_utilization_pct'], 100)
        self.assertEqual(result['placements'][0]['polygon'], rect(1, 1))

    def test_small_corners_and_area_survive(self):
        poly = [(0, 0), (.00002, 0), (.00002, .00002),
                (.0001, .0001), (0, .0001)]
        result = nest([{'id': 'corner', 'polygon': poly}], .0001, .0001)
        self.assertEqual(result['placements'][0]['polygon'], poly)
        self.assertAlmostEqual(result['material_utilization_pct'], 52)
        self.assertTrue(polygons_overlap(poly, [(.000015, .000002),
                                                (.000019, .000002),
                                                (.000019, .000006),
                                                (.000015, .000006)]))

    def test_translated_margin_and_exhausted_search(self):
        n = 100000000
        square = [(n+x, n+y) for x, y in rect(1, 1)]
        placement = nest([{'id': 'square', 'polygon': square}], 2, 2,
                         margin=.1)['placements'][0]
        for x, y in placement['polygon']:
            self.assertGreaterEqual(x, .1 - 1e-9)
            self.assertLessEqual(x, 1.9 + 1e-9)
            self.assertGreaterEqual(y, .1 - 1e-9)
            self.assertLessEqual(y, 1.9 + 1e-9)
        with patch('cad_sheet_nest._candidate_stream', return_value=iter(())):
            with self.assertRaisesRegex(ValueError, 'placement'):
                nest([{'id': 'square', 'polygon': square}], 2, 2)

    def test_tiny_negative_rotation(self):
        angle = -1e-20
        bar = rect(1e16, 1)
        placement = nest([{'id': 'bar', 'polygon': bar}], 2e16, 2,
                         rotations=[angle])['placements'][0]
        self.assertEqual(placement['rotation'], angle)
        radians = math.radians(angle)
        c, s = math.cos(radians), math.sin(radians)
        dx, dy = placement['translation']
        self.assertEqual(dy, -1e16*s)
        self.assertEqual(placement['polygon'],
                         [(x*c-y*s+dx, x*s+y*c+dy) for x, y in bar])

    def test_small_rotation_transform_replays(self):
        n = 100000000
        square = [(n+x, n+y) for x, y in rect(1, 1)]
        for angle in (1e-8, 90 + 1e-8, 180 + 1e-8, 270 + 1e-8):
            with self.subTest(angle=angle):
                placement = nest([{'id': 'square', 'polygon': square}], 2, 2,
                                 rotations=[angle])['placements'][0]
                radians = math.radians(angle)
                c, s = math.cos(radians), math.sin(radians)
                dx, dy = placement['translation']
                replay = [(x*c-y*s+dx, x*s+y*c+dy) for x, y in square]
                self.assertEqual(placement['polygon'], replay)

    def test_unrepresentable_translation(self):
        margin = 2**28
        side = 2*margin + 2
        for leg in (2**-26, 3*2**-26):
            triangle = [(0, 0), (leg, 0), (0, leg)]
            with self.subTest(leg=leg), self.assertRaisesRegex(ValueError, 'representable'):
                nest([{'id': name, 'polygon': triangle} for name in ('a', 'b')],
                     side, side, margin=margin)

    def test_skip_collapsed_candidate(self):
        leg = 2**-26
        parts = [{'id': 'bar', 'polygon': rect(2**28, 1)},
                 {'id': 'tiny', 'polygon': [(0, 0), (leg, 0), (0, leg)]}]
        result = nest(parts, 2**28 + 1, 2)
        self.assertEqual(result['sheets_used'], 1)
        self.assertEqual(result['placements'][1]['translation'], (0, 1))

    def test_crowded_sheet_search_is_bounded(self):
        def curved(size, radius, start):
            return ([(0, 0), (size, 0)] +
                    [(size-radius*t*t, start+radius*t) for t in (i/128 for i in range(129))] +
                    [(0, size)])

        parts = [{'id': 'large', 'polygon': curved(80, 10, 70)},
                 {'id': 'small', 'polygon': curved(20, 9, 10)}]
        attempts = 0

        def bounded_overlap(*args):
            nonlocal attempts
            attempts += 1
            self.assertLessEqual(attempts, 128)
            return original_overlap(*args)

        original_overlap = cad_sheet_nest._overlap
        with patch('cad_sheet_nest._overlap', bounded_overlap), patch(
                'cad_sheet_nest._triangles', wraps=cad_sheet_nest._triangles) as clip:
            result = nest(parts, 90, 90)
        self.assertEqual(result['sheets_used'], 2)
        self.assertLessEqual(clip.call_count, 2)

    def test_candidates_use_bounded_memory(self):
        large = [(100*i, 10000*i*i) for i in range(24)]
        small = [(i, i*i) for i in range(24)]
        tracemalloc.start()
        try:
            with patch('cad_sheet_nest._overlap', return_value=False):
                nest([{'id': 'large', 'polygon': large},
                      {'id': 'small', 'polygon': small}], 10000, 100000000,
                     rotations=[0, 180])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 8 * 1024 * 1024)

    def test_offset_prefix_matches_exhaustive_order(self):
        occupied = [([(11, 5), (9, 3), (6, 8)], []),
                    ([(4, 4), (2, 3), (9, 8)], [])]
        rotated = [(-2, 1), (2, 1), (2, 4)]
        bounds = (-2, 1, 2, 4)
        for axis in (0, 1):
            shifts = {1 - bounds[axis]}
            shifts.update(p[axis] - q[axis] for ring, _ in occupied
                          for p in ring for q in rotated)
            feasible = sorted(d for d in shifts if d + bounds[axis] >= 1
                              and d + bounds[axis+2] <= 10)
            for limit in (1, 3, 20):
                self.assertEqual(cad_sheet_nest._offsets(
                    occupied, rotated, axis, bounds, 1, 10, limit), feasible[:limit])

    def test_many_rotations_on_occupied_sheet_use_bounded_memory(self):
        parts = []
        for slope in range(1, 4):
            fan = [(0, 0)]
            for k in range(63):
                x = 1000000 + 300000*slope + 1000*k
                fan.append((x, slope*x + k*k))
            parts.append({'id': str(slope), 'polygon': fan})
        parts.append({'id': 'small', 'polygon': [(k, k*k) for k in range(64)]})
        tracemalloc.start()
        try:
            result = nest(parts, 1e9, 1e9, rotations=range(16))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual([p['sheet'] for p in result['placements'][:3]], [0, 0, 0])
        self.assertLess(peak, 8 * 1024 * 1024)

    def test_import_without_repository_root(self):
        tests = str(Path(__file__).resolve().parent)
        code = "import sys; sys.path.insert(0, sys.argv[1]); import test_cad_sheet_nest"
        subprocess.run([sys.executable, '-I', '-c', code, tests], check=True)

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
