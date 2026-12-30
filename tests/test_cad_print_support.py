"""Offline tests for indexed Y-up support-site analysis."""
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_print_support import build_support_pillars, select_support_sites
from model3d_topology import _closed_volume_sign, topology_report
from rig_models import Mesh


class SupportSiteTests(unittest.TestCase):
    def test_grid_budget_stops_vertex_generator_immediately(self):
        def vertices(first):
            yield first
            self.fail('requested a vertex after the grid budget was exceeded')

        with self.assertRaisesRegex(ValueError, 'grid'):
            select_support_sites(vertices((Fraction(1, 1 << 20000), 1, 0)), [])

        # Each denominator fits individually, but their common scale does not.
        with patch('cad_print_support._MAX_SCALE_BITS', 6):
            with self.assertRaisesRegex(ValueError, 'grid'):
                select_support_sites(vertices((Fraction(1, 5), Fraction(1, 7), 0)), [])

    def test_grid_budget_shrinks_as_vertices_arrive(self):
        def vertices():
            yield (Fraction(1, 5), 1, 0)
            yield (0, 1, 0)
            self.fail('requested another vertex after the grid budget shrank')

        # The scale fits with one vertex but not two.
        with patch('cad_print_support._MAX_GRID_BITS', 7 * (1024 + 3)):
            with self.assertRaisesRegex(ValueError, 'grid'):
                select_support_sites(vertices(), [])

    def test_grid_budget_counts_all_coordinates_and_radius(self):
        vertices = [(1, 1, 1), (2, 1, 1), (1, 1, 2)]
        faces = [(0, 1, 2)]
        # Ten grid values with room for a six-bit scale. Either denominator
        # fits alone, but the combined scale of 3 * 5 * 7 needs seven bits.
        with patch('cad_print_support._MAX_GRID_BITS', 10 * (1024 + 6), create=True):
            select_support_sites(vertices, faces, pillar_radius=Fraction(1, 5))
            with self.assertRaisesRegex(ValueError, 'grid'):
                select_support_sites(vertices, faces, pillar_radius=Fraction(1, 32))
            vertices[-1] = (Fraction(1, 7), 1, 2)
            select_support_sites(vertices, faces)
            with self.assertRaisesRegex(ValueError, 'grid'):
                select_support_sites(vertices, faces, pillar_radius=Fraction(1, 5))

    def test_grid_scale_limit_on_small_mesh(self):
        vertices = [(1, 1, 1), (2, 1, 1), (1, 1, 2)]
        with self.assertRaisesRegex(ValueError, 'grid'):
            select_support_sites(vertices, [(0, 1, 2)], pillar_radius=1 + Fraction(1, 2**20000))

    def test_angle_precision_limit_near_endpoints(self):
        vertices = [(1, 1, 1), (2, 1, 1), (1, 1, 2)]
        epsilon = Fraction(1, 10**500100)
        for angle in (90 - epsilon, epsilon):
            with self.subTest(near_90=angle > 45), self.assertRaisesRegex(ValueError, 'angle precision'):
                select_support_sites(vertices, [(0, 1, 2)], overhang_deg=angle)

    def test_angle_refinement_limit(self):
        vertices = [(0, 1, 0), (1, 2, 0), (0, 1, 1)]
        with patch('cad_print_support._MAX_SLOPE_DIGITS', 32, create=True):
            with self.assertRaisesRegex(ValueError, 'angle precision'):
                select_support_sites(vertices, [(0, 1, 2)],
                                     overhang_deg=45 + Fraction(1, 10**80))

    def test_thin_face_is_invariant_under_cyclic_rotation(self):
        vertices = [(1, 2, 1), (0, 2, 0), (1e-17, 2, 0)]
        for face in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            with self.subTest(face=face):
                result = select_support_sites(vertices, [face], buildplate_y=0, tip_gap=.25)
                self.assertEqual(result['clusters'], [[0]])
                self.assertEqual(result['sites'][0]['status'], 'clear')

    def test_extreme_face_sizes_preserve_slope_and_winding(self):
        for size in (1e200, 1e-200):
            with self.subTest(size=size):
                vertices = [(0, 0, 0), (size, 0, 0), (0, size / 2, size)]
                for angle, expected in ((26, []), (27, [[0]])):
                    result = select_support_sites(vertices, [(0, 1, 2), (0, 2, 1)],
                                                  overhang_deg=angle)
                    self.assertEqual(result['clusters'], expected)

    def test_tangent_edge_and_one_float_separation(self):
        # The first edge touches the disk at (3, 4), 21/23 along the edge.
        for z, blockers in ((-2, [1]), (math.nextafter(-2, math.inf), [])):
            with self.subTest(z=z):
                vertices = [(-1, 3, -1), (2, 3, -1), (-1, 3, 2),
                            (-81, 1, 67), (11, 1, z), (11, 1, 10)]
                site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                            buildplate_y=0, tip_gap=.25,
                                            pillar_radius=5)['sites'][0]
                self.assertEqual(site['blocking_faces'], blockers)
                self.assertEqual(site['status'], 'obstructed' if blockers else 'clear')
                self.assertEqual(site['clearance'], 1.75 if blockers else 2.75)

    def test_projected_vertex_contact_and_separation(self):
        # A vertical triangle projects to a segment with a repeated endpoint.
        for z, blockers in ((0, [1]), (1e-9, [])):
            with self.subTest(z=z):
                vertices = [(-1, 3, -1), (2, 3, -1), (-1, 3, 2),
                            (5, 1, z), (5, 2, z), (5, 1, 1)]
                site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                            buildplate_y=0, tip_gap=.25,
                                            pillar_radius=5)['sites'][0]
                self.assertEqual(site['blocking_faces'], blockers)

    def test_zero_radius_uses_unrounded_centroid(self):
        # The float 1/3 lies just to the left of the exact centroid.
        x = 1 / 3
        vertices = [(-1, 3, -1), (2, 3, -1), (0, 3, 2),
                    (x, 1, -1), (x, 1, 1), (x, 2, 0)]
        site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                    buildplate_y=0, tip_gap=.25)['sites'][0]
        self.assertEqual(site['blocking_faces'], [])
        self.assertEqual(site['status'], 'clear')
        self.assertGreater(site['position'][0], x)
        self.assertEqual(site['position'], (Fraction(1, 3), 3, 0))

    def test_reported_centroid_keeps_pillar_clear_of_wall(self):
        # The exact Z is just beyond the radius. Rounding it to float
        # would put the edge of the reported pillar on the wall at Z = 0.
        radius = 1 / 3
        vertices = [(-1, 1, -1), (1, 1, -1), (0, 2, 3),
                    (-1, .5, 0), (1, .5, 0), (0, 1, 0)]
        site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                    buildplate_y=0, tip_gap=.5,
                                    pillar_radius=radius)['sites'][0]
        self.assertEqual(site['status'], 'clear')
        self.assertGreater(site['position'][2], radius)
        self.assertEqual(site['position'], (0, Fraction(4, 3), Fraction(1, 3)))

    def test_touching_and_separated_ledges(self):
        for height, expected in ((1.15, 'obstructed'), (1.150001, 'clear')):
            with self.subTest(height=height):
                vertices = [(0, 1.4, 0), (3, 1.4, 0), (0, 1.4, 3),
                            (0, height, 0), (0, height, 3), (3, height, 0)]
                site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                            buildplate_y=0, tip_gap=.25)['sites'][0]
                self.assertEqual(site['position'][1], 1.4)
                self.assertEqual(site['status'], expected)
                if expected == 'obstructed':
                    self.assertEqual(site['blocking_faces'], [1])
                    self.assertEqual(site['clearance'], 0)

    def test_vertex_limit_stops_at_first_excess(self):
        consumed = []
        def vertices():
            for i in range(100):
                consumed.append(i)
                yield (i, 1, 0)
        with self.assertRaisesRegex(ValueError, 'vertex limit'):
            select_support_sites(vertices(), [(0, 1, 2)], buildplate_y=0,
                                 max_vertices=3, max_triangles=1,
                                 max_samples=1, max_checks=1)
        self.assertEqual(consumed, [0, 1, 2, 3])
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                select_support_sites([(0, 1, 0)], [], max_vertices=limit)

    def test_sloped_centroid_height_rounds_obstruction_bound_up(self):
        # The exact tip lies between these two floats; keep the upper one
        # conservatively in the obstruction range.
        lower = 0.9166666666666666
        upper = math.nextafter(lower, math.inf)
        for height, expected in ((upper, 'obstructed'),
                                 (math.nextafter(upper, math.inf), 'clear')):
            with self.subTest(height=height):
                vertices = [(0, 1.2, 0), (3, 1.2, 0), (0, 1.1, 3),
                            (0, height, 0), (0, height, 3), (3, height, 0)]
                site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                            buildplate_y=0, tip_gap=.25)['sites'][0]
                self.assertEqual(site['status'], expected)

    def test_cantilever_cluster_and_buildplate_contact(self):
        vertices = [(0, 2, 0), (2, 2, 0), (2, 2, 2), (0, 2, 2),
                    (0, 0, 0), (1, 0, 0), (0, 0, 1)]
        result = select_support_sites(vertices, [(0, 1, 2), (0, 2, 3), (4, 5, 6)],
                                      overhang_deg=45, tip_gap=0.2, pillar_radius=0.1)
        self.assertEqual(result['clusters'], [[0, 1], [2]])
        self.assertEqual(result['buildplate_faces'], [2])
        self.assertEqual([s['status'] for s in result['sites']], ['clear', 'clear'])
        self.assertAlmostEqual(result['sites'][0]['tip_y'], 1.8)
        self.assertAlmostEqual(result['sites'][0]['clearance'], 1.8)

    def test_isolated_shelves_and_blocked_radius(self):
        vertices = [(0, 3, 0), (3, 3, 0), (0, 3, 3),
                    (10, 4, 0), (13, 4, 0), (10, 4, 3),
                    (1.15, 1, .9), (1.3, 1, .9), (1.15, 1, 1.1)]
        r = select_support_sites(vertices, [(0,1,2), (3,4,5), (6,7,8)],
                                 overhang_deg=45, buildplate_y=0, tip_gap=.2, pillar_radius=.2)
        self.assertEqual(r['clusters'], [[0], [1], [2]])
        self.assertEqual(r['sites'][0]['status'], 'obstructed')
        self.assertEqual(r['sites'][0]['blocking_faces'], [2])
        self.assertEqual(r['sites'][1]['status'], 'clear')
        self.assertAlmostEqual(r['sites'][0]['clearance'], 1.8)

    def test_angle_endpoints_and_shallow_slopes(self):
        for angle, rise, run, expected in (
            (90, 1, 1e-17, [[0]]),
            (90, 1, 0, []),
            (0, 0, 1, []),
            (1e-7, 0, 1, [[0]]),
            (1e-7, 1e-9, 1, [[0]]),
            (1e-7, 2e-9, 1, []),
            (math.ulp(0.0), 0, 1, [[0]]),
        ):
            with self.subTest(angle=angle, rise=rise, run=run):
                vertices = [(0, 0, 0), (1, 0, 0), (0, rise, run)]
                result = select_support_sites(vertices, [(0, 1, 2), (0, 2, 1)],
                                              overhang_deg=angle)
                self.assertEqual(result['clusters'], expected)

    def test_translation_preserves_clearance(self):
        for plate in (0, 1e16):
            for gap, blocked in ((2.75, False), (3.5, False), (3.5, True)):
                with self.subTest(plate=plate, gap=gap, blocked=blocked):
                    y = plate + (6 if blocked else 4)
                    vertices = [(0, y, 0), (3, y, 0), (0, y, 3)]
                    faces = [(0, 1, 2)]
                    if blocked:
                        vertices.extend([(0, plate + 2, 0), (0, plate + 2, 3), (3, plate + 2, 0)])
                        faces.append((3, 4, 5))
                    site = select_support_sites(vertices, faces, buildplate_y=plate,
                                                tip_gap=gap)['sites'][0]
                    self.assertEqual(site['clearance'], 4 - gap)
                    self.assertEqual(site['status'], 'obstructed' if blocked else 'clear')

    def test_clearance_beyond_float_range(self):
        vertices = [(0, 1e308, 0), (3, 1e308, 0), (0, 1e308, 3)]
        site = select_support_sites(vertices, [(0, 1, 2)], buildplate_y=-1e308,
                                    tip_gap=1e307)['sites'][0]
        self.assertEqual(site['clearance'], math.inf)

    def test_blocker_above_exact_tip_clamps_clearance(self):
        vertices = [(0, 1e16 + 4, 0), (3, 1e16 + 4, 0), (0, 1e16 + 4, 3)]
        site = select_support_sites(vertices, [(0, 1, 2)], buildplate_y=1e16,
                                    tip_gap=1.5)['sites'][0]
        self.assertEqual(site['blocking_faces'], [0])
        self.assertEqual(site['clearance'], 0)

    def test_slopes_straddling_angle_cutoffs(self):
        # tan(15) and tan(75) are 2 minus and plus sqrt(3), respectively.
        for angle, lower, upper in (
            (15, 0.2679491924311227, 0.26794919243112275),
            (30, 0.5773502691896257, 0.5773502691896258),
            (60, 1.7320508075688772, 1.7320508075688774),
            (75, 3.732050807568877, 3.7320508075688776),
        ):
            for rise, expected in ((lower, [[0]]), (upper, [])):
                with self.subTest(angle=angle, rise=rise):
                    vertices = [(0, 0, 0), (1, 0, 0), (0, rise, 1)]
                    result = select_support_sites(vertices, [(0, 1, 2)],
                                                  overhang_deg=angle, buildplate_y=-1)
                    self.assertEqual(result['clusters'], expected)

    def test_fractional_angle_just_above_unit_slope(self):
        vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 1)]
        result = select_support_sites(vertices, [(0, 1, 2)],
                                      overhang_deg=45 + Fraction(1, 10**80))
        self.assertEqual(result['clusters'], [[0]])

    def test_plate_and_gap_precision_checked_before_vertices(self):
        def vertices():
            self.fail('requested a vertex before validating plate and gap')
            yield (0, 1, 0)

        for name in ('buildplate_y', 'tip_gap'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                select_support_sites(vertices(), [], **{name: Fraction(1, 1 << 4096)})

    def test_plate_and_gap_exact_at_precision_limit(self):
        vertices = [(0, 2, 0), (1, 2, 0), (0, 2, 1)]
        # The 4096-bit denominator is allowed. Rounding either input to
        # float before subtraction would turn this clearance into contact.
        epsilon = Fraction(1, 1 << 60) + Fraction(1, 1 << 4095)
        for name in ('buildplate_y', 'tip_gap'):
            options = dict(buildplate_y=1, tip_gap=1)
            options[name] -= epsilon
            with self.subTest(name=name):
                site = select_support_sites(vertices, [(0, 1, 2)], **options)['sites'][0]
                self.assertEqual(site['status'], 'clear')
                self.assertEqual(site['clearance'], float(epsilon))

    def test_fractional_plate_and_gap(self):
        vertices = [(0, 1, 0), (1, 1, 0), (0, 1, 1)]
        site = select_support_sites(vertices, [(0, 1, 2)],
                                    buildplate_y=Fraction(1, 3),
                                    tip_gap=Fraction(2, 3))['sites'][0]
        self.assertEqual(site['status'], 'insufficient_clearance')
        self.assertEqual(site['clearance'], 0)

    def test_fraction_integer_types(self):
        try:
            from numpy import int64
        except ImportError:
            integer_types = (int,)
        else:
            integer_types = (int, int64)

        vertices = [(-1, 3, -1), (2, 3, -1), (0, 3, 2)]
        wall = [(0, 1, -1), (0, 1, 1), (0, 2, 0)]
        for integer in integer_types:
            with self.subTest(integer=integer, parameter='tip_gap'):
                # The exact tip is just above 2.5 even though it rounds to 2.5.
                gap = Fraction(integer(2**61), integer(2**62 + 1))
                site = select_support_sites(vertices, [(0, 1, 2)], buildplate_y=2.5,
                                            tip_gap=gap)['sites'][0]
                self.assertEqual(site['tip_y'], 2.5)
                self.assertEqual(site['status'], 'clear')
                self.assertEqual(site['clearance'], 1 / (2**63 + 2))
            with self.subTest(integer=integer, parameter='pillar_radius'):
                radius = Fraction(integer(1), integer(3))
                site = select_support_sites(vertices + wall, [(0, 1, 2), (3, 4, 5)],
                                            buildplate_y=0, tip_gap=1,
                                            pillar_radius=radius)['sites'][0]
                self.assertEqual(site['blocking_faces'], [1])

    def test_fractional_tangent_wall(self):
        radius = Fraction(1, 3)
        for wall, r, expected in ((0, radius, [1]), (0, float(radius), []),
                                  (Fraction(2, 15), Fraction(1, 5), [1])):
            with self.subTest(wall=wall, radius=r):
                vertices = [(-1, 3, -1), (2, 3, -1), (0, 3, 2),
                            (wall, 1, -1), (wall, 1, 1), (wall, 2, 1 / 16)]
                site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                            buildplate_y=0, tip_gap=1,
                                            pillar_radius=r)['sites'][0]
                self.assertEqual(site['blocking_faces'], expected)

    def test_angle_is_strict(self):
        for rise, expected in ((math.nextafter(1, 0), [[0]]), (1, []),
                               (math.nextafter(1, math.inf), [])):
            with self.subTest(rise=rise):
                vertices = [(0, 0, 0), (1, 0, 0), (0, rise, 1)]
                result = select_support_sites(vertices, [(0, 1, 2)])
                self.assertEqual(result['clusters'], expected)
                self.assertEqual(result['buildplate_faces'], [0] if expected else [])
                self.assertEqual(select_support_sites(vertices, [(0, 1, 2)],
                                                      overhang_deg=46)['clusters'], [[0]])

    def test_integer_ledge_above_translated_plate(self):
        plate = 2**53
        vertices = [(x, y, z) for y in (plate + 4, plate + 1)
                    for x, z in ((0, 0), (3, 0), (0, 3))]
        site = select_support_sites(vertices, [(0, 1, 2), (3, 5, 4)],
                                    buildplate_y=plate, tip_gap=2)['sites'][0]
        self.assertEqual(site['status'], 'obstructed')
        self.assertEqual(site['blocking_faces'], [1])
        self.assertEqual(site['clearance'], 1)

    def test_integer_projection_and_radius(self):
        offset = 2**53
        # The disk touches a vertical wall in both cases. Rounding either
        # the wall coordinate or radius down by one would lose the contact.
        for x, wall, radius in ((offset + 2, offset + 1, 1), (-1, offset, offset + 1)):
            with self.subTest(x=x, radius=radius):
                vertices = [(x - 2, 3, -1), (x + 4, 3, -1), (x - 2, 3, 2),
                            (wall, 1, -1), (wall, 1, 1), (wall, 2, 0)]
                site = select_support_sites(vertices, [(0, 1, 2), (3, 4, 5)],
                                            buildplate_y=0, tip_gap=1,
                                            pillar_radius=radius)['sites'][0]
                self.assertEqual(site['blocking_faces'], [1])

    def test_integer_gap_and_plate(self):
        offset = 2**53
        roof = 2 * offset + 4
        vertices = [(0, roof, 0), (3, roof, 0), (0, roof, 3)]
        site = select_support_sites(vertices, [(0, 1, 2)], buildplate_y=offset + 1,
                                    tip_gap=offset + 1)['sites'][0]
        self.assertEqual(site['clearance'], 2)

    def test_limits_and_invalid_input(self):
        v = [(0,1,0), (1,1,0), (0,1,1)]
        for kwargs in ({'max_triangles': 0}, {'max_samples': 0}, {'pillar_radius': -1},
                       {'tip_gap': float('nan')}, {'overhang_deg': 91}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_support_sites(v, [(0,1,2)], **kwargs)
        with self.assertRaises(ValueError):
            select_support_sites(v, [(0,1,3)])
        with self.assertRaises(ValueError):
            select_support_sites(v, [(0,1,2), (0,1,2)], buildplate_y=0, max_samples=1)
        with self.assertRaises(ValueError):
            select_support_sites(v, [(0,1,2), (0,1,2)], buildplate_y=0, max_checks=1)
        result = select_support_sites(v, [(0,1,2)], buildplate_y=0, tip_gap=1)
        self.assertEqual(result['sites'][0]['status'], 'insufficient_clearance')


class SupportPillarTests(unittest.TestCase):
    """End-to-end checks for generated indexed breakaway support columns."""

    def island(self):
        # One downward-facing triangular overhang at y=4.
        return ([(0, 4, 0), (2, 4, 0), (0, 4, 2)], [(0, 1, 2)])

    def test_simple_overhanging_island_emits_closed_positive_mesh_with_gap(self):
        vertices, faces = self.island()
        result = build_support_pillars(vertices, faces, buildplate_y=0,
                                       tip_gap=.5, pillar_radius=.2, segments=12)
        self.assertEqual(result['skipped'], [])
        self.assertEqual(result['unresolved'], [])
        self.assertEqual([entry['face'] for entry in result['supports']], [0])
        mesh = Mesh('supports', np.asarray(result['vertices'], dtype=float),
                    np.asarray(result['triangles'], dtype=np.int64))
        report = topology_report(mesh)
        for key in ('boundary_edges', 'inconsistent_edges', 'degenerate_faces', 'nonmanifold_edges'):
            self.assertEqual(report[key], [], key)
        self.assertEqual(_closed_volume_sign(mesh.positions, mesh.triangles), 1)
        self.assertEqual(min(point[1] for point in result['vertices']), 0)
        self.assertAlmostEqual(max(point[1] for point in result['vertices']), 3.5)

    def test_builder_passes_actual_radius_gap_and_plate_to_site_selector(self):
        vertices, faces = self.island()
        with patch('cad_print_support.select_support_sites', wraps=select_support_sites) as select:
            build_support_pillars(vertices, faces, buildplate_y=0,
                                  tip_gap=.375, pillar_radius=.125, segments=8)
        self.assertEqual(select.call_args.kwargs['pillar_radius'], .125)
        self.assertEqual(select.call_args.kwargs['tip_gap'], .375)
        self.assertEqual(select.call_args.kwargs['buildplate_y'], 0)

    def test_thin_wall_blocks_column_and_keeps_face_reason(self):
        vertices, faces = self.island()
        vertices += [(2 / 3, 1, 0), (2 / 3, 3, 0), (2 / 3, 2, 2)]
        faces += [(3, 4, 5)]
        result = build_support_pillars(vertices, faces, buildplate_y=0,
                                       tip_gap=.5, pillar_radius=.2, segments=8)
        self.assertEqual(result['supports'], [])
        self.assertTrue(any(row['face'] == 0 and row['reason'] for row in result['skipped']))

    def test_close_candidates_are_reported_unresolved_instead_of_overlapping(self):
        vertices = [(0, 4, 0), (1, 4, 0), (0, 4, 1),
                    (.2, 4, 0), (1.2, 4, 0), (.2, 4, 1)]
        result = build_support_pillars(vertices, [(0, 1, 2), (3, 4, 5)],
                                       buildplate_y=0, tip_gap=.5,
                                       pillar_radius=.3, segments=8)
        self.assertFalse(result['supports'])
        self.assertEqual([row['face'] for row in result['unresolved']], [0, 1])
        self.assertTrue(all(row['reason'] for row in result['unresolved']))

    def test_large_coordinate_offset_preserves_plate_and_tip_bounds(self):
        offset = 2**40
        vertices = [(offset, 4, offset), (offset + 2, 4, offset), (offset, 4, offset + 2)]
        result = build_support_pillars(vertices, [(0, 1, 2)], buildplate_y=0,
                                       tip_gap=.5, pillar_radius=.2, segments=8)
        self.assertEqual(min(point[1] for point in result['vertices']), 0)
        self.assertEqual(max(point[1] for point in result['vertices']), 3.5)
        self.assertEqual(_closed_volume_sign(np.asarray(result['vertices'], dtype=float),
                                             np.asarray(result['triangles'], dtype=np.int64)), 1)

    def test_triangle_budget_rejected_before_mesh_output(self):
        with self.assertRaisesRegex(ValueError, 'triangle|budget|limit'):
            build_support_pillars(*self.island(), buildplate_y=0,
                                  tip_gap=.5, pillar_radius=.2,
                                  segments=8, max_triangles=1)

    def test_segment_budget_rejected_before_mesh_output(self):
        with self.assertRaisesRegex(ValueError, 'segment.*limit'):
            build_support_pillars(*self.island(), buildplate_y=0,
                                  tip_gap=.5, pillar_radius=.2,
                                  segments=8, max_segments=7)


if __name__ == '__main__':
    unittest.main()
