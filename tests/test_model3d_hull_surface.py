"""Metric indexed surfaces generated from calibrated visual hull occupancy."""
from decimal import Decimal
from fractions import Fraction
from itertools import permutations, product
import math
from pathlib import Path
import sys
import tracemalloc
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_hull_surface import build_hull_surface
from model3d_visual_hull import carve_visual_hull
from rig_errors import RigError


class HullSurfaceTests(unittest.TestCase):
    def surface(self, shape, cells, bounds=None, **kwargs):
        if bounds is None:
            bounds = [[0, 0, 0], list(shape)]
        return build_hull_surface(bounds, shape, cells, **kwargs)

    def test_single_cell_has_closed_outward_indexed_surface_and_metric_measures(self):
        mesh = self.surface((1, 1, 1), [(0, 0, 0)])
        vertices = np.asarray(mesh['vertices'], dtype=float)
        faces = np.asarray(mesh['faces'], dtype=int)
        self.assertEqual(vertices.shape, (8, 3))
        self.assertEqual(faces.shape, (12, 3))
        self.assertEqual(len(np.unique(faces)), 8)
        self.assertAlmostEqual(mesh['volume'], 1.0)
        np.testing.assert_allclose(mesh['dimensions'], [1, 1, 1])
        # Positive signed volume verifies consistent outward winding.
        triangles = vertices[faces]
        signed_volume = np.einsum('ij,ij->i', triangles[:, 0],
                                  np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
        self.assertGreater(signed_volume, 0)
        self.assertEqual(mesh['occupancy_label'], 'inferred')

    def test_adjacent_cells_have_no_internal_faces_and_share_corner_indices(self):
        mesh = self.surface((2, 1, 1), [(0, 0, 0), (1, 0, 0)])
        vertices = np.asarray(mesh['vertices'])
        faces = np.asarray(mesh['faces'], dtype=int)
        self.assertEqual(vertices.shape, (12, 3))
        self.assertEqual(faces.shape, (20, 3))  # 10 exposed quads
        self.assertAlmostEqual(mesh['volume'], 2.0)
        np.testing.assert_allclose(mesh['dimensions'], [2, 1, 1])
        # No triangle may lie wholly on the shared x=1 cell plane.
        self.assertFalse(np.any(np.all(np.isclose(vertices[faces, 0], 1.0), axis=1)))

    def test_anisotropic_spacing_is_preserved_in_dimensions_and_volume(self):
        mesh = self.surface((2, 1, 1), [(0, 0, 0), (1, 0, 0)],
                            bounds=[[2, -3, 4], [6, 0, 9]])
        np.testing.assert_allclose(mesh['dimensions'], [4, 3, 5])
        self.assertAlmostEqual(mesh['volume'], 60.0)
        np.testing.assert_allclose(np.min(mesh['vertices'], axis=0), [2, -3, 4])
        np.testing.assert_allclose(np.max(mesh['vertices'], axis=0), [6, 0, 9])

    def test_two_view_carved_box_keeps_evidence_and_matches_projected_masks(self):
        projection = np.array([[1., 0, 0, 0], [0, 1., 0, 0],
                               [0, 0, -0.05, 0], [0, 0, 0, 1.]])
        from_x = np.array([[0., 0, -1., 0], [0, 1., 0, 0],
                           [1., 0, 0, 0], [0, 0, 0, 1.]])
        front = np.eye(4)
        front[2, 3] = 10
        from_x[0, 3] = -10
        views = [dict(id='front', mask=np.ones((4, 4), dtype=bool),
                      world_matrix=front, projection_matrix=projection),
                 dict(id='side', mask=np.array([[1, 1, 1, 0]] * 4, dtype=bool),
                      world_matrix=from_x, projection_matrix=projection)]
        bounds = [[-1, -1, -1], [1, 1, 1]]
        carved = carve_visual_hull(bounds, [2, 2, 2], views)
        mesh = build_hull_surface(bounds, [2, 2, 2], carved['retained_cells'], views=views)
        self.assertEqual(carved['retained_count'], 4)
        self.assertAlmostEqual(mesh['volume'], 4.0)
        np.testing.assert_allclose(mesh['dimensions'], [2, 2, 1])
        self.assertEqual(mesh['occupancy_label'], 'inferred')
        self.assertEqual([v['view_id'] for v in mesh['view_evidence']], ['front', 'side'])
        # Project the eight extreme mesh corners into each calibrated raster.
        # Their extent must agree with the all-foreground mask's pixel-edge box.
        verts = np.asarray(mesh['vertices'])
        for view in views:
            camera = np.linalg.inv(view['world_matrix']) @ np.c_[verts, np.ones(len(verts))].T
            clip = view['projection_matrix'] @ camera
            ndc = (clip[:3] / clip[3]).T
            px = (ndc[:, 0] + 1) * 2
            py = (1 - ndc[:, 1]) * 2
            expected = [0, 0, 4, 4] if view['id'] == 'front' else [0, 0, 2, 4]
            np.testing.assert_allclose([px.min(), py.min(), px.max(), py.max()], expected)

    def test_opposite_empty_octants_cannot_share_a_surface_vertex(self):
        block = list(product(range(2), repeat=3))
        for corner in block[:4]:
            opposite = tuple(1 - i for i in corner)
            ring = [cell for cell in block if cell not in (corner, opposite)]
            with self.subTest(corner=corner):
                with self.assertRaises(RigError) as error:
                    self.surface((2, 2, 2), ring)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_CONTACT')
                # Filling one hole leaves a single valid concave fan.
                mesh = self.surface((2, 2, 2), ring + [corner])
                self.assertEqual(mesh['volume'], 7.0)

    def test_cell_index_limits_do_not_round_to_float16(self):
        # In float16 the maximum valid index 8191 rounds up to 8192.
        with self.assertRaises(RigError) as error:
            self.surface((8192, 1, 1), [(np.float16(8192), 0, 0)])
        self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

        mesh = self.surface((8193, 1, 1), [(np.float16(8192), 0, 0)])
        self.assertEqual({v[0] for v in mesh['vertices']}, {8192, 8193})

    def test_budget_limits_use_whole_numbers_in_range(self):
        for key in ('max_faces', 'max_memory_bytes'):
            for value in (np.float32(2**53), 2**4096, np.timedelta64(8192, 'D')):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(RigError) as error:
                        self.surface((1, 1, 1), [(0, 0, 0)], **{key: value})
                    self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

    def test_cell_memory_limit_precedes_occupancy_construction(self):
        class UnreadCells(list):
            def __iter__(self):
                raise AssertionError('over-budget cells must not be read')

        with self.assertRaises(RigError) as error:
            self.surface((1, 1, 1), UnreadCells([(0, 0, 0)]), max_memory_bytes=64)
        self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_LIMIT')

    def test_cell_limit_stops_iteration_at_first_excess_cell(self):
        class ExtraCells(tuple):
            def __iter__(self):
                yield from super().__iter__()
                yield (1, 0, 0)
                raise AssertionError('iteration continued after the cell budget was exhausted')

        with self.assertRaises(RigError) as error:
            self.surface((2, 1, 1), ExtraCells([(0, 0, 0)]), max_memory_bytes=384)
        self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_LIMIT')

    def test_nonzero_reported_length_cannot_hide_empty_occupancy(self):
        class EmptyCells(list):
            def __len__(self):
                return 1

        with self.assertRaises(RigError) as error:
            self.surface((1, 1, 1), EmptyCells())
        self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_EMPTY')

    def test_mesh_budget_charges_actual_occupancy(self):
        class UnderreportedCells(list):
            def __len__(self):
                return 1

        cells = UnderreportedCells(product(range(8), repeat=3))
        with self.assertRaises(RigError) as error:
            self.surface((8, 8, 8), cells, max_memory_bytes=400 * 1024)
        self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_LIMIT')

        budget = 512 * 384 + 384 * 1024
        mesh = self.surface((8, 8, 8), cells, max_memory_bytes=budget)
        self.assertEqual(len(mesh['retained_cells']), 512)

    def test_grid_and_cell_must_yield_exactly_three_values(self):
        class ReportedTriple(tuple):
            def __len__(self):
                return 3

        for size in (2, 4):
            for shape, cell in ((ReportedTriple([1] * size), (0, 0, 0)),
                                ((1, 1, 1), ReportedTriple([0] * size))):
                with self.subTest(shape=shape, cell=cell):
                    with self.assertRaises(RigError) as error:
                        self.surface(shape, [cell], bounds=[[0, 0, 0], [1, 1, 1]])
                    self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

    def test_dense_block_charges_cells_and_surface_together(self):
        cells = list(product(range(8), repeat=3))
        # The 384 exposed quads fit in 400 KiB on their own.
        with self.assertRaisesRegex(RigError, 'memory'):
            self.surface((8, 8, 8), cells, max_memory_bytes=400 * 1024)
        mesh = self.surface((8, 8, 8), cells, max_memory_bytes=1024 * 1024)
        self.assertEqual(mesh['retained_cells'], [list(cell) for cell in cells])

    def test_view_records_count_toward_the_memory_limit(self):
        views = (str(i) for i in range(128))
        with self.assertRaisesRegex(RigError, 'memory'):
            self.surface((1, 1, 1), [(0, 0, 0)], views=views, max_memory_bytes=16384)

    def test_streamed_unicode_ids_are_charged_as_they_arrive(self):
        def views(key):
            for i in range(4096):
                identifier = '🌐' * 120 + f'{i:08d}'
                yield {key: identifier} if key else identifier

        # This covers the mesh and 4096 records, but not even the character
        # storage of the IDs alone. Stop before exhausting the generator.
        budget = 384 + 6 * 1024 + 4096 * 256
        for key in (None, 'id', 'view_id'):
            with self.subTest(key=key):
                stream = views(key)
                with self.assertRaises(RigError) as error:
                    self.surface((1, 1, 1), [(0, 0, 0)], views=stream, max_memory_bytes=budget)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_LIMIT')
                self.assertIsNotNone(next(stream, None))

    def test_oversized_view_id_is_rejected_before_copying_its_text(self):
        class ViewID(str):
            def __len__(self):
                return 1

        used = 384 + 6 * 1024 + 256 + sys.getsizeof('front')
        for identifier, budget in (
            (ViewID('a' * 1_000_000), 8192),
            (ViewID('a' * 1_000_000), used + 1_000_000),  # No room for the record.
            (ViewID('🌐' * 250_000), used + 500_000),  # Four bytes per character.
        ):
            with self.subTest(budget=budget):
                tracemalloc.start()
                try:
                    with self.assertRaises(RigError) as error:
                        self.surface((1, 1, 1), [(0, 0, 0)], views=['front', {'id': identifier}],
                                     max_memory_bytes=budget)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_LIMIT')
                self.assertLess(peak, 500_000)

    def test_view_evidence_drops_unbudgeted_string_attributes(self):
        class ViewID(str):
            pass

        identifier = ViewID('front')
        identifier.data = bytearray(16384)
        mesh = self.surface((1, 1, 1), [(0, 0, 0)], views=[identifier], max_memory_bytes=8192)
        self.assertEqual(mesh['view_evidence'], [{'view_id': 'front'}])
        self.assertIs(type(mesh['view_evidence'][0]['view_id']), str)

    def test_contradiction_counts_are_bounded_integers(self):
        for field in ('count', 'contradictions'):
            for bad in (-1, 1.5, True, np.bool_(True), np.timedelta64(2, 'D'), '2', [], 2**53, 2**4096):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(RigError) as error:
                        self.surface((1, 1, 1), [(0, 0, 0)], views=[{'view_id': 'a', field: bad}])
                    self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')
        with self.assertRaises(RigError):
            self.surface((1, 1, 1), [(0, 0, 0)], views=[{'count': 0, 'contradictions': {}}])

        views = [{'view_id': 'a', 'count': 0}, {'id': 'b', 'contradictions': np.int64(2**53 - 1)}]
        evidence = self.surface((1, 1, 1), [(0, 0, 0)], views=views)['view_evidence']
        self.assertEqual(evidence, [{'view_id': 'a', 'contradictions': 0},
                                    {'view_id': 'b', 'contradictions': 2**53 - 1}])
        self.assertIs(type(evidence[1]['contradictions']), int)

    def test_integer_bounds_must_survive_float64_conversion(self):
        start = 2**53
        cases = []
        for axis in range(3):
            for low, high in ((start + 1, start + 2), (-start - 2, -start - 1)):
                bounds = [[0, 0, 0], [1, 1, 1]]
                bounds[0][axis], bounds[1][axis] = low, high
                cases.append(bounds)

        # A neighboring float must not promote the integers before validation.
        cases.extend((
            [[np.int64(start + 1), 0.0, 0], [start + 2, 1, 1]],
            [[0, np.array(start + 1), 0], [1, start + 2, 1]],
            np.array([[0, 0, 0], [1, 1, 2**63 + 1]], dtype=np.uint64),
        ))
        for bounds in cases:
            with self.subTest(bounds=bounds):
                with self.assertRaises(RigError) as error:
                    self.surface((1, 1, 1), [(0, 0, 0)], bounds=bounds)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

        mesh = self.surface((1, 1, 1), [(0, 0, 0)], bounds=[[start, 0, 0], [start + 2, 1, 1]])
        self.assertEqual({v[0] for v in mesh['vertices']}, {start, start + 2})
        self.assertEqual(mesh['dimensions'], [2, 1, 1])
        self.assertEqual(mesh['volume'], 2)

    def test_exact_bounds_must_survive_float64_conversion(self):
        start = 2**53
        cases = [
            [[Fraction(start + 1, 1), 0, 0], [start + 2, 1, 1]],
            [[0, 0, 0], [1, Fraction(1, 3), 1]],
            [[0, 0, -start - 2], [1, 1, Decimal(-start - 1)]],
        ]
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            cases.append(np.array([[start + 1, 0, 0], [start + 2, 1, 1]], dtype=np.longdouble))
        for bounds in cases:
            with self.subTest(bounds=bounds):
                with self.assertRaises(RigError) as error:
                    self.surface((1, 1, 1), [(0, 0, 0)], bounds=bounds)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

        bounds = [[Fraction(1, 2), 0, 0], [Decimal('1.5'), np.longdouble(1), 1]]
        mesh = self.surface((1, 1, 1), [(0, 0, 0)], bounds=bounds)
        self.assertEqual({v[0] for v in mesh['vertices']}, {0.5, 1.5})
        self.assertEqual(mesh['volume'], 1)

    def test_last_cell_preserves_both_planes_when_extent_rounds(self):
        mesh = self.surface((3, 1, 1), [(2, 0, 0)], bounds=[[-2**53, 0, 0], [1, 1, 1]])
        width = (2**53 + 1) // 3
        self.assertEqual({v[0] for v in mesh['vertices']}, {1 - width, 1})
        self.assertEqual(mesh['dimensions'], [width, 1, 1])
        self.assertEqual(mesh['volume'], width)

    def test_interior_planes_round_only_once(self):
        mesh = self.surface((10, 10, 10), [(2, 2, 2)], bounds=[[0, 0, 0], [1, 1, 1]])
        self.assertEqual(set(mesh['vertices']), set(product((0.2, 0.3), repeat=3)))
        self.assertEqual(mesh['dimensions'], [0.3 - 0.2] * 3)

    def test_volume_uses_exact_grid_spacing(self):
        mesh = self.surface((10, 10, 10), [(0, 0, 0)], bounds=[[0, 0, 0], [1, 1, 1]])
        self.assertEqual(mesh['volume'], 0.001)

    def test_used_metric_planes_must_remain_distinct_and_finite(self):
        for width, cells, low, high in (
            (2, [0], 1e16, 1e16 + 2),
            (6, [2, 5], 1e16, 1e16 + 6),  # The gap between cells collapses.
            (3, [2], 0, sys.float_info.max),  # Rounded step times three overflows.
        ):
            with self.subTest(width=width):
                with self.assertRaises(RigError) as error:
                    self.surface((width, 1, 1), [(x, 0, 0) for x in cells],
                                 bounds=[[low, 0, 0], [high, 1, 1]])
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

    def test_distinct_metric_planes_must_preserve_each_occupied_width(self):
        # Rounding the midpoint gives widths 4 and 2 instead of 3, even
        # though the two cells together still span the intended extent.
        for cells in ([0], [1], [0, 1]):
            with self.subTest(cells=cells):
                with self.assertRaises(RigError) as error:
                    self.surface((2, 1, 1), [(x, 0, 0) for x in cells],
                                 bounds=[[1e16, 0, 0], [1e16 + 6, 1, 1]])
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

        # The first width is exact. Only the next cell crosses 2**53.
        with self.assertRaises(RigError):
            self.surface((1, 3, 1), [(0, 0, 0), (0, 1, 0)],
                         bounds=[[0, 2**53 - 5, 0], [1, 2**53 + 4, 1]])

        # Even a tiny absolute error can distort a small cell by a third.
        with self.assertRaises(RigError):
            self.surface((1, 1, 2), [(0, 0, 1)],
                         bounds=[[0, 0, 1], [1, 1, 1 + 3 * sys.float_info.epsilon]])

    def test_rounded_spacing_must_reproduce_the_grid_extent(self):
        unit = math.ulp(0.0)
        # Both rounded steps are 2 units, so checking each width alone
        # misses both expansion and contraction of the original grid.
        for width in (3 * unit, 5 * unit):
            with self.subTest(width=width):
                with self.assertRaises(RigError) as error:
                    self.surface((2, 1, 1), [(0, 0, 0), (1, 0, 0)],
                                 bounds=[[0, 0, 0], [width, 1, 1]])
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

    def test_sparse_fractional_grid_allows_roundoff_and_unoccupied_gaps(self):
        mesh = self.surface((1, 1_000_000, 1), [(0, 0, 0), (0, 999_999, 0)],
                            bounds=[[0, 0, 0], [1, 1, 1]])
        np.testing.assert_allclose(mesh['dimensions'], [1, 1, 1])
        self.assertAlmostEqual(mesh['volume'], 2e-6)

    def test_volume_is_independent_of_axis_order(self):
        for sides, expected in (((1e-162, 3e-162, 1e300), 3e-24),
                                ((1e200, 2e200, 1e-300), 2e100)):
            for upper in permutations(sides):
                with self.subTest(upper=upper):
                    mesh = self.surface((1, 1, 1), [(0, 0, 0)], bounds=[[0, 0, 0], upper])
                    self.assertTrue(math.isclose(mesh['volume'], expected, rel_tol=1e-15))

    def test_volume_rounds_only_after_counting_occupied_cells(self):
        unit = math.ulp(0.0)
        mesh = self.surface((1, 1, 2), [(0, 0, 0), (0, 0, 1)],
                            bounds=[[0, 0, 0], [unit, 0.5, 2]])
        self.assertEqual(mesh['volume'], unit)

    def test_analytic_volume_must_be_positive_and_finite(self):
        for side in (1e-120, 1e120):
            with self.subTest(side=side):
                with self.assertRaises(RigError) as error:
                    self.surface((1, 1, 1), [(0, 0, 0)], bounds=[[0, 0, 0], [side] * 3])
                self.assertEqual(error.exception.report['code'], 'MODEL3D_HULL_SURFACE')

    def test_empty_contact_and_budget_cases_are_refused(self):
        with self.assertRaisesRegex(RigError, 'empty|occupancy|retained'):
            self.surface((1, 1, 1), [])
        with self.assertRaisesRegex(RigError, 'edge|corner|manifold|contact'):
            self.surface((2, 2, 1), [(0, 0, 0), (1, 1, 0)])
        with self.assertRaisesRegex(RigError, 'edge|corner|manifold|contact'):
            self.surface((2, 2, 2), [(0, 0, 0), (1, 1, 0), (0, 0, 1),
                                     (1, 0, 1), (1, 1, 1)])
        with self.assertRaisesRegex(RigError, 'edge|corner|manifold|contact'):
            self.surface((3, 3, 3), [(0, 0, 1), (0, 0, 0), (0, 1, 0),
                                     (0, 2, 0), (1, 2, 0), (2, 2, 0),
                                     (2, 2, 1), (2, 2, 2), (2, 1, 2),
                                     (1, 1, 2)])
        with self.assertRaises(RigError):
            self.surface((1, 1, 1), [(0, 0, 0)], max_faces=11)
        with self.assertRaises(RigError):
            self.surface((1, 1, 1), [(0, 0, 0)], max_memory_bytes=1)


if __name__ == '__main__':
    unittest.main()
