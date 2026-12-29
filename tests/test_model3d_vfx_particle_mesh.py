"""Convex Voronoi fracture contracts, independent of rendering."""
import sys
import unittest
from unittest.mock import patch
from itertools import permutations, product
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_geometry import box, cylinder
from rig_models import Mesh
from vfx_particle_mesh import MAX_INPUT_FACES, MAX_INPUT_VERTICES, MAX_SEEDS, fracture_convex


def volume(mesh):
    p = (mesh.positions - mesh.positions[0])[mesh.triangles]
    return np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6


class FractureTests(unittest.TestCase):
    def test_close_seed_cell_bounds_in_every_order(self):
        for xs in permutations((-3e-9, 0, 3e-9)):
            with self.subTest(xs=xs):
                pieces = fracture_convex(box(2, 2, 2), [[x, 0, 0] for x in xs])
                cells = {x: piece.mesh.positions[:, 0] for x, piece in zip(xs, pieces)}
                for x, low, high in ((-3e-9, -1, -1.5e-9),
                                     (0, -1.5e-9, 1.5e-9),
                                     (3e-9, 1.5e-9, 1)):
                    self.assertAlmostEqual(cells[x].min(), low, delta=1e-15)
                    self.assertAlmostEqual(cells[x].max(), high, delta=1e-15)

    def test_cut_next_to_box_face(self):
        for axis, side, step in product(range(3), (-1, 1), (2**-49, 2**-53)):
            cut = 1 - 2 * step
            for xs in permutations((1 - step, 1 - 3 * step)):
                with self.subTest(axis=axis, side=side, xs=xs):
                    seeds = np.zeros((2, 3))
                    seeds[:, axis] = np.multiply(xs, side)
                    pieces = self.check_pieces(box(2, 2, 2), seeds)
                    narrow = pieces[xs.index(1 - step)].mesh
                    wide = pieces[xs.index(1 - 3 * step)].mesh
                    self.assertEqual((side * wide.positions[:, axis]).max(), cut)
                    self.assertEqual((side * narrow.positions[:, axis]).min(), cut)
                    self.assertAlmostEqual(volume(narrow) / (8 * step), 1.0)

    def test_oblique_cut_next_to_box_corner(self):
        step = 2**-49
        for xs in permutations((1 - step, 1 - 3 * step)):
            with self.subTest(xs=xs):
                pieces = self.check_pieces(box(2, 2, 2), [[x, x, x] for x in xs])
                corner = pieces[xs.index(1 - step)].mesh
                # The tetrahedron meets each edge 6 steps from the corner.
                self.assertAlmostEqual(volume(corner) / ((6 * step)**3 / 6), 1.0)

    def test_close_parallel_cuts_in_every_order(self):
        step = 2**-49
        for xs in permutations((-step, 0, step)):
            with self.subTest(xs=xs):
                pieces = fracture_convex(box(2, 2, 2), [[x, 0, 0] for x in xs])
                middle = pieces[xs.index(0)].mesh
                self.assertEqual(middle.positions[:, 0].min(), -step / 2)
                self.assertEqual(middle.positions[:, 0].max(), step / 2)
                self.assertAlmostEqual(volume(middle) / (4 * step), 1.0)

    def test_parallel_cuts_at_float_resolution(self):
        center, step = .75, 2**-53
        mesh = box(2, 2, 2)
        # Half-step cuts can widen, narrow or translate the middle cell.
        for left, right in ((3, 3), (5, 5), (3, 5)):
            for xs in permutations((center - left * step, center, center + right * step)):
                with self.subTest(xs=xs), self.assertRaisesRegex(ValueError, 'Voronoi cell'):
                    fracture_convex(mesh, [[x, 0, 0] for x in xs])
        for xs in permutations((center - 4 * step, center, center + 4 * step)):
            with self.subTest(xs=xs):
                pieces = fracture_convex(mesh, [[x, 0, 0] for x in xs])
                middle = pieces[xs.index(center)].mesh
                self.assertEqual(middle.positions[:, 0].min(), center - 2 * step)
                self.assertEqual(middle.positions[:, 0].max(), center + 2 * step)
                self.assertAlmostEqual(volume(middle) / (16 * step), 1.0)

    def test_half_step_cut_next_to_source_face(self):
        step = 2**-53
        for xs in permutations((1 - step, 1 - 4 * step)):
            with self.subTest(xs=xs), self.assertRaisesRegex(ValueError, 'Voronoi cell'):
                fracture_convex(box(2, 2, 2), [[0, x, 0] for x in xs])

    def test_rounding_along_cap_edges_preserves_shape(self):
        cube = box(8, 8, 8)
        center = 2.0**52 + 8
        mesh = Mesh('translated', cube.positions + [0, center, 0], cube.triangles)
        # At x=.25 the intersections with face diagonals round along the
        # cap edges in Y. All corners and both cell volumes remain exact.
        left, right = fracture_convex(mesh, [[-1, center, 0], [1.5, center, 0]])
        self.assertEqual(left.mesh.positions[:, 0].max(), .25)
        self.assertEqual(right.mesh.positions[:, 0].min(), .25)
        self.assertEqual(volume(left.mesh), 4.25 * 64)
        self.assertEqual(volume(right.mesh), 3.75 * 64)

    def test_exact_coordinates_must_survive_float_conversion(self):
        center = 2**53
        cube = box(32, 32, 32)
        positions = cube.positions.astype(np.int64) + [center, 0, 0]
        mesh = Mesh('translated', positions, cube.triangles)
        seeds = [[center + 1, 0, 0], [center + 5, 0, 0]]
        for values in (seeds, np.array(seeds, dtype=np.uint64), [[center + 1, 0., 0]],
                       [[Fraction(center + 1, 1), 0, 0]],
                       [[Fraction(2 * center + 1, 2), 0, 0]],
                       [[Decimal(center + 1), 0, 0]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                fracture_convex(mesh, values)

        for x in (center + 2, Fraction(center + 2), Decimal(center + 2)):
            with self.subTest(x=x):
                piece, = fracture_convex(mesh, [[x, 0, 0]])
                np.testing.assert_array_equal(piece.velocity, [1, 0, 0])
        exact = positions.astype(object)
        exact[positions[:, 0] > center, 0] = Fraction(center + 17)
        with self.assertRaises(ValueError):
            fracture_convex(Mesh('exact', exact, cube.triangles), [[center, 0, 0]])
        positions[positions[:, 0] > center, 0] += 1
        with self.assertRaises(ValueError):
            fracture_convex(mesh, [[center, 0, 0]])

    def test_centered_slender_box_winds_once(self):
        for axis in range(3):
            dimensions = [0.0001] * 3
            dimensions[axis] = 10000
            with self.subTest(axis=axis):
                mesh = box(*dimensions)
                piece, = fracture_convex(mesh, [[0, 0, 0]])
                np.testing.assert_array_equal(piece.velocity, [0, 0, 0])
                self.assertAlmostEqual(volume(piece.mesh) / volume(mesh), 1.0)

    def check_exact_volume(self, mesh, site, expected):
        # Sum exact signed tetrahedra about an interior seed. Even the
        # coordinate differences may be outside the range of a float.
        offsets = np.array([[Fraction(x) - Fraction(y) for x, y in zip(p, site)]
                            for p in mesh.positions])
        u, v, w = offsets[mesh.triangles].transpose(1, 0, 2)
        volumes6 = (u * np.cross(v, w)).sum(axis=1)
        self.assertTrue(np.all(volumes6 > 0))
        self.assertEqual(sum(volumes6) / 6, expected)

    def test_narrow_prism_cap_has_positive_exact_ears(self):
        cube = box(2, 2, 2)
        e = 2**-29
        a = np.array([1, 1 + e])
        b = np.array([2 - 2 * e, 2])
        positions = cube.positions.copy()
        positions[:, :2] = [[0, 0], a, a + b, b] * 2
        x, y = (a + b) / 2
        seeds = np.array([[x, y, -.5], [x, y, .5]])
        # The two terms of the XY determinant round to the same float.
        for axis in range(3):
            mesh = Mesh('prism', np.roll(positions, axis, axis=1), cube.triangles)
            sites = np.roll(seeds, axis, axis=1)
            with self.subTest(axis=axis):
                pieces = fracture_convex(mesh, sites)
                self.assertEqual(len(pieces), 2)
                for piece, site in zip(pieces, sites):
                    self.check_exact_volume(piece.mesh, site, 2 * Fraction(e)**2)

    def test_thin_box_rejects_dented_top_fan(self):
        cube = box(2, 2, 2)
        h = 2**-44
        fan = [[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]
        triangles = np.vstack((cube.triangles[np.any(cube.triangles < 4, axis=1)], fan))
        for slope in (0, 1):
            with self.subTest(slope=slope):
                positions = np.vstack((cube.positions * [1, 1, h], [0, 0, h]))
                positions[:, 2] += slope * positions[:, 0]
                flat = Mesh('flat', positions, triangles)
                piece, = fracture_convex(flat, [[0, 0, 0]])
                np.testing.assert_array_equal(piece.mesh.positions, positions)
                dented = positions.copy()
                dented[-1, 2] = h / 2
                with self.assertRaisesRegex(ValueError, 'convex'):
                    fracture_convex(Mesh('dent', dented, triangles), [[0, 0, 0]])

    def test_slender_box_with_tiny_end_faces(self):
        cube = box(1, 1, 1)
        for long, short in ((1, 2**-31), (2.0**400, 2.0**-200)):
            for axis in range(3):
                dimensions = [short] * 3
                dimensions[axis] = long
                with self.subTest(axis=axis, dimensions=dimensions):
                    mesh = Mesh('slender', cube.positions * dimensions, cube.triangles)
                    piece, = fracture_convex(mesh, [[0, 0, 0]])
                    np.testing.assert_array_equal(piece.mesh.positions, mesh.positions)
                    self.assertEqual(volume(piece.mesh), long * short**2)
                    seeds = np.zeros((2, 3))
                    seeds[:, axis] = [-long / 4, long / 4]
                    for half in self.check_pieces(mesh, seeds):
                        self.assertEqual(volume(half.mesh), long * short**2 / 2)

    def test_slender_box_short_axis_cuts(self):
        mesh = box(10000, 0.0001, 0.0001)
        for offset in (0.000004, 0.000045, np.nextafter(0., 1.)):
            with self.subTest(offset=offset):
                left, right = self.check_pieces(mesh, [[0, -offset, 0], [0, offset, 0]])
                for piece in (left, right):
                    self.assertAlmostEqual(volume(piece.mesh) / volume(mesh), 0.5)
                self.assertEqual(left.mesh.positions[:, 1].max(), 0)
                self.assertEqual(right.mesh.positions[:, 1].min(), 0)
        for seeds in ([[0, 0.00005, 0]], [[0, 0.000004, 0]] * 2):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                fracture_convex(mesh, seeds)

    def test_slender_box_narrow_cells(self):
        mesh = box(10000, 0.0001, 0.0001)
        # Distinct parallel cuts can be close to another cut or to a source face.
        step = 2e-9
        for center in (0, 0.00005 - 2 * step):
            with self.subTest(center=center):
                seeds = [[0, center + dy, 0] for dy in (-step, 0, step)]
                left, middle, right = fracture_convex(mesh, seeds)
                self.assertAlmostEqual(volume(middle.mesh) / volume(mesh), step / 0.0001,
                                       delta=1e-14)
                for a, b, plane in ((left, middle, center - step / 2),
                                    (middle, right, center + step / 2)):
                    self.assertAlmostEqual(a.mesh.positions[:, 1].max(), plane, delta=1e-18)
                    self.assertAlmostEqual(b.mesh.positions[:, 1].min(), plane, delta=1e-18)

    def test_slender_box_rounded_cap_is_rejected(self):
        mesh = box(10000, 0.0001, 0.0001)
        center = 2**24 + 8
        translated = Mesh('translated', mesh.positions + [0, center, 0], mesh.triangles)
        # An odd number of float steps puts the cut between representable values.
        step = np.spacing(float(center))
        seeds = [[0, center - 4096 * step, 0], [0, center + 4097 * step, 0]]
        with self.assertRaisesRegex(ValueError, 'Voronoi cell'):
            fracture_convex(translated, seeds)

    def test_seed_next_to_sloping_face(self):
        triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        vertices = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        mesh = Mesh('tetrahedron', vertices, triangles)
        piece, = fracture_convex(mesh, [[.5, .25, np.nextafter(.25, 0)]])
        self.assertAlmostEqual(volume(piece.mesh), 1 / 6)
        for z in (.25, np.nextafter(.25, 1)):
            with self.subTest(z=z), self.assertRaises(ValueError):
                fracture_convex(mesh, [[.5, .25, z]])

    def test_connected_double_winding_is_rejected(self):
        ring = np.array([[1., 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
        positions = np.vstack((ring, ring * (1 - 2**-42), [0, 0, 1], [0, 0, -1]))
        triangles = []
        for i in range(8):
            j = (i + 1) % 8
            triangles.extend([[8, i, j], [9, j, i]])
        mesh = Mesh('double', positions, np.array(triangles))
        with self.assertRaisesRegex(ValueError, 'wind exactly once'):
            fracture_convex(mesh, [[0, 0, 0]])

    def test_unrepresentable_translated_shard_is_rejected(self):
        mesh = box(8, 8, 8)
        center = 2**52 + 8
        translated = Mesh('translated', mesh.positions + [center, 0, 0], mesh.triangles)
        with self.assertRaises(ValueError):
            fracture_convex(translated, [[center-1, 0, 0], [center, 0, 0], [center+1, 0, 0]])

    def test_square_seed_permutations(self):
        seeds = [(x, y, 0) for x in (.1, .3) for y in (.1, .3)]
        for order in permutations(seeds):
            with self.subTest(order=order):
                self.check_pieces(box(2, 2, 2), order)

    def test_noncollapsed_unrepresentable_cap_is_rejected(self):
        mesh = box(8, 8, 8)
        center = 2**52 + 8
        translated = Mesh('translated', mesh.positions + [center, 0, 0], mesh.triangles)
        for seeds in ([[center-2, 0, 0], [center+1, 0, 0]],
                      [[center+1, 0, 0], [center-2, 0, 0]]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                fracture_convex(translated, seeds)

    def test_centered_non_cubic_box_has_zero_impulse(self):
        piece, = fracture_convex(box(3, 1, 1), [[0, 0, 0]])
        np.testing.assert_array_equal(piece.velocity, [0, 0, 0])

    def test_centroid_with_overflowing_coordinate_sum(self):
        cube = box(2, 2, 2)
        center = 2.0**1022
        positions = cube.positions * [2.0**970, 2.0**-485, 2.0**-485] + [center, 0, 0]
        mesh = Mesh('translated', positions, cube.triangles)
        piece, = fracture_convex(mesh, [[center, 0, 0]])
        np.testing.assert_array_equal(piece.mesh.positions, positions)
        np.testing.assert_array_equal(piece.velocity, [0, 0, 0])
        self.assertEqual(volume(piece.mesh), 8)

    def test_box_with_overflowing_span(self):
        cube = box(2, 2, 2)
        for axis in range(3):
            scale = np.roll([2.0**1023, 2.0**-512, 2.0**-512], axis)
            mesh = Mesh('wide', cube.positions * scale, cube.triangles)
            with self.subTest(axis=axis, cut=None), np.errstate(over='raise', invalid='raise'):
                piece, = fracture_convex(mesh, [[0, 0, 0]])
                np.testing.assert_array_equal(piece.mesh.positions, mesh.positions)
                np.testing.assert_array_equal(piece.mesh.triangles, mesh.triangles)
                np.testing.assert_array_equal(piece.velocity, [0, 0, 0])
                self.check_exact_volume(piece.mesh, [0, 0, 0], 4)
            for cut in (axis, (axis + 1) % 3):
                with self.subTest(axis=axis, cut=cut), np.errstate(over='raise', invalid='raise'):
                    direction = np.eye(3)[cut]
                    seeds = np.array([-direction, direction]) * (scale / 2)
                    left, right = fracture_convex(mesh, seeds)
                    self.assertEqual(left.mesh.positions[:, cut].max(), 0)
                    self.assertEqual(right.mesh.positions[:, cut].min(), 0)
                    np.testing.assert_array_equal(left.velocity, -direction)
                    np.testing.assert_array_equal(right.velocity, direction)
                    self.check_exact_volume(left.mesh, seeds[0], 2)
                    self.check_exact_volume(right.mesh, seeds[1], 2)

    def test_overflowing_centroid_offsets_and_bisector(self):
        # Both the tip and the cut exceed float range relative to the centroid.
        vertices = np.array([[-1.5, 0, 0], [1.5, 0, 0], [-1.5, 1, 0], [-1.5, 0, 1]])
        triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        scale = np.array([2.0**1023, 2.0**-512, 2.0**-512])
        mesh = Mesh('wide', vertices * scale, triangles)
        seeds = np.array([[1.25, 1 / 128, 1 / 128], [1.375, 1 / 128, 1 / 128]]) * scale
        with np.errstate(over='raise', invalid='raise'):
            base, tip = fracture_convex(mesh, seeds)
        cut = 1.3125 * scale[0]
        self.assertEqual(base.mesh.positions[:, 0].max(), cut)
        self.assertEqual(tip.mesh.positions[:, 0].min(), cut)
        self.check_exact_volume(tip.mesh, seeds[1], .25 / 16**3)
        self.check_exact_volume(base.mesh, seeds[0], .25 - .25 / 16**3)

    def test_short_axis_boundary_survives_extreme_span(self):
        cube = box(2, 2, 2)
        center = 2.0**-496
        step = np.spacing(center)
        # Half a step exceeds the boundary tolerance but still passes the
        # volume check. Scaling Y by the X span would erase the error.
        seeds = [[0, center - 2 * step, 0], [0, center + 3 * step, 0]]
        for length in (2.0**1022, 2.0**1023):
            positions = cube.positions * [length, 2.0**-512, 2.0**-512] + [0, center, 0]
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, 'Voronoi cell'):
                fracture_convex(Mesh('wide', positions, cube.triangles), seeds)

    def test_close_oblique_bisector(self):
        d = 2**-27
        for seeds in permutations(((1, 0, 0), (1 + d, d, 0))):
            with self.subTest(seeds=seeds):
                pieces = fracture_convex(box(3, 3, 3), seeds)
                for seed, piece in zip(seeds, pieces):
                    x, y, _ = piece.mesh.positions.T
                    boundary = max(x + y) if seed[0] == 1 else min(x + y)
                    self.assertAlmostEqual(boundary, 1 + d, delta=3e-12)

    def test_restored_shard_outside_source_is_rejected(self):
        triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        vertices = np.array([[0., 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]])
        seeds = np.array([[1, 2, 1], [1, 2.5, 1]])
        self.check_pieces(Mesh('tetrahedron', vertices, triangles), seeds)
        # At y=2.25 the edge intersection rounds from local x=5.75 to 6.
        offset = [2**52 + 8, 0, 0]
        translated = Mesh('translated', vertices + offset, triangles)
        with self.assertRaisesRegex(ValueError, 'source mesh'):
            fracture_convex(translated, seeds + offset)

    def test_translated_cut_preserves_sloping_face(self):
        triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        offset = [2**52 + 8, 0, 0]
        vertices = np.array([[0., 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]])
        mesh = Mesh('translated', vertices + offset, triangles)
        # At y=3 all corners are exact, but the face center would round inward.
        pieces = self.check_pieces(mesh, np.array([[1, 2, 1], [1, 4, 1]]) + offset)
        self.assertAlmostEqual(sum(volume(piece.mesh) for piece in pieces), 8**3 / 6)
        # At y=2.75 even the corner rounds inward from local x=5.25 to 5.
        with self.assertRaisesRegex(ValueError, 'source mesh'):
            fracture_convex(mesh, np.array([[1, 2, 1], [1, 3.5, 1]]) + offset)

    def test_decimal_box_center_has_zero_impulse(self):
        piece, = fracture_convex(box(2, 2, .2), [[0, 0, 0]])
        np.testing.assert_array_equal(piece.velocity, [0, 0, 0])

    def test_nested_shells_are_rejected(self):
        mesh = box(2, 2, 2)
        positions = np.vstack((mesh.positions, mesh.positions * (1 - 2**-42)))
        triangles = np.vstack((mesh.triangles, mesh.triangles + len(mesh.positions)))
        with self.assertRaises(ValueError):
            fracture_convex(Mesh('nested', positions, triangles), [[0, 0, 0]])

    def test_translated_octahedron_impulse_at_and_near_center(self):
        c = 1.5 + 2**-51
        vertices = np.array([[1., 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0],
                             [0, 0, 1], [0, 0, -1]]) * .25 + [c, 0, 0]
        triangles = np.array([[4, 0, 1], [4, 1, 2], [4, 2, 3], [4, 3, 0],
                              [5, 1, 0], [5, 2, 1], [5, 3, 2], [5, 0, 3]])
        mesh = Mesh('octahedron', vertices, triangles)
        for x, speed in ((c, 0), (np.nextafter(c, 2), 1)):
            with self.subTest(x=x):
                piece, = fracture_convex(mesh, [[x, 0, 0]])
                np.testing.assert_array_equal(piece.velocity, [speed, 0, 0])

    def test_small_off_center_impulse(self):
        piece, = fracture_convex(box(2, 2, 2), [[1e-9, 0, 0]])
        np.testing.assert_array_equal(piece.velocity, [1, 0, 0])

    def test_large_finite_impulse(self):
        piece, = fracture_convex(box(2, 2, 2), [[.5, 0, 0]], impulse=1e308)
        np.testing.assert_array_equal(piece.velocity, [1e308, 0, 0])

    def test_impulse_rejects_invalid_scalars_before_float_conversion(self):
        mesh = box(2, 2, 2)
        for impulse in (True, np.bool_(True), np.bool_(False), 1 + 0j,
                        np.complex64(2 + 3j), np.complex128(2),
                        '2', np.array(2.0), np.timedelta64(2, 'ns'),
                        Fraction(-1, 2**1100), Decimal('-1e-400'),
                        float('nan'), np.float64('inf'), Decimal('NaN'),
                        Decimal('sNaN'), 10**400):
            with self.subTest(impulse=impulse), self.assertRaises(ValueError):
                fracture_convex(mesh, [[.5, 0, 0]], impulse=impulse)

    def test_impulse_accepts_nonnegative_real_scalars(self):
        mesh = box(2, 2, 2)
        for impulse, speed in ((2, 2.0), (np.int64(2), 2.0), (np.uint64(2), 2.0),
                               (np.float32(.5), .5), (np.longdouble(.5), .5),
                               (Fraction(1, 3), 1 / 3), (Decimal('.1'), .1),
                               (-0.0, 0.0), (Decimal('-0'), 0.0),
                               (Fraction(1, 2**1100), 0.0)):
            with self.subTest(impulse=impulse):
                piece, = fracture_convex(mesh, [[.5, 0, 0]], impulse=impulse)
                np.testing.assert_array_equal(piece.velocity, [speed, 0, 0])

    def test_impulse_preserves_tiny_direction_components(self):
        cube = box(1, 1, 1)
        mesh = Mesh('large', cube.positions * 2.0**600, cube.triangles)
        speed = 2.0**1023
        piece, = fracture_convex(mesh, [[2.0**598, 2.0**-502, -2.0**-502]], impulse=speed)
        np.testing.assert_array_equal(piece.velocity, [speed, 2.0**-77, -2.0**-77])

    def test_cut_grazing_subdivided_cap_edge_in_every_order(self):
        seeds = [[-0.5, 0.75, 0.0], [0.5, 0.75, 0.0], [-0.25, 0.5, 0.0]]
        expected = {
            (-0.5, 0.75, 0.0): Fraction(1, 1),
            (0.5, 0.75, 0.0): Fraction(8, 3),
            (-0.25, 0.5, 0.0): Fraction(13, 3),
        }
        for order in permutations(seeds):
            with self.subTest(order=order):
                pieces = self.check_pieces(box(2, 2, 2), order)
                for seed, piece in zip(order, pieces):
                    key = tuple(seed)
                    if key == (-0.5, 0.75, 0.0):
                        self.check_exact_volume(piece.mesh, seed, expected[key])
                    else:
                        self.assertAlmostEqual(volume(piece.mesh), float(expected[key]), delta=1e-12)
                prism = pieces[order.index([-0.5, 0.75, 0.0])].mesh
                np.testing.assert_array_equal(prism.positions.min(axis=0), [-1.0, 0.0, -1.0])
                np.testing.assert_array_equal(prism.positions.max(axis=0), [0.0, 1.0, 1.0])
                self.assertTrue(np.all(prism.positions[:, 0] - prism.positions[:, 1] <= -1.0))

    def test_rounding_inverted_triangle_is_rejected(self):
        h = 2**-52
        positions = np.array([
            [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 3.0, 0.0], [1.0, 3.0, 0.0],
            [1.0, 0.0, 2.0], [2.5, 0.0, 2.0], [2.5, 3.0, 2.0], [1.0, 3.0, 2.0],
            [1.0, 1.5 + h, 2.0], [2.5, 1.5 + 3 * h, 2.0], [2.25, 1.5 + 3 * h, 2.0],
        ])
        triangles = np.array([
            [0, 3, 2], [0, 2, 1],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 8], [0, 8, 3], [3, 8, 7],
            [1, 2, 9], [1, 9, 5], [2, 6, 9],
            [4, 5, 9], [4, 9, 8],
            [8, 9, 10], [9, 6, 10], [6, 7, 10], [7, 8, 10],
        ])
        mesh = Mesh('subdivided_top', positions, triangles)
        seeds = [(1.5 + h, 0.5 + 2 * h, 1.0), (1.5 - h, 2.5 + 2 * h, 1.0)]
        piece, = fracture_convex(mesh, [seeds[0]])
        self.check_exact_volume(piece.mesh, seeds[0], Fraction(9, 1))
        for order in permutations(seeds):
            with self.subTest(order=order), self.assertRaises(ValueError):
                fracture_convex(mesh, order)

    def test_duplicate_rounded_vertices_pinch_is_rejected(self):
        h = 2**-52
        cube = box(4, 4, 4)
        mesh = Mesh('translated', cube.positions + [1, 1, 1], cube.triangles)
        x0 = 1.5 - 37 / 64 + 2 * h
        yc, zc, db = 0.25, 1.5, 0.25 * h
        seeds = [
            (x0, yc, zc),
            (x0 + 2 / 64, yc, zc + 12 / 64),
            (x0 + 2 / 64, yc, zc - 12 / 64),
            (x0 + 1 / 64, yc - 3 / 64 - db, zc + 8 / 64),
            (x0 + 1 / 64, yc + 3 / 64 + db, zc + 8 / 64),
            (x0 + 1 / 64, yc - 3 / 64 - db, zc - 8 / 64),
            (x0 + 1 / 64, yc + 3 / 64 + db, zc - 8 / 64),
        ]
        with self.assertRaises(ValueError):
            fracture_convex(mesh, seeds)

    def test_rounded_triangle_putting_seed_outside_is_rejected(self):
        h = 2**-52
        positions = np.array([
            [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 2.0, 0.0],
            [1.0, 0.0, 1.5], [2.0, 0.0, 1.0], [2.0, 2.0, 1.0], [1.0, 2.0, 1.5],
            [1.5, 1.0, 1.25], [1.5 + 2 * h, 1.0 + 3 * h, 1.25 - h],
        ])
        triangles = np.array([
            [0, 3, 2], [0, 2, 1],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
            [4, 5, 8], [5, 9, 8], [5, 6, 9], [6, 7, 9], [7, 8, 9], [7, 4, 8],
        ])
        mesh = Mesh('sloped_top', positions, triangles)
        seeds = [(1.5, 0.125, 1.1875), (1.5, 1.875 + 2 * h, 1.1875)]
        piece, = fracture_convex(mesh, [seeds[0]])
        self.check_exact_volume(piece.mesh, seeds[0], Fraction(5, 2))
        for order in permutations(seeds):
            with self.subTest(order=order), self.assertRaises(ValueError):
                fracture_convex(mesh, order)

    def check_pieces(self, mesh, seeds):
        pieces = fracture_convex(mesh, seeds, impulse=2.0)
        self.assertEqual(len(pieces), len(seeds))
        again = fracture_convex(mesh, seeds, impulse=2.0)
        for i, (piece, repeat) in enumerate(zip(pieces, again)):
            result = piece.mesh
            np.testing.assert_array_equal(result.positions, repeat.mesh.positions)
            np.testing.assert_array_equal(result.triangles, repeat.mesh.triangles)
            np.testing.assert_array_equal(piece.velocity, repeat.velocity)
            self.assertEqual(len(np.unique(result.positions, axis=0)), len(result.positions))
            self.assertTrue(np.isfinite(piece.velocity).all())
            self.assertAlmostEqual(np.linalg.norm(piece.velocity), 2.0)
            self.assertGreater(volume(result), 0)
            offsets = np.array([[Fraction(x) - Fraction(y) for x, y in zip(p, seeds[i])]
                                for p in result.positions])
            u, v, w = offsets[result.triangles].transpose(1, 0, 2)
            self.assertTrue(np.all((u * np.cross(v, w)).sum(axis=1) > 0))
            edges = Counter()
            for tri in result.triangles:
                for a, b in zip(tri, np.roll(tri, -1)):
                    edges[(int(a), int(b))] += 1
            for (a, b), count in edges.items():
                self.assertEqual(count, 1)
                self.assertEqual(edges[(b, a)], 1)
            distances = ((result.positions[:, None, :] - np.asarray(seeds)[None, :, :])**2).sum(axis=2)
            self.assertTrue(np.all(distances[:, i, None] <= distances + 1e-8))
        self.assertAlmostEqual(sum(volume(p.mesh) for p in pieces), volume(mesh), delta=abs(volume(mesh))*0.01)
        return pieces

    def test_bisected_box(self):
        pieces = self.check_pieces(box(2, 2, 2), [[-.5, 0, 0], [.5, 0, 0]])
        for piece in pieces:
            # Four retained corners and eight intersections, including
            # the four collinear points on the source face diagonals.
            self.assertEqual(len(piece.mesh.positions), 12)
            self.assertAlmostEqual(volume(piece.mesh), 4.0)
        self.assertAlmostEqual(pieces[0].mesh.positions[:, 0].max(), 0.0)
        self.assertAlmostEqual(pieces[1].mesh.positions[:, 0].min(), 0.0)

    def test_multiple_seeds(self):
        self.check_pieces(cylinder(1, 2, segments=8), [[-.4, 0, 0], [.4, 0, 0], [0, .5, .2], [0, -.5, -.2]])

    def test_single_center_seed_has_zero_impulse(self):
        mesh = box(2, 2, 2)
        piece, = fracture_convex(mesh, [[0, 0, 0]])
        np.testing.assert_array_equal(piece.velocity, [0, 0, 0])
        self.assertAlmostEqual(volume(piece.mesh), volume(mesh))

    def test_size_limits_precede_all_array_conversion(self):
        cube = box(2, 2, 2)
        long_text = '0' * 100_000
        for field, limit in (('positions', MAX_INPUT_VERTICES),
                             ('triangles', MAX_INPUT_FACES), ('seeds', MAX_SEEDS)):
            row = [0, 0, 0]
            cases = {
                'broadcast': np.broadcast_to(0, (limit + 1, 3)),
                'long sequence': [row] * (limit + 1),
                'wide array': np.broadcast_to(0, (4, 1000)),
                'wide last row': [row] * 3 + [range(1000)],
                'extra axis': np.broadcast_to(0, (4, 3, 1000)),
                'nested value': [row] * 3 + [[0, 0, range(1000)]],
                'repeated string': [[0, 0, long_text]] * limit,
                'broadcast string': np.broadcast_to(long_text, (limit, 3)),
            }
            if field == 'triangles':
                cases.update({
                    'float array': cube.triangles.astype(float),
                    'float buffer': memoryview(cube.triangles.astype(float)),
                    'object array': cube.triangles.astype(object),
                    'float index': [row] * 3 + [[0, 1, 2.0]],
                    'boolean index': [row] * 3 + [[False, 1, 2]],
                    'timedelta index': [row] * 3 + [[np.timedelta64(0, 's'), 1, 2]],
                })
            for case, values in cases.items():
                inputs = dict(positions=cube.positions, triangles=cube.triangles, seeds=[row])
                inputs[field] = values
                mesh = Mesh('invalid', inputs['positions'], inputs['triangles'])
                with self.subTest(field=field, case=case), patch.object(
                        np, 'asarray', side_effect=AssertionError('converted before validation')):
                    with self.assertRaises(ValueError):
                        fracture_convex(mesh, inputs['seeds'])

    def test_memoryview_rows_validate_shape_and_format(self):
        cube = box(2, 2, 2)
        for field in ('positions', 'triangles', 'seeds'):
            for row in (memoryview(np.zeros((3, 1))),
                        memoryview(np.zeros(3, dtype=np.complex64))):
                inputs = dict(positions=list(cube.positions), triangles=list(cube.triangles),
                              seeds=[[0, 0, 0]])
                inputs[field][0] = row
                mesh = Mesh('cube', inputs['positions'], inputs['triangles'])
                with self.subTest(field=field, shape=row.shape, format=row.format):
                    with self.assertRaises(ValueError):
                        fracture_convex(mesh, inputs['seeds'])

        half = memoryview(np.zeros(3, dtype=np.float16))
        try:
            list(half)
        except NotImplementedError:
            with self.assertRaises(ValueError):
                fracture_convex(cube, [half])
        else:
            piece, = fracture_convex(cube, [half])
            self.assertAlmostEqual(volume(piece.mesh), volume(cube))

        with patch('vfx_particle_mesh._coordinates', side_effect=NotImplementedError):
            with self.assertRaises(ValueError):
                fracture_convex(cube, [[0, 0, 0]])

        piece, = fracture_convex(cube, [memoryview(np.zeros(3))])
        self.assertAlmostEqual(volume(piece.mesh), volume(cube))

    def test_integer_triangle_inputs(self):
        cube = box(2, 2, 2)
        indices = cube.triangles.astype(np.uint16)
        mixed = list(cube.triangles.astype(np.int64))
        mixed[0] = mixed[0].astype(np.uint64)
        cases = {'lists': indices.tolist(), 'array rows': list(indices), 'mixed rows': mixed,
                 'array': indices, 'buffer': memoryview(indices)}
        for case, triangles in cases.items():
            with self.subTest(case=case):
                mesh = Mesh('cube', cube.positions, triangles)
                piece, = fracture_convex(mesh, [[0, 0, 0]])
                np.testing.assert_array_equal(piece.mesh.triangles, cube.triangles)

        for index in (-1, len(cube.positions), np.uint64(2**64 - 1), 2**64):
            invalid = indices.tolist()
            invalid[0][0] = index
            with self.subTest(index=index), self.assertRaises(ValueError):
                fracture_convex(Mesh('cube', cube.positions, invalid), [[0, 0, 0]])

    def test_reject_invalid_inputs(self):
        mesh = box(2, 2, 2)
        open_mesh = Mesh('open', mesh.positions, mesh.triangles[:-1])
        inward = Mesh('inward', mesh.positions, mesh.triangles[:, ::-1])
        dent = mesh.positions.copy(); dent[6] = [0, 0, 0]
        concave = Mesh('concave', dent, mesh.triangles)
        for bad in (open_mesh, inward, concave):
            with self.subTest(bad=bad.id), self.assertRaises(ValueError):
                fracture_convex(bad, [[0, 0, 0]])
        for seeds in ([], [[0, 0, 0], [0, 0, 0]], [[1, 0, 0]], [[2, 0, 0]], [[float('nan'), 0, 0]], [[i / 1000, 0, 0] for i in range(65)]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                fracture_convex(mesh, seeds)
        for impulse in (-1, float('inf'), True):
            with self.assertRaises(ValueError):
                fracture_convex(mesh, [[0, 0, 0]], impulse=impulse)


if __name__ == '__main__':
    unittest.main()
