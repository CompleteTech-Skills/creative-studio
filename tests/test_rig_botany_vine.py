import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from botany_vine import grow_vines


def wall():
    return [((-5, 0, 0), (5, 0, 0), (5, 8, 0)),
            ((-5, 0, 0), (5, 8, 0), (-5, 8, 0))]


def cylinder(n=24):
    vertices = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n)]
    faces = []
    for i in range(n):
        x, z = vertices[i]
        a, b = vertices[(i + 1) % n]
        faces.extend([((x, 0, z), (a, 8, b), (a, 0, b)),
                      ((x, 0, z), (x, 8, z), (a, 8, b))])
    return faces


class VineTests(unittest.TestCase):
    def test_stem_climbs_along_y_on_x_facing_wall(self):
        face = ((0, 0, 0), (0, 4, 0), (0, 0, 4))
        for bias in (0.8, 1.0):
            with self.subTest(bias=bias):
                stem, = grow_vines([face], [(0.05, 1, 1)], steps=4,
                                   branch_probability=0, upward_bias=bias)
                self.assertEqual(len(stem), 5)
                for i, ((x, y, z), normal) in enumerate(stem):
                    self.assertAlmostEqual(x, 0.05)
                    self.assertAlmostEqual(y, 1 + i * 0.15)
                    self.assertAlmostEqual(z, 1)

    def test_wall_branching_and_reproducibility(self):
        kwargs = dict(roots=[(0, 0.5, 0.1)], seed=13, step_m=0.15,
                      standoff_m=0.05, steps=50, branch_probability=0.3,
                      min_spacing_m=0.1, max_branches=8)
        branches = grow_vines(wall(), **kwargs)
        self.assertEqual(branches, grow_vines(wall(), **kwargs))
        self.assertGreater(sum(len(branch) > 1 for branch in branches), 1)
        nodes = [node for branch in branches for node in branch]
        self.assertGreater(len(nodes), 20)
        self.assertGreaterEqual(sum(0 <= p[2] <= 0.125 for p, n in nodes) / len(nodes), .95)
        self.assertTrue(all(p[2] >= -1e-9 and n[2] > 0.99 for p, n in nodes))
        self.assertGreater(max(p[1] for p, n in nodes), 1)

    def test_faceted_cylinder(self):
        triangles = cylinder()
        branches = grow_vines(triangles, roots=[(1.1, 0.5, 0)], seed=2,
                              step_m=.12, standoff_m=.04, steps=45,
                              branch_probability=.2, max_branches=5)
        nodes = [node for branch in branches for node in branch]
        self.assertGreater(len(nodes), 20)
        self.assertGreater(branches[0][-1][0][1], 5)
        # Distance to each supporting plane, constrained to this convex polygon.
        apothem = math.cos(math.pi / 24)
        distances = [max(p[0] * math.cos((2*i+1)*math.pi/24) + p[2] * math.sin((2*i+1)*math.pi/24) - apothem for i in range(24)) for p, n in nodes]
        self.assertTrue(all(d >= -1e-8 for d in distances))
        self.assertGreaterEqual(sum(0 <= d <= .1 for d in distances) / len(nodes), .95)
        self.assertTrue(all(p[0]*n[0]+p[2]*n[2] > 0 for p, n in nodes))

    def test_degenerate_and_distant_mesh_terminate(self):
        self.assertEqual(grow_vines([((0, 0, 0),)*3], roots=[(0, 0, 0)], steps=100), [])
        self.assertEqual(grow_vines(wall(), roots=[(0, 0, 20)], steps=100), [])

    def test_root_offset_overflow(self):
        face = ((1e308, 0, 0), (1e308, 1, 0), (1e308, 0, 1))
        for steps in (0, 1):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, 'finite'):
                grow_vines([face], [face[0]], steps=steps, standoff_m=1e308,
                           search_radius_m=1)

    def test_step_target_overflow(self):
        face = ((0, 0, 0), (0, 1e308, 0), (0, 0, 1))
        with self.assertRaisesRegex(ValueError, 'finite'):
            grow_vines([face], [face[1]], steps=1, step_m=1e308,
                       standoff_m=0, search_radius_m=1e308)

    def test_node_offset_overflow(self):
        # The root offset reaches the second wall. Only its next offset overflows.
        first = ((0, 0, 0), (0, 1, 0), (0, 0, 1))
        second = ((1e308, 0, 0), (1e308, 1, 0), (1e308, 0, 1))
        faces = [first, second]
        kwargs = dict(standoff_m=1e308, search_radius_m=1)
        self.assertEqual(grow_vines(faces, [first[0]], steps=0, **kwargs),
                         [[(second[0], (1, 0, 0))]])
        with self.assertRaisesRegex(ValueError, 'finite'):
            grow_vines(faces, [first[0]], steps=1, **kwargs)

    def test_ties_follow_input_triangle_order(self):
        first = ((0, 0, 0), (1, 0, 0), (0, 1, 0))
        second = ((0, 0, 0), (0, 1, 0), (0, 0, 1))
        a = grow_vines([first, second], [(0, 0, 0)], steps=0)
        b = grow_vines([second, first], [(0, 0, 0)], steps=0)
        self.assertEqual(a[0][0][1], (0, 0, 1))
        self.assertEqual(b[0][0][1], (1, 0, 0))

    def test_small_faces_and_ties(self):
        h = 2**-20
        origin = (0, 0, 0)
        small = (origin, (h, 0, 0), (0, h, 0))
        side = (origin, (0, h, 0), (0, 0, 1))
        for faces, normal in (([small], (0, 0, 1)),
                              ([small, side], (0, 0, 1)),
                              ([side, small], (1, 0, 0))):
            with self.subTest(faces=faces):
                self.assertEqual(grow_vines(faces, [origin], steps=0),
                                 [[(tuple(.05*x for x in normal), normal)]])

    def test_face_normal_exact_before_normalization(self):
        origin = (0, 0, 0)
        # The floating-point cross product cancels to zero, although this
        # triangle is nondegenerate in the exact input coordinates.
        e = 2**-52
        face = (origin, (1, 1 + e, 0), (1 - e, 1, 0))
        tiny = (origin, (2**-600, 0, 0), (0, 2**-600, 0))
        degenerate = (origin, (1, 1, 0), (2, 2, 0))
        for triangle in (face, tiny):
            with self.subTest(triangle=triangle):
                paths = grow_vines([degenerate, triangle], [origin], steps=0,
                                   search_radius_m=2)
                self.assertEqual(paths, [[((0, 0, .05), (0, 0, 1))]])

    def test_distinct_equidistant_walls_follow_input_order(self):
        flat = ((3, -1, 0), (-1, -1, 0), (3, -1, 1))
        sloped = ((-1, 2, 0), (3, -1, 0), (3, -1, 1))
        # The bottom edges project to (0, -1, 0) and (3/5, 4/5, 0).
        # Moving along x changes only the distance to the sloped wall.
        for faces in ([flat, sloped], [sloped, flat]):
            for x, z, expected in ((0, 0, faces[0]), (0, 0.125, faces[0]),
                                   (2**-54, 0, sloped), (-2**-54, 0, flat)):
                with self.subTest(first=faces[0], x=x, z=z):
                    root = [(x, 0, z)]
                    actual = grow_vines(faces, root, steps=0, search_radius_m=2)
                    self.assertEqual(actual, grow_vines([expected], root, steps=0,
                                                        search_radius_m=2))

    def test_projection_at_search_radius(self):
        wall_face = ((-5, 5, 0), (3, -1, 0), (3, -1, 1))
        for x, count in ((0, 1), (-2**-54, 0), (2**-54, 1)):
            with self.subTest(x=x):
                paths = grow_vines([wall_face], [(x, 0, 0)], steps=0, search_radius_m=1)
                self.assertEqual(len(paths), count)

    def test_search_radius_at_large_cell_indices(self):
        x = 2**53 + 1
        # Either the query or the face can round a cell away from its neighbor.
        for root_x, face_x in ((x, x + 1), (x + 1, x), (-x, -x - 1), (-x - 1, -x)):
            with self.subTest(root_x=root_x, face_x=face_x):
                face = ((face_x, 0, 0), (face_x, 1, 0), (face_x, 0, 1))
                paths = grow_vines([face], [(root_x, 0, 0)], steps=0,
                                   standoff_m=0, search_radius_m=1)
                self.assertEqual(paths, [[((float(face_x), 0, 0), (1, 0, 0))]])

    def test_search_radius_with_cell_index_beyond_float_range(self):
        x, radius = 1e300, 1e-100
        face = ((x, 0, 0), (x, radius, 0), (x, 0, radius))
        paths = grow_vines([face], [(x, -radius, 0)], steps=0,
                           standoff_m=0, search_radius_m=radius)
        self.assertEqual(paths, [[((x, 0, 0), (1, 0, 0))]])

    def test_thin_face_search_radius(self):
        radius = 0.001
        for height in (1e-6, 1e-8):
            face = ((0, 0, 0), (1, 0, 0), (1, height, 0))
            expected = (0.75, height / 4, 0)
            for i in range(3):
                with self.subTest(height=height, rotation=i):
                    faces = [face[i:] + face[:i]]
                    for z in (radius, 0.0):
                        paths = grow_vines(faces, [(*expected[:2], z)], steps=0,
                                           standoff_m=0, search_radius_m=radius)
                        self.assertEqual(len(paths), 1)
                        self.assertEqual(paths[0][0][0], expected)
                    outside = (*expected[:2], math.nextafter(radius, math.inf))
                    self.assertEqual(grow_vines(faces, [outside], steps=0,
                                                search_radius_m=radius), [])

    def test_thin_face_ties_follow_input_order(self):
        thin = ((0, 0, 0), (1, 0, 0), (1, 1e-6, 0))
        broad = ((0, 0, .002), (1, 0, .002), (1, .01, .002))
        for faces in ([thin, broad], [broad, thin]):
            for z, expected in ((.001, faces[0]), (math.nextafter(.001, 0), thin),
                                (math.nextafter(.001, math.inf), broad)):
                with self.subTest(first=faces[0], z=z):
                    paths = grow_vines(faces, [(.75, 2.5e-7, z)], steps=0,
                                       standoff_m=0, search_radius_m=.002)
                    self.assertEqual(paths[0][0][0][2], expected[0][2])

    def test_shared_edge_ties_follow_input_order(self):
        first = ((1, 0, 0), (0, 0, 0), (1, 1, 0))
        second = ((0, 0, 0), (1, 0, 0), (0, 0, 1))
        # Rotate vertices to exercise each edge region without changing winding.
        for i in range(3):
            for j in range(3):
                a = first[i:] + first[:i]
                b = second[j:] + second[:j]
                for faces, normal, position in (
                    ([a, b], (0, 0, -1), (0.1, 0, -0.05)),
                    ([b, a], (0, -1, 0), (0.1, -0.05, 0)),
                ):
                    with self.subTest(i=i, j=j, normal=normal):
                        node = grow_vines(faces, [(0.1, 0, 0)], steps=0)[0][0]
                        self.assertEqual(node[1], normal)
                        for actual, expected in zip(node[0], position):
                            self.assertAlmostEqual(actual, expected)

    def test_skewed_shared_edge_roundoff(self):
        first = ((0, 0, 0), (1, 0, 0), (3, 1, 0))
        second = ((1, 0, 0), (0, 0, 0), (1, 0, 1))
        for scale in (0.1, 1, 10):
            for i in range(3):
                for j in range(3):
                    a = tuple(tuple(scale*x for x in v) for v in first[i:] + first[:i])
                    b = tuple(tuple(scale*x for x in v) for v in second[j:] + second[:j])
                    for faces, normal in (([a, b], (0, 0, 1)), ([b, a], (0, 1, 0))):
                        with self.subTest(scale=scale, i=i, j=j, normal=normal):
                            node = grow_vines(faces, [(0.1*scale, 0, 0)], steps=0,
                                              search_radius_m=4*scale)[0][0]
                            self.assertEqual(node[1], normal)
                            for actual, expected in zip(node[0], (0.1*scale, 0.05*normal[1], 0.05*normal[2])):
                                self.assertAlmostEqual(actual, expected)

            # A point clearly inside the first face must still beat the edge.
            a = tuple(tuple(scale*x for x in v) for v in first)
            b = tuple(tuple(scale*x for x in v) for v in second)
            node = grow_vines([b, a], [(0.1*scale, 1e-9*scale, 0)], steps=0,
                              search_radius_m=4*scale)[0][0]
            self.assertEqual(node[1], (0, 0, 1))

    def test_tiny_step_advances_until_wall_edge(self):
        for y, expected in ((1, [1, 1 + 1e-9]), (8, [8])):
            with self.subTest(y=y):
                stem, = grow_vines(wall(), [(0, y, 0)], steps=1, step_m=1e-9,
                                   min_spacing_m=0, branch_probability=0)
                self.assertEqual([point[1] for point, _ in stem], expected)

    def test_tiny_spacing_blocks_growth_onto_another_root(self):
        for spacing, count in ((1e-200, 1), (0, 2)):
            with self.subTest(spacing=spacing):
                first, second = grow_vines(wall(), [(0, 1, 0), (0, 1.25, 0)],
                                           steps=1, step_m=.25, branch_probability=0,
                                           min_spacing_m=spacing)
                self.assertEqual(len(first), count)
                self.assertEqual(len(second), 2)

    def test_root_iteration_stops_at_branch_limit(self):
        def guarded_roots(points):
            yield from points
            self.fail('read another root after filling the branch budget')

        first = (0, 1, 0)
        second = (1, 1, 0)
        for limit, points in ((0, []), (1, [first]),
                              (2, [first, first, (0, 1, 20), second])):
            with self.subTest(limit=limit):
                branches = grow_vines(wall(), guarded_roots(points), steps=1,
                                      max_branches=limit)
                self.assertEqual([len(branch) for branch in branches], [2] * limit)

    def test_roots_are_spaced_after_projection(self):
        for spacing, count in ((.1, 1), (1e-200, 1), (0, 2), (1e200, 1)):
            with self.subTest(spacing=spacing):
                result = grow_vines(wall(), roots=[(0, 1, .05), (0, 1, .15)],
                                    steps=0, min_spacing_m=spacing)
                self.assertEqual(len(result), count)


if __name__ == '__main__':
    unittest.main()
