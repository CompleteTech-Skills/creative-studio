import math
import sys
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_contours import extract_contours, render_svg


class TerrainContoursTest(unittest.TestCase):
    def test_repeated_rounded_levels_are_rejected(self):
        upper = math.nextafter(1.0, math.inf)
        for low, high in ((1.0, upper), (-upper, -1.0)):
            with self.subTest(low=low):
                terrain = Heightfield(width=2, depth=2, resolution=2, elevation=2,
                                      heights=[[low, low], [high, high]])
                with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                    extract_contours(terrain, 2**-54, major_every=2)

    def test_rounded_level_bounds_and_budgets(self):
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                              heights=[[4.25, 4.25], [4.3, 4.3]])
        contours = extract_contours(terrain, .1)
        self.assertEqual(len(contours), 1)
        self.assertEqual(contours[0]['level'], 4.3)
        self.assertEqual(contours[0]['points'], [[-1, 4.3, 1], [1, 4.3, 1]])
        root = ET.fromstring(render_svg(terrain, contours))
        self.assertEqual(len(root.findall('.//{http://www.w3.org/2000/svg}path')), 1)
        with self.assertRaises(ValueError):
            extract_contours(terrain, .1, max_segments=1)
        two_levels = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                                 heights=[[4.2, 4.2], [4.3, 4.3]])
        with self.assertRaises(ValueError):
            extract_contours(two_levels, .1, max_levels=1)

        negative = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                               heights=[[-4.3, -4.3], [-4.25, -4.25]])
        with self.assertRaises(ValueError):
            extract_contours(negative, .1, max_segments=1)

        below = math.nextafter(4.3, -math.inf)
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                              heights=[[4.25, 4.25], [below, below]])
        self.assertEqual(extract_contours(terrain, .1), [])

    def test_saddle_endpoint_pairs(self):
        e = 2**-52
        negative = [('bottom', 'right'), ('left', 'top')]
        positive_or_tied = [('bottom', 'left'), ('right', 'top')]

        def side(point):
            x, _, z = point
            if abs(x) == 1:
                return 'left' if x < 0 else 'right'
            self.assertEqual(abs(z), 1)
            return 'top' if z < 0 else 'bottom'

        for level, heights, expected in (
            (0, [[1+e, -1], [-1, 1-e]], negative),
            (0, [[-1, 1+e], [1-e, -1]], positive_or_tied),
            (0, [[1, -1], [-1, 1]], positive_or_tied),
            # Subtracting the level can also erase a small offset.
            (1, [[2, -e/4], [0, 2]], negative),
        ):
            with self.subTest(heights=heights):
                terrain = Heightfield(width=2, depth=2, resolution=2, elevation=2,
                                      heights=heights)
                pairs = [tuple(sorted(map(side, c['points'])))
                         for c in extract_contours(terrain, 1) if c['level'] == level]
                self.assertCountEqual(pairs, expected)

    def test_svg_layer_elevations_round_trip(self):
        step = 2**-42
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=2,
                              heights=[[1, 1], [1+2*step, 1+2*step]])
        contours = extract_contours(terrain, step, major_every=2)
        root = ET.fromstring(render_svg(terrain, contours))
        for major, name in ((False, 'minor'), (True, 'major')):
            expected = [c['level'] for c in contours if c['major'] == major]
            self.assertEqual(len(expected), 1)
            group = root.find(f"{{*}}g[@id='{name}']")
            self.assertEqual([float(p.get('data-elevation')) for p in group], expected)

    def test_boundary_endpoints_are_sampleable(self):
        for along_x in (True, False):
            with self.subTest(along_x=along_x):
                heights = [[z if along_x else x for x in range(7)] for z in range(7)]
                width, depth = (12.8, 6) if along_x else (6, 12.8)
                terrain = Heightfield(width=width, depth=depth, resolution=7,
                                      elevation=6, heights=heights)
                line, = [c for c in extract_contours(terrain, 3) if c['level'] == 3]
                points = line['points']
                for sign, (x, y, z) in ((-1, points[0]), (1, points[-1])):
                    self.assertEqual(terrain.sample(x, z)['height'], y)
                    self.assertEqual(x if along_x else z, sign * 6.4)

    def test_rounded_corner_point_is_omitted(self):
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=10,
                              heights=[[1 + 2**-52, -10], [-10, -10]])
        contours = extract_contours(terrain, 1)
        with self.subTest(output='meters'):
            self.assertEqual([c['level'] for c in contours], list(range(-9, 1)))
        with self.subTest(output='svg'):
            root = ET.fromstring(render_svg(terrain, contours))
            self.assertIsNone(root.find(".//{*}path[@data-elevation='1']"))

    def test_collapsed_segment_keeps_its_neighbors_connected(self):
        heights = [[2 if x and z else -10 for x in range(4)] for z in range(4)]
        heights[1][1] = 1 + 2**-52
        terrain = Heightfield(width=6, depth=6, resolution=4, elevation=10,
                              heights=heights)
        line, = [c for c in extract_contours(terrain, 1) if c['level'] == 1]
        points = line['points']
        self.assertEqual(points.count([-1, 1, -1]), 1)
        self.assertEqual(points[0][2], 3)
        self.assertEqual(points[-1][0], 3)

    def test_crossing_just_off_even_grid_midpoint(self):
        terrain = Heightfield(width=2, depth=4, resolution=2, elevation=2,
                              heights=[[-1, 1 + 2**-52]] * 2)
        line, = extract_contours(terrain, 2)
        self.assertEqual(line['points'], [[-2**-53, 0, -2], [-2**-53, 0, 2]])

    def test_even_grid_corner_crossings_survive_extraction_and_svg(self):
        epsilon = 2**-52
        inner = math.nextafter(1.0, 0.0)
        for peak, base, interval in (
            (1 + epsilon, -4, 1),
            # The span rounds from 8 - epsilon to 8, putting the
            # approximate crossing exactly halfway between floats.
            (1 + 3*epsilon, -7 + 4*epsilon, 1 + 2*epsilon),
        ):
            for sign in (1, -1):
                # Mirror the corner and invert the heights to exercise both
                # edge directions at positive and negative levels.
                heights = [[base * sign] * 2 for _ in range(2)]
                corner = 0 if sign == 1 else 1
                heights[corner][corner] = sign * peak
                terrain = Heightfield(width=2, depth=2, resolution=2, elevation=7,
                                      heights=heights)
                level = sign * interval
                lines = [c for c in extract_contours(terrain, interval) if c['level'] == level]
                expected = [(-sign, -sign * inner), (-sign * inner, -sign)]
                with self.subTest(level=level, output='meters'):
                    self.assertEqual(len(lines), 1)
                    self.assertCountEqual([(x, z) for x, _, z in lines[0]['points']], expected)
                with self.subTest(level=level, output='svg'):
                    root = ET.fromstring(render_svg(terrain, lines))
                    paths = root.findall('.//{*}path')
                    self.assertEqual(len(paths), 1)
                    tokens = paths[0].get('d').split()
                    self.assertEqual(tokens[::3], ['M', 'L'])
                    self.assertCountEqual([(float(x), float(z))
                                           for x, z in zip(tokens[1::3], tokens[2::3])], expected)

    def test_tiny_centered_rings_survive_extraction_and_svg(self):
        epsilon = 2**-52
        for peak, size, interval, level, radius in (
            (1 + epsilon, 2, 1, 1, epsilon / 5),
            # Dividing by the height span first rounds the fraction to
            # zero or to a single subnormal unit, respectively.
            (2**-1073, 8, 5, 0, 2**-1073),
            (3 * 2**-1074, 8, 5, 0, 3 * 2**-1074),
        ):
            expected = {(-radius, 0), (radius, 0), (0, -radius), (0, radius)}
            for sign in (1, -1):
                heights = [[-4 * sign] * 3 for _ in range(3)]
                heights[1][1] = sign * peak
                terrain = Heightfield(width=size, depth=size, resolution=3, elevation=4,
                                      heights=heights)
                contours = extract_contours(terrain, interval)
                rings = [c for c in contours if c['level'] == sign * level]
                with self.subTest(peak=sign * peak, output='meters'):
                    self.assertEqual(len(rings), 1)
                    points = rings[0]['points']
                    self.assertEqual(len(points), 5)
                    self.assertEqual(points[0], points[-1])
                    self.assertEqual({(x, z) for x, _, z in points}, expected)
                with self.subTest(peak=sign * peak, output='svg'):
                    root = ET.fromstring(render_svg(terrain, rings))
                    paths = root.findall('.//{*}path')
                    self.assertEqual(len(paths), 1)
                    tokens = paths[0].get('d').split()
                    self.assertEqual(tokens[::3], ['M', 'L', 'L', 'L', 'Z'])
                    self.assertEqual({(float(x), float(z))
                                      for x, z in zip(tokens[1::3], tokens[2::3])}, expected)

    def test_svg_preserves_narrow_ridge_and_bounds(self):
        peak = 1 + 2**-42
        terrain = Heightfield(width=2, depth=peak, resolution=3, elevation=2,
                              heights=[[0, peak, 0]] * 3)
        contours = extract_contours(terrain, 1)
        root = ET.fromstring(render_svg(terrain, contours))
        xs = [float(p.get('d').split()[1]) for p in root.findall('.//{*}path')]
        self.assertEqual(xs, [c['points'][0][0] for c in contours])
        self.assertEqual(list(map(float, root.get('viewBox').split())), [-1, -peak / 2, 2, peak])

    def test_cone_rings_and_svg(self):
        n = 41
        heights = [[max(0, 8 - math.hypot(x - 20, z - 20) * .5)
                    for x in range(n)] for z in range(n)]
        terrain = Heightfield(width=20, depth=20, resolution=n, elevation=8, heights=heights)
        contours = extract_contours(terrain, 1, major_every=2)
        for level in range(1, 8):
            lines = [c for c in contours if c['level'] == level]
            self.assertEqual(len(lines), 1)
            points = lines[0]['points']
            self.assertEqual(points[0], points[-1])
            for x, y, z in points:
                self.assertEqual(y, level)
                self.assertLessEqual(abs(math.hypot(x, z) - (8-level)), .25)
            self.assertEqual(lines[0]['major'], level % 2 == 0)
        root = ET.fromstring(render_svg(terrain, contours))
        ns = {'s': 'http://www.w3.org/2000/svg'}
        layers = {g.get('id'): g for g in root.findall('s:g', ns)}
        self.assertEqual(set(layers), {'major', 'minor'})
        self.assertNotEqual(layers['major'].get('stroke-width'), layers['minor'].get('stroke-width'))
        self.assertTrue(layers['major'].findall('s:path', ns))
        self.assertTrue(layers['minor'].findall('s:path', ns))

    def test_plane_exact_vertices_and_boundaries(self):
        n = 5
        terrain = Heightfield(width=8, depth=4, resolution=n, elevation=8,
                              heights=[[x + z for x in range(n)] for z in range(n)])
        lines = [c for c in extract_contours(terrain, 2) if c['level'] == 4]
        self.assertEqual(len(lines), 1)
        points = lines[0]['points']
        self.assertEqual(len(points), len(set(map(tuple, points))))
        self.assertEqual(points[0][0], -4)
        self.assertEqual(points[-1][0], 4)
        self.assertTrue(all(abs(x / 2 + z + 4 - y) < 1e-10 for x, y, z in points))

    def test_saddle_is_deterministic_and_limits_are_enforced(self):
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=1,
                              heights=[[1, -1], [-1, 1]])
        a = extract_contours(terrain, .5)
        self.assertEqual(a, extract_contours(terrain, .5))
        self.assertEqual(len([c for c in a if c['level'] == 0]), 2)
        for interval in (0, -1, float('nan'), 1e-12):
            with self.assertRaises(ValueError):
                extract_contours(terrain, interval)
        with self.assertRaises(ValueError):
            extract_contours(terrain, .5, major_every=0)
        with self.assertRaises(ValueError):
            extract_contours(terrain, .5, max_segments=1)


if __name__ == '__main__':
    unittest.main()
