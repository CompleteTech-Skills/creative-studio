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
