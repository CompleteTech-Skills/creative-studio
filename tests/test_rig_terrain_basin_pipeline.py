"""Offline integration of thermal relaxation, drainage and contour export."""
from collections import Counter
import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_erosion import thermal_erosion
from terrain_drainage import fill_depressions, d8_flow_accumulation
from terrain_contours import extract_contours, render_svg


class BasinPipelineTest(unittest.TestCase):
    def test_relax_drain_and_export_asymmetric_basin(self):
        n, width, depth = 7, 18, 6
        z, x = np.indices((n, n))
        # Off-center ridge, tilted in both axes, with an enclosed crater.
        heights = 1 + 4 * np.exp(-((x - 3.5)**2 / 5 + (z - 2.5)**2 / 3))
        heights += .17 * x + .09 * z
        heights[3, 3] -= 3
        source = Heightfield(width=width, depth=depth, resolution=n,
                             elevation=10, heights=heights)
        dx, dz = width / (n - 1), depth / (n - 1)

        def pipeline():
            relaxed = thermal_erosion(source, 65, max_iterations=5000)
            terrain = Heightfield(width=width, depth=depth, resolution=n,
                                  elevation=10, heights=relaxed.heights)
            filled, lake = fill_depressions(terrain)
            downstream, counts = d8_flow_accumulation(filled, dx=dx, dz=dz)
            conditioned = Heightfield(width=width, depth=depth, resolution=n,
                                      elevation=10, heights=filled)
            contours = extract_contours(conditioned, .5, major_every=2)
            svg = render_svg(conditioned, contours)
            return relaxed, terrain, filled, lake, downstream, counts, contours, svg

        relaxed, terrain, filled, lake, downstream, counts, contours, svg = first = pipeline()
        self.assertTrue(relaxed.converged)
        self.assertGreater(relaxed.iterations, 0)
        np.testing.assert_array_equal(source.heights, heights)
        np.testing.assert_array_equal(terrain.heights, relaxed.heights)
        self.assertAlmostEqual(float(relaxed.heights.sum()), float(heights.sum()), places=11)
        np.testing.assert_allclose(relaxed.delta, relaxed.heights - heights)
        np.testing.assert_allclose(lake, filled - relaxed.heights)
        self.assertGreater(lake.max(), 0)
        self.assertTrue(np.all(lake >= 0))

        # Count each source cell at its eventual outlet, independently of D8 counts.
        outlets = Counter()
        for row in range(n):
            for col in range(n):
                pos, seen = (row, col), set()
                while tuple(downstream[pos]) != (-1, -1):
                    self.assertNotIn(pos, seen)
                    seen.add(pos)
                    target = tuple(downstream[pos])
                    self.assertTrue(all(0 <= i < n for i in target))
                    self.assertEqual(max(abs(target[0] - pos[0]), abs(target[1] - pos[1])), 1)
                    self.assertLessEqual(filled[target], filled[pos])
                    # On downhill cells the selected target must have the steepest
                    # physical slope, including diagonal distance on unequal axes.
                    if filled[target] < filled[pos]:
                        slope = (filled[pos] - filled[target]) / math.hypot(
                            (target[1] - pos[1]) * dx, (target[0] - pos[0]) * dz)
                        for rr in range(max(0, pos[0]-1), min(n, pos[0]+2)):
                            for cc in range(max(0, pos[1]-1), min(n, pos[1]+2)):
                                if (rr, cc) != pos:
                                    other = (filled[pos] - filled[rr, cc]) / math.hypot(
                                        (cc-pos[1])*dx, (rr-pos[0])*dz)
                                    self.assertGreaterEqual(slope + 1e-12, other)
                    pos = target
                self.assertTrue(pos[0] in (0, n-1) or pos[1] in (0, n-1))
                outlets[pos] += 1
        self.assertEqual(sum(outlets.values()), n*n)
        for outlet, total in outlets.items():
            self.assertEqual(counts[outlet], total)
        equal_spacing, _ = d8_flow_accumulation(filled)
        self.assertTrue(np.any(downstream != equal_spacing))

        conditioned = Heightfield(width=width, depth=depth, resolution=n,
                                  elevation=10, heights=filled)
        self.assertTrue(contours)
        root = ET.fromstring(svg)
        self.assertEqual(list(map(float, root.get('viewBox').split())),
                         [-width/2, -depth/2, width, depth])
        for major, name in ((False, 'minor'), (True, 'major')):
            expected = [c for c in contours if c['major'] == major]
            paths = root.findall(f"{{*}}g[@id='{name}']/{{*}}path")
            self.assertEqual(len(paths), len(expected))
            for contour, path in zip(expected, paths):
                self.assertEqual(float(path.get('data-elevation')), contour['level'])
                tokens = path.get('d').split()
                closed = tokens[-1] == 'Z'
                if closed:
                    tokens = tokens[:-1]
                self.assertEqual(tokens[::3], ['M'] + ['L'] * (len(tokens)//3 - 1))
                projected = [(float(a), float(b)) for a, b in zip(tokens[1::3], tokens[2::3])]
                points = contour['points'][:-1] if closed else contour['points']
                self.assertEqual(projected, [(p[0], p[2]) for p in points])
                for px, py, pz in contour['points']:
                    self.assertEqual(py, contour['level'])
                    self.assertLessEqual(abs(px), width/2)
                    self.assertLessEqual(abs(pz), depth/2)
                    # Contour vertices are on grid edges, where triangle sampling
                    # and marching-squares interpolation agree exactly.
                    self.assertAlmostEqual(conditioned.sample(px, pz)['height'], py, places=10)

        second = pipeline()
        np.testing.assert_array_equal(first[0].heights, second[0].heights)
        np.testing.assert_array_equal(first[0].delta, second[0].delta)
        self.assertEqual((first[0].iterations, first[0].converged, first[0].residual_slope),
                         (second[0].iterations, second[0].converged, second[0].residual_slope))
        for index in (2, 3, 4, 5):
            np.testing.assert_array_equal(first[index], second[index])
        self.assertEqual(first[6:], second[6:])


if __name__ == '__main__':
    unittest.main()
