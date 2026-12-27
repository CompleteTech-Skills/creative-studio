import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from PIL import Image
except ImportError:
    Image = None

import puppet2d_mesh as mesh


@unittest.skipIf(Image is None, 'Pillow is not installed')
class MeshTests(unittest.TestCase):
    def image(self, rows):
        image = Image.new('RGBA', (len(rows[0]), len(rows)))
        image.putdata([(20, 50, 90, 255 if c == '#' else 0) for row in rows for c in row])
        return image

    def assert_coverage(self, rows, size):
        result = mesh.build_mesh(self.image(rows), triangle_size_px=size)
        self.assertEqual(result, mesh.build_mesh(self.image(rows), triangle_size_px=size))
        vertices, triangles = result.vertices, result.triangles
        self.assertLessEqual(len(triangles), mesh.MAX_TRIANGLES)
        for tri in triangles:
            self.assertEqual(len(set(tri)), 3)
            self.assertTrue(all(0 <= i < len(vertices) for i in tri))
        # Measure exact intersection of each axis-aligned triangle pair's rectangle
        # with the pixel mask: no rectangle may cross a transparent pixel.
        self.assertEqual(len(triangles) % 2, 0)
        covered = set()
        for a, b in zip(triangles[::2], triangles[1::2]):
            pts = [vertices[i] for i in set(a + b)]
            self.assertEqual(len(pts), 4)
            x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
            y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    self.assertEqual(rows[y][x], '#')
                    self.assertNotIn((x, y), covered)
                    covered.add((x, y))
        self.assertEqual(covered, {(x, y) for y, row in enumerate(rows) for x, c in enumerate(row) if c == '#'})
        return result

    def test_ring_and_partial_cells(self):
        self.assert_coverage(['#####', '#...#', '#...#', '#...#', '#####'], 3)

    def test_islands_and_edge_cells(self):
        self.assert_coverage(['##...#', '##...#', '......', '.###..'], 4)

    def test_translucent_pixel_is_foreground(self):
        image = Image.new('RGBA', (2, 1))
        image.putpixel((1, 0), (1, 2, 3, 1))
        result = mesh.build_mesh(image, 2)
        self.assertEqual(set(result.vertices), {(1, 0), (2, 0), (2, 1), (1, 1)})

    def test_empty_and_bounds(self):
        with self.assertRaises(ValueError):
            mesh.build_mesh(self.image(['...', '...']), 2)
        with self.assertRaises(ValueError):
            mesh.build_mesh(self.image(['#']), 0)
        with self.assertRaises(ValueError):
            mesh.build_mesh(self.image(['##']), 1, max_triangles=2)



class BindingTests(unittest.TestCase):
    def test_weights_on_bone_ties_and_normalization(self):
        vertices = [(0, 0), (1, 1), (8, 4)]
        bones = [((0, 0), (0, 2)), ((2, 0), (2, 2)), ((0, 0), (0, 0)),
                 ((5, 0), (5, 2)), ((-3, 0), (-3, 2))]
        weights = mesh.bind_vertices(vertices, bones)
        self.assertEqual(weights[0], ((0, 0.5), (2, 0.5)))
        self.assertEqual([i for i, _ in weights[1]][:2], [0, 1])
        for influences in weights:
            self.assertLessEqual(len(influences), 4)
            self.assertAlmostEqual(sum(w for _, w in influences), 1)
            self.assertTrue(all(math.isfinite(w) and w > 0 for _, w in influences))
        self.assertEqual(weights, mesh.bind_vertices(vertices, bones))

    def test_invalid_bones(self):
        for bones in ([], [((0, float('nan')), (1, 2))]):
            with self.assertRaises(ValueError):
                mesh.bind_vertices([(0, 0)], bones)


if __name__ == '__main__':
    unittest.main()
