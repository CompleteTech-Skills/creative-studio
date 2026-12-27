"""Offline tracing contracts for existing binary component masks."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from PIL import Image
import vector_svg
import vector_svg_trace as trace


def mask(rows):
    image = Image.new('L', (len(rows[0]), len(rows)))
    image.putdata([255 if cell == '#' else 0 for row in rows for cell in row])
    return image


def distance(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    t = max(0, min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy))) if dx or dy else 0
    return math.hypot(p[0]-a[0]-t*dx, p[1]-a[1]-t*dy)


def samples(segments):
    for a, b in segments:
        n = max(1, math.ceil(math.dist(a, b)*4))
        for i in range(n+1):
            yield (a[0]+(b[0]-a[0])*i/n, a[1]+(b[1]-a[1])*i/n)


def boundary(image):
    w, h = image.size
    pixels = image.load()
    edges = []
    for y in range(h):
        for x in range(w):
            if pixels[x, y]:
                for dx, dy, a, b in ((0,-1,(x,y),(x+1,y)),(1,0,(x+1,y),(x+1,y+1)),
                                     (0,1,(x+1,y+1),(x,y+1)),(-1,0,(x,y+1),(x,y))):
                    if not (0 <= x+dx < w and 0 <= y+dy < h) or not pixels[x+dx,y+dy]:
                        edges.append((a,b))
    return edges


class TraceTests(unittest.TestCase):
    def test_layers_geometry_and_topology(self):
        fixtures = [
            ('border', ['###....','###....','.......','.......','.......','.......','.......'], 1),
            ('diagonal', ['#......','.#.....','.......','.......','.......','.......','.......'], 2),
            ('islands', ['##.....','##..##.','....##.','.......','.......','.......','.......'], 2),
            ('hole', ['.......','.#####.','.#...#.','.#...#.','.#...#.','.#####.','.......'], 2),
            ('empty', ['.......']*7, 0),
        ]
        images = [(name, mask(rows)) for name, rows, _ in fixtures]
        output = trace.trace_svg(images, epsilon_px=1.0)
        self.assertEqual(output, trace.trace_svg(images, epsilon_px=1.0))
        doc = vector_svg.parse_svg(output)
        self.assertEqual(doc.view_box, (0, 0, 7, 7))
        self.assertEqual([layer.id for layer in doc.layers], [x[0] for x in fixtures])
        self.assertFalse(doc.unsupported)
        for layer, (_, image), (_, _, count) in zip(doc.layers, images, fixtures):
            paths = layer.node.subpaths
            self.assertEqual(len(paths), count)
            self.assertTrue(all(path.closed for path in paths))
            actual = []
            for path in paths:
                points = [path.start] + [seg[-1] for seg in path.segments]
                actual.extend(zip(points, points[1:] + points[:1]))
            expected = boundary(image)
            if expected:
                for source, target in ((expected, actual), (actual, expected)):
                    self.assertLessEqual(max(min(distance(p, a, b) for a, b in target) for p in samples(source)), 1.5)
        rendered = vector_svg.rasterize(doc, 'hole')
        self.assertEqual(rendered.getpixel((3,3))[3], 0)
        self.assertGreater(rendered.getpixel((1,1))[3], 0)

    def test_large_epsilon_preserves_small_holes_and_islands(self):
        image = mask(['########..#', '#......#...', '#.####.#...', '#.#..#.#...',
                      '#.####.#...', '#......#...', '########...'])
        doc = vector_svg.parse_svg(trace.trace_svg([('cutout', image)], epsilon_px=1000))
        self.assertEqual(len(doc.layers[0].node.subpaths), 5)
        rendered = vector_svg.rasterize(doc, 'cutout')
        for x, y in ((1, 1), (3, 3), (9, 0)):
            self.assertLess(rendered.getpixel((x, y))[3], 128)
        self.assertGreater(rendered.getpixel((10, 0))[3], 0)

    def test_validation_and_budgets(self):
        image = mask(['##','##'])
        for layers, epsilon in [([], 0), ([('x', image), ('x', image)], 0),
                                ([('bad id', image)], 0), ([('x', image)], -1),
                                ([('x', image)], float('nan')),
                                ([('x', image), ('y', mask(['#']))], 0)]:
            with self.subTest(layers=layers, epsilon=epsilon), self.assertRaises(ValueError):
                trace.trace_svg(layers, epsilon_px=epsilon)
        for limit in ('pixels', 'work', 'vertices'):
            with self.subTest(limit=limit), patch.dict(trace.LIMITS, {limit: 1}), self.assertRaises(ValueError):
                trace.trace_svg([('x', image)])

if __name__ == '__main__':
    unittest.main()
