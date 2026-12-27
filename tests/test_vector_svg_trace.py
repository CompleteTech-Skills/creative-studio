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
    def test_generator_can_reuse_mask_between_layers(self):
        def layers():
            image = mask(['#.'])
            yield 'left', image
            image.putdata([0, 255])
            yield 'right', image

        doc = vector_svg.parse_svg(trace.trace_svg(layers()))
        self.assertEqual([layer.id for layer in doc.layers], ['left', 'right'])
        for x, layer in enumerate(doc.layers):
            path, = layer.node.subpaths
            xs = [path.start[0]] + [seg[-1][0] for seg in path.segments]
            self.assertEqual((min(xs), max(xs)), (x, x + 1))

    def test_generator_can_close_mask_after_yield(self):
        def layers():
            image = Image.new('RGBA', (1, 1), (0, 0, 0, 255))
            yield 'opaque', image
            image.close()

        doc = vector_svg.parse_svg(trace.trace_svg(layers()))
        self.assertEqual(len(doc.layers[0].node.subpaths), 1)

    def test_generator_stops_when_pixel_budget_is_exceeded(self):
        image = Image.new('L', (3, 3))

        def layers():
            yield 'first', image
            yield 'second', image
            self.fail('requested a layer after the pixel budget was exceeded')

        with patch.dict(trace.LIMITS, {'pixels': 9}):
            with self.assertRaisesRegex(ValueError, 'input pixel limit'):
                trace.trace_svg(layers())

    def test_alpha_threshold_for_straight_and_premultiplied_modes(self):
        for mode in ('RGBA', 'LA', 'RGBa', 'La'):
            for alpha in (127, 128, 255):
                with self.subTest(mode=mode, alpha=alpha):
                    pixel = (0, 0, 0, alpha) if mode in ('RGBA', 'RGBa') else (0, alpha)
                    image = Image.new(mode, (1, 1), pixel)
                    doc = vector_svg.parse_svg(trace.trace_svg([('mask', image)]))
                    self.assertEqual(len(doc.layers[0].node.subpaths), int(alpha >= 128))

    def test_component_ids_round_trip_without_collisions(self):
        image = mask(['#......', '#......', '###....', '.......',
                      '.......', '.......', '.......'])
        names = ['2nd-eye', '_trace_2nd-eye', '_trace__trace_2nd-eye',
                 'ordinary', '9' * 96]
        doc = vector_svg.parse_svg(trace.trace_svg([(name, image) for name in names]))
        ids = [layer.id for layer in doc.layers]
        self.assertEqual(ids[:2], ['_trace_2nd-eye', '_trace__trace_2nd-eye'])
        self.assertEqual(len(set(ids)), len(names))
        self.assertEqual([trace.layer_name(identifier) for identifier in ids], names)
        self.assertTrue(all(layer.node.subpaths for layer in doc.layers))
        for identifier in ('2nd-eye', '_trace_ordinary', '_trace_', 'bad id'):
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                trace.layer_name(identifier)

    def test_fragmented_masks_visit_starts_once(self):
        class CountingDict(dict):
            iterations = 0
            visited = 0

            def __iter__(self):
                type(self).iterations += 1
                for key in super().__iter__():
                    type(self).visited += 1
                    yield key

        width, height = 100, 80
        image = Image.new('L', (width, height))
        image.putdata([255 if (x + y) % 2 == 0 else 0
                       for y in range(height) for x in range(width)])
        expected = trace.trace_svg([('checker', image)])
        with patch.object(trace, 'dict', CountingDict, create=True):
            actual = trace.trace_svg([('checker', image)])
        self.assertEqual(actual, expected)
        self.assertEqual(actual.count(b'M '), width * height // 2)
        self.assertEqual(CountingDict.iterations, 1)
        self.assertEqual(CountingDict.visited, width * height * 2)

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
