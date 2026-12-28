"""Offline acceptance of the traced SVG to 2D decomposition pipeline."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from character_decomposition import load_decomposition, recompose, validate_decomposition
import vector_svg
import vector_svg_decomp
import vector_svg_trace


SIZE = (17, 12)


def mask_rect(x0, y0, rows):
    image = Image.new('L', SIZE)
    for y, row in enumerate(rows, y0):
        for x, value in enumerate(row, x0):
            if value == '#':
                image.putpixel((x, y), 255)
    return image


def alpha_image(x0, y0, rows):
    """Hand-specified expected coverage, independent of the SVG renderer."""
    image = Image.new('RGBA', SIZE)
    for y, row in enumerate(rows, y0):
        for x, alpha in enumerate(row, x0):
            image.putpixel((x, y), (0, 0, 0, alpha))
    return image


class TracedSvgAcceptanceTests(unittest.TestCase):
    def test_trace_reopen_and_decompose(self):
        layers = [
            ('torso', mask_rect(2, 5, ['######'] * 5)),
            ('head', mask_rect(3, 2, ['####'] * 5)),
            ('badge', mask_rect(11, 3, ['#####', '#...#', '#...#', '#...#', '#####'])),
        ]
        # Marching-square corners cover 7/8 of an outside pixel and 1/8
        # of an inside-hole corner. The renderer quantizes these to 223/32.
        expected_layers = {
            'torso': alpha_image(2, 5, [[223, 255, 255, 255, 255, 223]]
                                 + [[255] * 6] * 3
                                 + [[223, 255, 255, 255, 255, 223]]),
            'head': alpha_image(3, 2, [[223, 255, 255, 223]]
                                + [[255] * 4] * 3 + [[223, 255, 255, 223]]),
            'badge': alpha_image(11, 3, [[223, 255, 255, 255, 223],
                                         [255, 32, 0, 32, 255],
                                         [255, 0, 0, 0, 255],
                                         [255, 32, 0, 32, 255],
                                         [223, 255, 255, 255, 223]]),
        }
        flattened = Image.new('RGBA', SIZE)
        for name, _ in layers:
            flattened.alpha_composite(expected_layers[name])

        svg_bytes = vector_svg_trace.trace_svg(layers, epsilon_px=0)
        document = vector_svg.parse_svg(svg_bytes)
        self.assertEqual([layer.id for layer in document.layers], [name for name, _ in layers])
        self.assertFalse(document.unsupported)
        for name, _ in layers:
            self.assertEqual(vector_svg.rasterize(document, name).tobytes(), expected_layers[name].tobytes())
        self.assertEqual(vector_svg.rasterize(document).tobytes(), flattened.tobytes())
        self.assertEqual(flattened.getpixel((13, 5)), (0, 0, 0, 0))
        self.assertEqual(flattened.getpixel((11, 5)), (0, 0, 0, 255))

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'traced.svg'
            source.write_bytes(svg_bytes)
            for destination in ('first', 'second'):
                with self.subTest(destination=destination):
                    target = Path(folder) / destination
                    vector_svg_decomp.convert_svg(source, target)
                    manifest = load_decomposition(target)
                    self.assertTrue(validate_decomposition(target, manifest, write=False)['ok'])
                    self.assertEqual(manifest['extensions']['vector_svg']['sha256'],
                                     hashlib.sha256(svg_bytes).hexdigest())
                    components = {c['id']: c for c in manifest['components']}
                    self.assertEqual(set(components), {'torso', 'head', 'badge'})
                    self.assertLess(components['torso']['z_index'], components['head']['z_index'])
                    self.assertLess(components['head']['z_index'], components['badge']['z_index'])
                    for name in components:
                        with Image.open(target / components[name]['mask']['path']) as actual:
                            for y in range(SIZE[1]):
                                for x in range(SIZE[0]):
                                    candidates = [layer for layer, _ in layers
                                                  if expected_layers[layer].getpixel((x, y))[3] > 0]
                                    owner = candidates[-1] if candidates else None
                                    self.assertEqual(actual.getpixel((x, y)), 255 if name == owner else 0,
                                                     (name, x, y, owner))
                    self.assertEqual(recompose(target, manifest).tobytes(), flattened.tobytes())
                    self.assertEqual(recompose(target, manifest, visible_ids=['badge']).getpixel((13, 5))[3], 0)
                    self.assertEqual(recompose(target, manifest, visible_ids=['head']).getpixel((4, 5))[3],
                                     flattened.getpixel((4, 5))[3])
                    self.assertEqual(recompose(target, manifest, visible_ids=['torso']).getpixel((4, 5))[3], 0)


if __name__ == '__main__':
    unittest.main()
