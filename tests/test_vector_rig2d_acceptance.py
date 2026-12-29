"""Offline acceptance of the multi-DPI bake to nine-slice handoff."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from vector_multidpi_bake import bake_multidpi
from vector_nineslice import stretch


WIDTH, HEIGHT = 24, 18
MARGINS = (5, 4, 6, 5)  # left, top, right, bottom, in vector units
COLORS = ('#e33b30', '#309a50', '#3769db', '#e5b52c')


def rectangle(name, bounds, color):
    x0, y0, x1, y1 = bounds
    vertices = []
    for point in ([x0, y0], [x1, y0], [x1, y1], [x0, y1]):
        vertices.append(dict(point=point, handle_in=point, handle_out=point, mode='corner'))
    return dict(id=name, bone='frame', svg_id=None,
                outline=[dict(closed=True, vertices=vertices)],
                fill=dict(color=color, opacity=1, rule='nonzero'), stroke=None)


def dialogue_frame():
    rig = json.loads((ROOT / 'examples/vector-rig2d/mascot.rig.json').read_text(encoding='utf-8'))
    rig['view_box'] = [0, 0, WIDTH, HEIGHT]
    rig['bones'] = [dict(id='frame', parent=None, svg_id=None, matrix=[1, 0, 0, 1, 0, 0],
                         pivot=[0, 0], pivot_source='authored')]
    # A one-unit transparent outer border surrounds the filled interior and edges.
    rig['paths'] = [rectangle('interior', (1, 1, 23, 17), '#26384a')]
    for name, bounds, color in zip(
            ('top-left', 'top-right', 'bottom-left', 'bottom-right'),
            ((1, 1, 5, 4), (18, 1, 23, 4), (1, 13, 5, 17), (18, 13, 23, 17)),
            COLORS):
        rig['paths'].append(rectangle(name, bounds, color))
    rig['shape_keys'] = []
    return rig


class VectorRig2dAcceptanceTests(unittest.TestCase):
    def test_baked_frames_keep_corners_and_coverage_when_stretched(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            returned = bake_multidpi(dialogue_frame(), [1, 2], root)
            manifest = json.loads((root / 'multidpi-manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest, returned)
            for scale in (1, 2):
                with self.subTest(scale=scale):
                    entry = manifest['sheets'][str(scale)]
                    self.assertEqual(entry['cell'], dict(x=0, y=0, width=WIDTH * scale,
                                                         height=HEIGHT * scale))
                    with Image.open(root / entry['file']) as image:
                        baked = image.convert('RGBA')
                    self.assertEqual(baked.size, (WIDTH * scale, HEIGHT * scale))
                    # Check placement against the original vector coordinates, independently
                    # of comparing the output with the baked image.
                    for (x, y), color in zip(((2, 2), (20, 2), (2, 15), (20, 15)), COLORS):
                        self.assertEqual(baked.getpixel((x * scale, y * scale)),
                                         tuple(bytes.fromhex(color[1:])) + (255,))
                    self.assertEqual(baked.getpixel((0, 0))[3], 0)
                    self.assertEqual(baked.getpixel((12 * scale, 9 * scale)), (38, 56, 74, 255))
                    margins = tuple(value * scale for value in MARGINS)
                    left, top, right, bottom = margins
                    sw, sh = baked.size
                    source_corners = ((0, 0, left, top), (sw-right, 0, sw, top),
                                      (0, sh-bottom, left, sh), (sw-right, sh-bottom, sw, sh))
                    for width, height in ((48 * scale, 20 * scale), (28 * scale, 42 * scale)):
                        with self.subTest(size=(width, height)):
                            output = stretch(baked, margins, (width, height))
                            self.assertEqual(output.size, (width, height))
                            dest_corners = ((0, 0, left, top), (width-right, 0, width, top),
                                            (0, height-bottom, left, height),
                                            (width-right, height-bottom, width, height))
                            for source, dest in zip(source_corners, dest_corners):
                                self.assertEqual(baked.crop(source).tobytes(), output.crop(dest).tobytes())
                            # Sample entire central runs: the outside stays transparent, while
                            # the inset frame and its stretched interior remain opaque.
                            for x in range(left, width-right):
                                self.assertEqual(output.getpixel((x, 0))[3], 0)
                                for y in (scale, height // 2, height - 2 * scale):
                                    self.assertEqual(output.getpixel((x, y)), (38, 56, 74, 255))
                            for y in range(top, height-bottom):
                                self.assertEqual(output.getpixel((0, y))[3], 0)
                                for x in (scale, width // 2, width - 2 * scale):
                                    self.assertEqual(output.getpixel((x, y)), (38, 56, 74, 255))


if __name__ == '__main__':
    unittest.main()
