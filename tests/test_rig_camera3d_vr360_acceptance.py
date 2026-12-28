"""Offline acceptance of projected stereo markers in packed RGB images."""
import json
from pathlib import Path
import sys
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_math as camera
from camera3d_stereo_math import compute_stereo_pair
import camera3d_stereo_pack as stereo_pack


class StereoSceneAcceptance(unittest.TestCase):
    def scene(self):
        optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        optics['projection'].update(shift_x=.07, shift_y=-.04)
        world = camera.world_transform({
            'translation': [3, -2, 5],
            'rotation': camera.euler_xyz([.3, -.5, .2]).tolist(),
            'scale': [1, 1, 1],
        })
        pair = compute_stereo_pair(optics, render, world, .3, 4)
        width, height = render['width'], render['height']
        # Distinct colors and image locations let us recover each marker by value.
        markers = {
            'near': ((255, 0, 0), (-.4, .35, 2)),
            'plane': ((0, 255, 0), (.2, 0, 4)),
            'far': ((0, 0, 255), (.8, -.5, 8)),
        }
        images = {eye: Image.new('RGB', (width, height)) for eye in ('left', 'right')}
        projected = {}
        for name, (color, (x, y, depth)) in markers.items():
            point = camera.camera_to_world([x, y, -depth], world)
            projected[name] = {}
            for eye in ('left', 'right'):
                view = pair[eye]
                pixel = camera.project(point, view['world'], view['projection'], width, height)['pixel']
                projected[name][eye] = pixel
                raster = tuple(round(float(v)) for v in pixel)
                self.assertTrue(0 <= raster[0] < width and 0 <= raster[1] < height)
                self.assertEqual(images[eye].getpixel(raster), (0, 0, 0))
                images[eye].putpixel(raster, color)
        return images, projected, markers, (width, height)

    def test_projection_through_packed_layouts(self):
        images, projected, markers, (width, height) = self.scene()
        # Floating-point geometry is checked separately from integer raster positions.
        for name in markers:
            left, right = projected[name]['left'], projected[name]['right']
            self.assertAlmostEqual(left[1], right[1], places=9)
        self.assertAlmostEqual(projected['plane']['left'][0], projected['plane']['right'][0], places=9)
        continuous = {name: p['left'][0] - p['right'][0] for name, p in projected.items()}
        self.assertGreater(continuous['near'], 0)
        self.assertLess(continuous['far'], 0)

        for mode, offset in (('sbs', (width, 0)), ('tb', (0, height))):
            for order in ('left-first', 'right-first'):
                with self.subTest(mode=mode, order=order):
                    packed = stereo_pack.pack(images['left'], images['right'], mode=mode, order=order)
                    self.assertEqual(packed.size, (width + offset[0], height + offset[1]))
                    first = 'left' if order == 'left-first' else 'right'
                    recovered = {name: {} for name in markers}
                    # Search actual output pixels, then remove each layout's offset.
                    for name, (color, _) in markers.items():
                        found = [(x, y) for y in range(packed.height) for x in range(packed.width)
                                 if packed.getpixel((x, y)) == color]
                        self.assertEqual(len(found), 2)
                        for x, y in found:
                            second = x >= width if mode == 'sbs' else y >= height
                            eye = ('right' if first == 'left' else 'left') if second else first
                            recovered[name][eye] = (x - (offset[0] if second else 0),
                                                    y - (offset[1] if second else 0))
                        for eye in ('left', 'right'):
                            for actual, precise in zip(recovered[name][eye], projected[name][eye]):
                                self.assertLessEqual(abs(actual - precise), .5 + 1e-9)
                        self.assertEqual(recovered[name]['left'][1], recovered[name]['right'][1])
                    disparity = {name: p['left'][0] - p['right'][0] for name, p in recovered.items()}
                    self.assertEqual(disparity['plane'], 0)
                    self.assertGreater(disparity['near'], 0)
                    self.assertLess(disparity['far'], 0)
                    # Each rounded coordinate contributes at most half a pixel of error.
                    for name in markers:
                        self.assertLessEqual(abs(disparity[name] - continuous[name]), 1 + 1e-9)
                    repeat_images, _, _, _ = self.scene()
                    repeat = stereo_pack.pack(repeat_images['left'], repeat_images['right'], mode=mode, order=order)
                    self.assertEqual(packed.tobytes(), repeat.tobytes())


if __name__ == '__main__':
    unittest.main()
