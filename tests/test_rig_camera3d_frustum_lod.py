"""Offline frame selection over Camera3D optics and Scene3D world boxes."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import camera3d_frustum_lod as lod


def box(x0, y0, z0, x1, y1, z1):
    return {'minimum': [x0, y0, z0], 'maximum': [x1, y1, z1]}


class FrustumLODTests(unittest.TestCase):
    def setUp(self):
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        self.render.update(width=720, height=480, max_pixels=1000000)
        self.world = np.eye(4)

    def select(self, boxes, shadows=frozenset()):
        return lod.select_frame(self.optics, self.render, self.world, boxes, shadow_casters=shadows)

    def test_perspective_distance_and_culling(self):
        boxes = {str(z): box(-1, -1, -z-0.01, 1, 1, -z) for z in (1, 10, 100)}
        boxes.update(behind=box(-1, -1, 1, 1, 1, 2),
                     side=box(100, 0, -2, 101, 1, -1),
                     high=box(0, 100, -2, 1, 101, -1),
                     edge=box(.3, -.1, -1, .5, .1, -.9))
        result = self.select(boxes, {'behind'})
        self.assertEqual([result[str(z)]['lod'] for z in (1, 10, 100)], ['LOD0', 'LOD1', 'LOD2'])
        self.assertEqual(result['behind'], {'visible': False, 'screen_height_px': 0.0, 'lod': 'shadow-only'})
        self.assertEqual(result['side']['lod'], 'culled')
        self.assertFalse(result['high']['visible'])
        self.assertTrue(result['edge']['visible'])
        self.assertEqual(list(result), sorted(boxes))

    def test_orthographic_exact_thresholds_and_clipping(self):
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=512,
            shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        # 512 pixel image and 512 m gate give exactly one pixel per meter.
        self.render['height'] = 512
        boxes = {str(h): box(-1, -h/2, -2, 1, h/2, -1) for h in (63, 64, 255)}
        result = self.select(boxes)
        self.assertEqual([result[str(h)]['lod'] for h in (63, 64, 255)], ['LOD2', 'LOD1', 'LOD1'])
        self.render['height'] = 512
        self.optics['projection']['orthographic_height_m'] = 512
        result = self.select({'threshold': box(-1, -128, -2, 1, 128, -1)})
        self.assertEqual(result['threshold']['screen_height_px'], 256)
        self.assertEqual(result['threshold']['lod'], 'LOD0')
        result = self.select({'clip': box(-1, -400, -2, 1, 400, -1)})
        self.assertEqual(result['clip']['screen_height_px'], 512)

    def test_translated_thresholds_and_values_below(self):
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=15,
            shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        for pixels, expected, lower in ((64, 'LOD1', 'LOD2'), (256, 'LOD0', 'LOD1')):
            for y in ((-5.5, -5, 0) if pixels == 64 else (-5.5, -5, -4)):
                with self.subTest(pixels=pixels, y=y):
                    height_m = pixels / 32
                    result = self.select({'exact': box(-1, y, -2, 1, y + height_m, -1),
                                          'below': box(-1, y, -2, 1, y + height_m - 0.00001, -1)})
                    self.assertEqual(result['exact']['lod'], expected)
                    self.assertEqual(result['below']['lod'], lower)

    def test_enclosure_and_near_intersection(self):
        for projection in ('perspective', 'orthographic'):
            if projection == 'orthographic':
                self.optics['projection'] = dict(type='orthographic', orthographic_height_m=2,
                    shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
            result = self.select({'enclose': box(-2, -2, -2, 2, 2, 2),
                                  'near': box(-.2, -.2, -.2, .2, .2, 0)})
            self.assertTrue(result['enclose']['visible'])
            self.assertTrue(result['near']['visible'])
            self.assertAlmostEqual(result['enclose']['screen_height_px'], self.render['height'])

    def test_validation_and_batch_limit(self):
        with self.assertRaises(ValueError):
            self.select({str(i): box(0, 0, -2, 1, 1, -1) for i in range(lod.MAX_BATCH_SIZE + 1)})
        with self.assertRaises(ValueError):
            self.select({'x': box(1, 0, -2, 0, 1, -1)})
        with self.assertRaises(ValueError):
            self.select({'x': box(0, 0, -2, 1, 1, -1)}, {'unknown'})
        with self.assertRaises(ValueError):
            self.select({'': box(0, 0, -2, 1, 1, -1)})

    def test_delegates_rectangle_to_camera_owner(self):
        with patch('camera3d_math.project_bounds', return_value=[0, 1, 10, 65]) as project:
            result = self.select({'n': box(0, 0, -2, 1, 1, -1)})
        project.assert_called_once()
        self.assertEqual(result['n']['screen_height_px'], 64)
        self.assertEqual(result['n']['lod'], 'LOD1')


if __name__ == '__main__':
    unittest.main()
