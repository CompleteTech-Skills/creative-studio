import io
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bridge_2d3d_passes import encode_passes


class PassTests(unittest.TestCase):
    def setUp(self):
        self.color = Image.new('RGBA', (3, 2))
        self.color.putdata([(1, 2, 3, a) for a in (255, 128, 0, 1, 255, 255)])
        # Camera looks down -Z; a surface facing the camera points along +Z.
        self.normals = np.array([[[1, 0, 0], [0, 1, 0], [float('nan'), 0, 0]],
                                 [[0, 0, 1], [-1, 0, 0], [0, 0, -1]]], dtype=float)
        self.depth = np.array([[1., 2., np.nan], [1.5, 1., 2.]])
        self.slots = np.array([[0, 1, -1], [1, 0, 1]])
        self.palette = {0: (255, 10, 20), 1: (10, 20, 255)}

    def encode(self, **changes):
        args = dict(color=self.color, normals=self.normals, depth=self.depth,
                    material_indices=self.slots, palette=self.palette, z_min_m=1., z_max_m=2.)
        args.update(changes)
        return encode_passes(**args)

    def test_png_round_trip_stepped_surface(self):
        images, bounds = self.encode()
        self.assertEqual(bounds, {'z_min_m': 1., 'z_max_m': 2.})
        expected = {
            'normal': [(255,128,128,255), (128,255,128,128), (128,128,255,0),
                       (128,128,255,1), (0,128,128,255), (128,128,0,255)],
            'depth': [(0,0,0,255), (255,255,255,128), (0,0,0,0),
                      (128,128,128,1), (0,0,0,255), (255,255,255,255)],
            'matid': [(255,10,20,255), (10,20,255,128), (0,0,0,0),
                      (10,20,255,1), (255,10,20,255), (10,20,255,255)],
        }
        for name, image in images.items():
            with self.subTest(name=name):
                buf = io.BytesIO()
                image.save(buf, format='PNG')
                buf.seek(0)
                with Image.open(buf) as decoded:
                    self.assertEqual(decoded.size, self.color.size)
                    self.assertEqual(list(decoded.getdata()), expected[name])

    def test_invalid_inputs(self):
        for changes in (
            {'normals': self.normals[:1]}, {'depth': self.depth[:, :2]},
            {'material_indices': self.slots[:1]}, {'z_max_m': 1.},
            {'z_max_m': float('inf')}, {'z_min_m': 3.},
            {'palette': {0: (0, 0, 0)}},
            {'depth': np.full((2, 3), np.nan)},
            {'normals': np.full((2, 3, 3), np.inf)},
            {'material_indices': np.full((2, 3), np.nan)},
            {'material_indices': np.full((2, 3), 0.5)},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.encode(**changes)

    def test_clamping_outside_depth_bounds(self):
        depth = np.array([[-2., 5., np.nan], [1.5, 1., 2.]])
        images, _ = self.encode(depth=depth)
        self.assertEqual(images['depth'].getpixel((0, 0)), (0, 0, 0, 255))
        self.assertEqual(images['depth'].getpixel((1, 0)), (255, 255, 255, 128))

    def test_large_integer_depth_bounds_preserve_endpoints(self):
        for dtype in (np.int64, np.uint64, object):
            for near in (2**53, 2**63 - 3):
                with self.subTest(dtype=dtype, near=near):
                    depths = np.array([[near, near + 1, 0],
                                       [near - 1, near + 2, near]], dtype=dtype)
                    images, bounds = self.encode(depth=depths, z_min_m=near, z_max_m=near + 1)
                    self.assertEqual(bounds, {'z_min_m': near, 'z_max_m': near + 1})
                    self.assertEqual([images['depth'].getpixel(pos)[0] for pos in
                                      ((0, 0), (1, 0), (0, 1), (1, 1))],
                                     [0, 255, 0, 255])

    def test_mixed_depth_types_preserve_large_offsets(self):
        near = 2**53 + 1
        far = float(2**53 + 4)
        depths = np.array([[near, float(2**53 + 2), 0],
                           [far, near - 1, near + 1]], dtype=object)
        images, _ = self.encode(depth=depths, z_min_m=near, z_max_m=far)
        self.assertEqual([images['depth'].getpixel(pos)[0] for pos in
                          ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1))],
                         [0, 85, 255, 0, 85])

    def test_large_adjacent_material_slots_keep_distinct_colors(self):
        for dtype in (np.int64, np.uint64, object):
            with self.subTest(dtype=dtype):
                slots = np.array([[2**53, 2**53 + 1, 0],
                                  [2**53 + 1, 2**53, 2**53 + 1]], dtype=dtype)
                palette = {2**53: (1, 2, 3), 2**53 + 1: (4, 5, 6)}
                images, _ = self.encode(material_indices=slots, palette=palette)
                self.assertEqual(images['matid'].getpixel((0, 0)), (1, 2, 3, 255))
                self.assertEqual(images['matid'].getpixel((1, 0)), (4, 5, 6, 128))

    def test_non_real_visible_samples_are_rejected(self):
        for name, source in (('normals', self.normals), ('depth', self.depth),
                             ('material_indices', self.slots)):
            for dtype in (complex, object):
                with self.subTest(name=name, dtype=dtype):
                    values = source.astype(dtype)
                    values[0, 0] = 1 + 2j
                    with self.assertRaises(ValueError):
                        self.encode(**{name: values})

    def test_non_real_transparent_samples_are_ignored(self):
        normals = self.normals.astype(object)
        depth = self.depth.astype(object)
        slots = self.slots.astype(object)
        normals[0, 2] = [1j, 2j, 3j]
        depth[0, 2] = 1j
        slots[0, 2] = 1j
        images, _ = self.encode(normals=normals, depth=depth, material_indices=slots)
        self.assertEqual(images['matid'].getpixel((2, 0)), (0, 0, 0, 0))


if __name__ == '__main__':
    unittest.main()
