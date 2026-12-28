from fractions import Fraction
import io
import math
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

    def test_normal_range_before_float64_conversion(self):
        normals = self.normals.astype(object)
        outside = [Fraction(2**54 + 1, 2**54)]
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            outside.append(np.nextafter(np.longdouble(1), np.longdouble(2)))
        for magnitude in outside:
            for component in (magnitude, -magnitude):
                with self.subTest(component=component):
                    self.assertEqual(abs(float(component)), 1.0)
                    normals[0, 1, 2] = component
                    with self.assertRaises(ValueError):
                        self.encode(normals=normals)

    def test_clamping_outside_depth_bounds(self):
        depth = np.array([[-2., 5., np.nan], [1.5, 1., 2.]])
        images, _ = self.encode(depth=depth)
        self.assertEqual(images['depth'].getpixel((0, 0)), (0, 0, 0, 255))
        self.assertEqual(images['depth'].getpixel((1, 0)), (255, 255, 255, 128))

    def test_finite_depth_outliers_beyond_float64(self):
        huge = 10**400
        depths = np.array([[-huge, huge, np.nan],
                           [-Fraction(huge, 3), Fraction(huge, 3), 1.5]], dtype=object)
        images, _ = self.encode(depth=depths)
        self.assertEqual(np.asarray(images['depth'])[:, :, 0].tolist(),
                         [[0, 255, 0], [0, 255, 128]])

        limit = np.finfo(np.longdouble).max
        if limit > np.finfo(np.float64).max:
            depths[0, :2] = [-limit, limit]
            images, _ = self.encode(depth=depths)
            self.assertEqual(images['depth'].getpixel((0, 0)), (0, 0, 0, 255))
            self.assertEqual(images['depth'].getpixel((1, 0)), (255, 255, 255, 128))

    def test_nonfinite_depth_is_rejected_before_clamping(self):
        depths = self.depth.astype(object)
        for sample in (math.inf, -math.inf, np.longdouble('inf'), np.longdouble('nan')):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                depths[0, 0] = sample
                self.encode(depth=depths)

    def test_subnormal_depth_interval_preserves_midpoint(self):
        depths = self.depth.astype(object)
        depths[0, 0] = Fraction(1, 2**1075)
        images, _ = self.encode(depth=depths, z_min_m=0, z_max_m=math.ulp(0.0))
        self.assertEqual(images['depth'].getpixel((0, 0)), (128, 128, 128, 255))

    def test_unrepresentable_depth_bounds_and_span_raise_value_error(self):
        for near, far in ((0, 10**400), (-10**308, 10**308), (-1e308, 1e308)):
            with self.subTest(near=near), self.assertRaises(ValueError):
                self.encode(z_min_m=near, z_max_m=far)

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

        midpoint = Fraction(2**54 + 1, 2)
        for near in (2**53, float(2**53)):
            with self.subTest(near=repr(near)):
                depths[0, 0] = midpoint
                images, _ = self.encode(depth=depths, z_min_m=near, z_max_m=2**53 + 1)
                self.assertEqual(images['depth'].getpixel((0, 0)), (128, 128, 128, 255))

    def test_numpy_depth_scalars_in_object_raster(self):
        depths = self.depth.astype(object)
        for dtype in (np.float16, np.float32):
            with self.subTest(dtype=dtype):
                depths[0, 0] = dtype(1)
                images, _ = self.encode(depth=depths, z_min_m=0.99999999, z_max_m=1.00000001)
                self.assertEqual(images['depth'].getpixel((0, 0)), (128, 128, 128, 255))

        depths[0, 0] = np.int64(0)
        images, _ = self.encode(depth=depths, z_min_m=-(2**63), z_max_m=2**63)
        self.assertEqual(images['depth'].getpixel((0, 0)), (128, 128, 128, 255))

    def test_extended_precision_depth_midpoint(self):
        depths = self.depth.astype(object)
        if np.finfo(np.longdouble).nmant > 53:
            near = 2**53 + 1
            depths[0, 0] = np.longdouble(near) + np.longdouble(0.5)
            images, _ = self.encode(depth=depths, z_min_m=near, z_max_m=near + 1)
            self.assertEqual(images['depth'].getpixel((0, 0)), (128, 128, 128, 255))

    def test_numpy_float_bound_preserves_adjacent_integer(self):
        near = 2**53
        images, _ = self.encode(depth=[[near + 1] * 3] * 2,
                                z_min_m=np.float64(near), z_max_m=near + 1)
        self.assertEqual(images['depth'].getpixel((0, 0)), (255, 255, 255, 255))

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
