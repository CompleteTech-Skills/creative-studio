"""Geometry and pixel contracts for silent frame resize operations."""
from pathlib import Path
from fractions import Fraction
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video_resize as resize


class SilentVideoResizeTests(unittest.TestCase):
    def test_fit_landscape_into_portrait_letterboxes_without_distortion(self):
        plan = resize.plan_resize((8, 4), (4, 8), 'fit')
        self.assertEqual(plan.source_rect, (0, 0, 8, 4))
        self.assertEqual(plan.destination_rect, (0, 3, 4, 5))
        image = Image.new('RGB', (8, 4), 'red')
        result, report = resize.apply_resize(image, plan, background=(0, 0, 0))
        self.assertEqual(result.size, (4, 8))
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(result.getpixel((0, 3)), (255, 0, 0))
        self.assertEqual(report['source_rect'], [0, 0, 8, 4])
        self.assertEqual(report['destination_rect'], [0, 3, 4, 5])
        self.assertEqual(report['scale_x'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(report['scale_y'], {'numerator': 1, 'denominator': 2})

    def test_fit_places_odd_padding_on_right_or_bottom(self):
        plan = resize.plan_resize((6, 4), (8, 6), 'fit')
        self.assertEqual(plan.destination_rect, (0, 0, 8, 5))
        self.assertEqual(plan.scale_x, Fraction(4, 3))
        self.assertEqual(plan.scale_y, Fraction(5, 4))
        image = Image.new('RGB', (6, 4), 'blue')
        result, report = resize.apply_resize(image, plan, background=(9, 8, 7))
        self.assertEqual(result.getpixel((0, 2)), (0, 0, 255))
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(result.getpixel((0, 5)), (9, 8, 7))
        self.assertEqual(report['scale_x'], {'numerator': 4, 'denominator': 3})
        self.assertEqual(report['scale_y'], {'numerator': 5, 'denominator': 4})

    def test_fill_uses_center_crop_and_keeps_off_center_edge_markers(self):
        image = Image.new('RGB', (8, 6), 'black')
        image.putpixel((1, 2), (255, 0, 0))
        image.putpixel((5, 2), (0, 255, 0))
        plan = resize.plan_resize((8, 6), (6, 6), 'fill')
        self.assertEqual(plan.source_rect, (1, 0, 7, 6))
        result, report = resize.apply_resize(image, plan, resample=Image.Resampling.NEAREST)
        self.assertEqual(result.getpixel((0, 2)), (255, 0, 0))
        self.assertEqual(result.getpixel((4, 2)), (0, 255, 0))
        self.assertEqual(report['source_rect'], [1, 0, 7, 6])

    def test_identity_preserve_keeps_every_pixel(self):
        image = Image.new('RGB', (4, 4))
        for y in range(4):
            for x in range(4):
                image.putpixel((x, y), (x * 31, y * 47, (x + y) * 19))
        plan = resize.plan_resize(image.size, image.size, 'preserve')
        result, report = resize.apply_resize(image, plan)
        self.assertEqual(result.get_flattened_data(), image.get_flattened_data())
        self.assertEqual(report['source_rect'], [0, 0, 4, 4])
        self.assertEqual(report['destination_rect'], [0, 0, 4, 4])

    def test_opaque_rgba_is_accepted_and_translucent_rgba_is_refused(self):
        image = Image.new('RGBA', (4, 4), (23, 47, 89, 255))
        plan = resize.plan_resize(image.size, image.size, 'preserve')
        result, _ = resize.apply_resize(image, plan)
        self.assertEqual(result.mode, 'RGBA')
        self.assertEqual(result.get_flattened_data(), image.get_flattened_data())

        image.putpixel((2, 1), (23, 47, 89, 254))
        with self.assertRaises(ValueError):
            resize.apply_resize(image, plan)

    def test_bounded_standard_resolution_plans(self):
        for size in ((1280, 720), (1920, 1080), (3840, 2160)):
            with self.subTest(size=size):
                plan = resize.plan_resize(size, size, 'preserve')
                self.assertEqual(plan.output_size, size)
                self.assertEqual(plan.source_rect, (0, 0, *size))
                self.assertEqual(plan.destination_rect, (0, 0, *size))

    def test_refuses_unrequested_stretch_and_incompatible_preserve(self):
        with self.assertRaises(ValueError):
            resize.plan_resize((8, 4), (4, 8))
        with self.assertRaises(ValueError):
            resize.plan_resize((8, 4), (4, 8), 'preserve')
        plan = resize.plan_resize((8, 4), (4, 8), 'stretch')
        self.assertEqual(plan.destination_rect, (0, 0, 4, 8))

    def test_rejects_odd_or_over_budget_output_before_allocation(self):
        accepted = resize.plan_resize((4, 4), (4096, 2160), 'fit')
        self.assertEqual(accepted.output_size, (4096, 2160))
        for size in ((5, 4), (4098, 2160), (4096, 2162)):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    resize.plan_resize((4, 4), size, 'fit')


if __name__ == '__main__':
    unittest.main()
