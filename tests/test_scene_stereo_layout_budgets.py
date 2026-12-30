"""Focused acceptance coverage for panorama layout dimensions and pixel budgets."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import camera3d_stereo_contracts as contracts


def pano(layout, width, height):
    return {
        'schema_version': 1,
        'kind': 'pano360-spec',
        'layout': layout,
        'width': width,
        'height': height,
        'horizon_level_stabilization': True,
    }


class SceneStereoLayoutBudgetTests(unittest.TestCase):
    def test_layout_aspect_rules_with_complete_records(self):
        valid = (
            ('equirectangular_2_1', 200, 100),
            ('cubemap_6', 100, 100),
            ('vr180_sbs', 100, 100),
        )
        for layout, width, height in valid:
            with self.subTest(layout=layout):
                self.assertEqual(contracts.validate(pano(layout, width, height))['layout'], layout)

        invalid = (
            ('equirectangular_2_1', 201, 100),
            ('equirectangular_2_1', 200, 99),
            ('cubemap_6', 101, 100),
            ('cubemap_6', 100, 99),
            ('vr180_sbs', 101, 100),
            ('vr180_sbs', 100, 99),
        )
        for layout, width, height in invalid:
            with self.subTest(layout=layout, width=width, height=height):
                with self.assertRaises(ValueError):
                    contracts.validate(pano(layout, width, height))

    def test_aggregate_pixel_budget_boundaries_per_layout(self):
        # The limit is counted before packing: 1 equirectangular image,
        # 6 cube faces, and 2 VR180/stereo views.
        cases = (
            ('equirectangular_2_1', 16384, 8192, 1, 134217728),
            ('cubemap_6', 6688, 6688, 6, 268376064),
            ('vr180_sbs', 11585, 11585, 2, 268424450),
            ('stereo_sbs', 16384, 8192, 2, 268435456),
        )
        for layout, width, height, views, aggregate in cases:
            with self.subTest(layout=layout, aggregate=aggregate):
                self.assertEqual(width * height * views, aggregate)
                self.assertLessEqual(aggregate, contracts.MAX_PIXELS)
                contracts.validate(pano(layout, width, height))

        rejected = (
            ('cubemap_6', 6689, 6689),
            ('vr180_sbs', 11586, 11586),
        )
        for layout, width, height in rejected:
            with self.subTest(layout=layout, width=width):
                with self.assertRaises(ValueError):
                    contracts.validate(pano(layout, width, height))

    def test_stereo_sbs_aspect_is_checked_even_when_budget_fits(self):
        contracts.validate(pano('stereo_sbs', 200, 100))
        self.assertLess(201 * 100 * 2, contracts.MAX_PIXELS)
        with self.assertRaises(ValueError):
            contracts.validate(pano('stereo_sbs', 201, 100))


if __name__ == '__main__':
    unittest.main()
