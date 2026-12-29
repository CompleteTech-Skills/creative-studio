import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from demonstrate_cad_assemblies import two_stage_gear_layout
from opencad_gears import spur_pair


class TwoStageLayoutTests(unittest.TestCase):
    def test_layout_and_phased_samples(self):
        teeth = (16, 32, 20, 40)
        angles = (0.0, 0.13, -0.27, 0.13)
        layout = two_stage_gear_layout(0.002, teeth, angles, plane_spacing_m=0.01,
                                       backlash_m=0.0001, samples=8)
        pair1 = spur_pair(0.002, 16, 32, backlash_m=0.0001, samples=8)
        pair2 = spur_pair(0.002, 20, 40, backlash_m=0.0001, samples=8)
        self.assertEqual(layout['profiles'], pair1['profiles'] + pair2['profiles'])
        centers = layout['centers_m']
        self.assertEqual(centers[1][:2], centers[2][:2])
        self.assertEqual([p[2] for p in centers], [0.0, 0.0, 0.01, 0.01])
        for a, b, z1, z2 in ((centers[0], centers[1], 16, 32),
                              (centers[2], centers[3], 20, 40)):
            self.assertAlmostEqual(math.dist(a, b), 0.002 * (z1 + z2) / 2)
        self.assertAlmostEqual(layout['output_ratio'], 0.25)
        rotations = layout['rotations_rad']
        self.assertEqual(rotations[1], rotations[3])
        for angle, sample in zip(angles, rotations):
            self.assertAlmostEqual(sample[0], angle)
            self.assertAlmostEqual(sample[1], pair1['phase_rad'] + pair1['ratio'] * angle)
            self.assertAlmostEqual(sample[2], sample[1])
            self.assertAlmostEqual(sample[3], pair2['phase_rad'] + pair2['ratio'] * sample[2])
        self.assertAlmostEqual(rotations[1][3] - rotations[0][3], 0.25 * angles[1])
        self.assertEqual(layout, two_stage_gear_layout(0.002, teeth, angles, plane_spacing_m=0.01,
                                                      backlash_m=0.0001, samples=8))

    def test_invalid_gear_parameters_propagate_from_owner(self):
        for module, teeth, options in ((0, (16, 32, 20, 40), {}),
                                        (0.002, (16, 32, 2, 40), {}),
                                        (0.002, (16, 32, 20, 40), {'samples': 1}),
                                        (0.002, (16, 32, 20, 40), {'backlash_m': -1})):
            with self.subTest(module=module, teeth=teeth, options=options):
                with self.assertRaises(ValueError):
                    two_stage_gear_layout(module, teeth, [0], plane_spacing_m=0.01, **options)


if __name__ == '__main__':
    unittest.main()
