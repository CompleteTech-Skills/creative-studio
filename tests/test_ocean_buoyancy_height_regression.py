import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ocean_buoyancy import hydrostatics


def rectangular_box():
    # z is vertical; the base is at z=2 and the top at z=8.
    vertices = [(x, y, z) for x, y, z in (
        (1, -2, 2), (5, -2, 2), (5, 1, 2), (1, 1, 2),
        (1, -2, 8), (5, -2, 8), (5, 1, 8), (1, 1, 8),
    )]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
             (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return vertices, faces


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


class OceanBuoyancyHeightRegressionTests(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected):
        self.assertEqual(len(actual), 3)
        for component, value in zip(actual, expected):
            self.assertAlmostEqual(component, value, delta=1e-10 * max(1, abs(value)))

    def test_rectangular_box_at_interior_waterlines_and_full_boundary(self):
        vertices, faces = rectangular_box()
        reversed_faces = [face[::-1] for face in faces]
        density, gravity = 997.0, 9.73
        center_of_mass = (2.0, -1.5, 4.0)
        footprint = (5 - 1) * (1 - (-2))

        for level in (3.25, 5.5, 7.75, 8.0):
            with self.subTest(water_level=level):
                height = level - 2
                volume = footprint * height
                cob = (3.0, -0.5, 2 + height / 2)
                force = (0.0, 0.0, density * gravity * volume)
                arm = tuple(c - m for c, m in zip(cob, center_of_mass))
                torque = cross(arm, force)

                expected = (volume, cob, force, torque)
                for winding in (faces, reversed_faces):
                    result = hydrostatics(
                        vertices, winding, level, density, center_of_mass, gravity=gravity)
                    self.assertAlmostEqual(result.volume, volume,
                                           delta=1e-10 * max(1, volume))
                    self.assertVectorAlmostEqual(result.center_of_buoyancy, cob)
                    self.assertVectorAlmostEqual(result.force, force)
                    self.assertVectorAlmostEqual(result.torque, torque)


if __name__ == '__main__':
    unittest.main()
