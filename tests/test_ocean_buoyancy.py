import sys
import unittest
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ocean_buoyancy import hydrostatics


def box(origin=(0, 0, 0), size=(2, 2, 2)):
    x, y, z = origin
    a, b, c = size
    vertices = [(x+i*a, y+j*b, z+k*c) for i, j, k in
                [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
             (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return vertices, faces


class HydrostaticsTests(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=9)

    def test_half_submerged_equilibrium_and_offset_torque(self):
        vertices, faces = box(origin=(-1, -1, -1))
        result = hydrostatics(vertices, faces, 0, 1000, (0, 0, 0))
        self.assertAlmostEqual(result.volume, 4)
        self.assertVectorAlmostEqual(result.center_of_buoyancy, (0, 0, -0.5))
        self.assertVectorAlmostEqual(result.force, (0, 0, 1000 * 9.81 * 4))
        self.assertAlmostEqual(result.force[2], 0.5 * 1000 * 8 * 9.81)
        self.assertVectorAlmostEqual(result.torque, (0, 0, 0))
        offset = hydrostatics(vertices, faces, 0, 1000, (0.25, 0, 0))
        self.assertVectorAlmostEqual(offset.torque, (0, 0.25 * result.force[2], 0))

    def test_translated_and_fully_submerged(self):
        vertices, faces = box((10, -7, 3), (2, 4, 6))
        partial = hydrostatics(vertices, faces, 5, 2, (10, -7, 3), gravity=10)
        self.assertAlmostEqual(partial.volume, 16)
        self.assertVectorAlmostEqual(partial.center_of_buoyancy, (11, -5, 4))
        self.assertVectorAlmostEqual(partial.force, (0, 0, 320))
        self.assertVectorAlmostEqual(partial.torque, (640, -320, 0))
        full = hydrostatics(vertices, faces, 12, 2, (11, -5, 6), gravity=10)
        self.assertAlmostEqual(full.volume, 48)
        self.assertVectorAlmostEqual(full.center_of_buoyancy, (11, -5, 6))
        self.assertVectorAlmostEqual(full.torque, (0, 0, 0))
        reverse = hydrostatics(vertices, [f[::-1] for f in faces], 12, 2, (11, -5, 6))
        self.assertAlmostEqual(reverse.volume, 48)
        self.assertVectorAlmostEqual(reverse.center_of_buoyancy, (11, -5, 6))

    def test_dry_and_waterline_touching(self):
        vertices, faces = box()
        for level in (-1, 0):
            result = hydrostatics(vertices, faces, level, 1000, (0, 0, 0))
            self.assertEqual(result.volume, 0)
            self.assertIsNone(result.center_of_buoyancy)
            self.assertEqual(result.force, (0, 0, 0))
            self.assertEqual(result.torque, (0, 0, 0))

    def test_reject_open_and_inconsistent_mesh(self):
        vertices, faces = box()
        with self.assertRaises(ValueError):
            hydrostatics(vertices, faces[:-1], 1, 1000, (0, 0, 0))
        with self.assertRaises(ValueError):
            hydrostatics(vertices, [faces[0][::-1]] + faces[1:], 1, 1000, (0, 0, 0))

    def test_tetrahedron_cut_at_sloping_faces(self):
        vertices = [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)]
        faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
        result = hydrostatics(vertices, faces, 1, 1, (0, 0, 0))
        self.assertAlmostEqual(result.volume, 7 / 6)
        self.assertVectorAlmostEqual(result.center_of_buoyancy, (15 / 28, 15 / 28, 11 / 28))

    def test_deeply_submerged_small_tetrahedron(self):
        s = 0.00009
        vertices = [(0, 0, 0), (s, 0, 0), (0, s, 0), (0, 0, s)]
        faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
        for winding in (faces, [face[::-1] for face in faces]):
            with self.subTest(winding=winding):
                at_top = hydrostatics(vertices, winding, s, 1, (0, 0, 0))
                deep = hydrostatics(vertices, winding, 10000, 1, (0, 0, 0))
                self.assertAlmostEqual(deep.volume, s**3 / 6, delta=s**3 * 1e-14)
                for value, expected, baseline in zip(
                        deep.center_of_buoyancy, (s/4, s/4, s/4),
                        at_top.center_of_buoyancy):
                    self.assertAlmostEqual(value, expected, delta=s * 1e-12)
                    self.assertAlmostEqual(value, baseline, delta=s * 1e-12)

    def test_translated_shallow_tip_preserves_volume_and_torque(self):
        offset, h = 2**27, 1e-8
        tip = (offset, offset, 0)
        vertices = [tip, (offset+1, offset, 1), (offset, offset+1, 1),
                    (offset, offset, 1)]
        faces = [(1, 2, 3), (0, 2, 1), (0, 3, 2), (0, 1, 3)]
        volume = h**3 / 6
        # The reported horizontal center rounds to the tip, but the arm is h/4.
        torque = volume * h / 4
        for winding in (faces, [face[::-1] for face in faces]):
            with self.subTest(winding=winding):
                result = hydrostatics(vertices, winding, h, 1, tip, gravity=1)
                self.assertAlmostEqual(result.volume, volume, delta=volume * 1e-12)
                x, y, z = result.center_of_buoyancy
                self.assertEqual((x, y), tip[:2])
                self.assertAlmostEqual(z, 3*h/4, delta=h * 1e-12)
                self.assertAlmostEqual(result.torque[0], torque, delta=torque * 1e-12)
                self.assertAlmostEqual(result.torque[1], -torque, delta=torque * 1e-12)

    def test_separate_shallow_tips(self):
        # Two diamond rims share edge (2, 5) above the water. A fan closes
        # the six outside edges into one shell.
        vertices = [(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, -1, 1),
                    (-1, 0, 1), (0, 1, 1), (2, 1, 1), (1, 2, 1),
                    (0.5, 0.5, 2)]
        lower = [[(2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 2, 0)],
                 [(6, 2, 1), (2, 5, 1), (5, 7, 1), (7, 6, 1)]]
        upper = [(3, 2, 8), (4, 3, 8), (5, 4, 8),
                 (7, 5, 8), (6, 7, 8), (2, 6, 8)]
        h = 2**-30
        volume = 4 * h**3 / 3
        for first in (0, 1):
            faces = lower[first] + lower[1-first] + upper
            for reverse in (False, True):
                winding = [face[::-1] if reverse else face for face in faces]
                with self.subTest(first=first, reverse=reverse):
                    result = hydrostatics(vertices, winding, h, 2, (0, 0, 0), gravity=5)
                    self.assertAlmostEqual(result.volume, volume, delta=volume * 1e-12)
                    self.assertAlmostEqual(result.force[2], 10*volume, delta=10*volume * 1e-12)
                    for actual, expected in zip(result.center_of_buoyancy,
                                                (0.5, 0.5, 3*h/4)):
                        self.assertAlmostEqual(actual, expected, delta=expected * 1e-12)
                    for actual, expected in zip(result.torque, (5*volume, -5*volume, 0)):
                        self.assertAlmostEqual(actual, expected, delta=volume * 1e-12)

    def test_shallow_tetrahedron_tip_all_face_orders_and_windings(self):
        h = 1e-8
        vertices = [(0, 0, 0), (1, 0, 1), (0, 1, 1), (0, 0, 1)]
        faces = [(1, 2, 3), (0, 2, 1), (0, 3, 2), (0, 1, 3)]
        for order in permutations(faces):
            for reverse in (False, True):
                winding = [face[::-1] if reverse else face for face in order]
                with self.subTest(order=order, reverse=reverse):
                    result = hydrostatics(vertices, winding, h, 1, (0, 0, 0))
                    self.assertAlmostEqual(result.volume, h**3 / 6, delta=h**3 * 1e-12)
                    for coordinate, expected in zip(result.center_of_buoyancy,
                                                    (h / 4, h / 4, 3 * h / 4)):
                        self.assertAlmostEqual(coordinate, expected, delta=h * 1e-12)


if __name__ == '__main__':
    unittest.main()
