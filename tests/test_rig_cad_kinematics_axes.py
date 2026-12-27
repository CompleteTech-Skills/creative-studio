import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
from cad_kinematics_axes import find_revolute_axes


def cylinder(radius, levels, center=(0, 0, 0), count=64):
    angles = np.arange(count) * (2 * np.pi / count)
    return np.array([[radius * np.cos(a) + center[0], radius * np.sin(a) + center[1],
                      z + center[2]] for z in levels for a in angles])


def mesh(name, vertices):
    return Mesh(name, vertices, np.empty((0, 3), dtype=int))


def fixture(short=False, eccentric=0):
    # Two separated clevis ears and an overlapping pin, in metres.
    levels = [-.006, -.004, .004, .006] if short else [-.03, -.02, .02, .03]
    pin_levels = [-.007, 0, .007] if short else [-.035, 0, .035]
    clevis = np.concatenate([cylinder(.01, levels), cylinder(.02, levels)])
    pin = cylinder(.0098, pin_levels, (eccentric, 0, 0))
    axis = np.array([.3, -.4, .866025403784]); axis /= np.linalg.norm(axis)
    u = np.cross(axis, [0, 1, 0]); u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    rot = np.column_stack((u, v, axis))
    origin = np.array([.42, -.17, .31])
    return Geometry([mesh('clevis', clevis @ rot.T + origin),
                     mesh('pin', pin @ rot.T + origin)]), axis, origin


class AxisTests(unittest.TestCase):
    def test_rotated_translated_clevis_and_short_wide(self):
        for short in (False, True):
            geometry, axis, origin = fixture(short)
            result = find_revolute_axes(geometry)
            self.assertEqual(len(result), 1)
            joint = result[0]
            self.assertEqual(joint['parts'], ['clevis', 'pin'])
            direction = np.array(joint['axis_direction'])
            self.assertAlmostEqual(np.linalg.norm(direction), 1)
            self.assertGreaterEqual(direction[np.argmax(abs(direction))], 0)
            self.assertGreater(abs(direction @ axis), np.cos(np.deg2rad(1)))
            delta = np.array(joint['axis_point']) - origin
            self.assertLess(np.linalg.norm(np.cross(delta, axis)), .001)
            self.assertLess(joint['rms_residual_m'], .001)
            self.assertEqual(joint['evidence']['source'], 'geometry-fit')
            self.assertEqual(joint['uncertainties'][0]['resolution'], 'pending')
            self.assertEqual(joint, find_revolute_axes(geometry)[0])

    def test_flat_eccentric_and_sparse_are_rejected(self):
        geometry, _, _ = fixture(eccentric=.004)
        self.assertEqual(find_revolute_axes(geometry), [])
        flat = cylinder(.01, [0])
        self.assertEqual(find_revolute_axes(Geometry([mesh('a', flat), mesh('b', flat)])), [])
        sparse = cylinder(.01, [-.01, .01], count=3)
        self.assertEqual(find_revolute_axes(Geometry([mesh('a', sparse), mesh('b', sparse)])), [])

    def test_limits_and_distant_parts(self):
        geometry, _, _ = fixture()
        geometry.meshes.append(mesh('distant', geometry.meshes[1].positions + 10))
        self.assertEqual(len(find_revolute_axes(geometry)), 1)
        self.assertEqual(find_revolute_axes(geometry, max_pairs=0), [])
        with self.assertRaises(ValueError):
            find_revolute_axes(geometry, max_vertices=7)


if __name__ == '__main__':
    unittest.main()
