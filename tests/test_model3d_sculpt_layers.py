"""Fixed-topology sculpt layer behavior against native deformation."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh, SkinWeights
from rig_skinning import deform_mesh
from sculpt_layers import SculptLayer, compose, bake_mesh, bake_morphs, grab


class SculptTests(unittest.TestCase):
    def setUp(self):
        self.mesh = Mesh('mesh', np.array([[-1., 0, 0], [1., 0, 0], [0., 0, 0], [0., 1, 0]]),
                         np.array([[0, 2, 3], [2, 1, 3]]))

    def test_zero_overlap_and_bakes(self):
        a = SculptLayer('a', [[1, 0, 0]] * 4, 0)
        b = SculptLayer('b', [[0, 2, 0]] * 4, 0)
        self.assertEqual(compose(self.mesh, [a, b]).tobytes(), self.mesh.positions.tobytes())
        a.strength = .5
        b.strength = .25
        expected = self.mesh.positions + [0.5, 0.5, 0]
        np.testing.assert_allclose(compose(self.mesh, [a, b]), expected)
        baked = bake_mesh(self.mesh, [a, b])
        np.testing.assert_allclose(baked.positions, expected)
        target = bake_morphs(self.mesh, [a, b])
        skin = SkinWeights('mesh', ['root'], np.zeros((4, 1), dtype=int), np.ones((4, 1)), np.array([np.eye(4)]))
        np.testing.assert_allclose(deform_mesh(target, skin, {'root': np.eye(4)}), expected)
        np.testing.assert_allclose(deform_mesh(target, skin, {'root': np.eye(4)}, {'a': .5, 'b': .25}), expected)
        np.testing.assert_array_equal(self.mesh.positions, [[-1,0,0],[1,0,0],[0,0,0],[0,1,0]])
        self.assertEqual(self.mesh.morphs, {})

    def test_mirrored_grab_and_centerline(self):
        delta = grab(self.mesh, [1, 0, 0], 2, [0.4, 0.2, 0], mirror=True)
        np.testing.assert_allclose(delta[0], delta[1] * [-1, 1, 1], atol=1e-6)
        self.assertEqual(delta[2, 0], 0)
        self.assertGreater(delta[2, 1], 0)
        self.assertTrue(np.all(np.isfinite(delta)))

    def test_brush_falloff_and_baked_shading(self):
        delta = grab(self.mesh, [1, 0, 0], 1, [0, 0, 0.5])
        np.testing.assert_array_equal(delta[0], [0, 0, 0])
        np.testing.assert_array_equal(delta[1], [0, 0, 0.5])
        self.mesh.attributes = {'NORMAL': np.tile([0., 0, 1], (4, 1)), 'TANGENT': np.ones((4, 4))}
        result = bake_mesh(self.mesh, [SculptLayer('grab', delta)])
        self.assertNotIn('TANGENT', result.attributes)
        self.assertIn('TANGENT', self.mesh.attributes)
        self.assertFalse(np.array_equal(result.attributes['NORMAL'], self.mesh.attributes['NORMAL']))

    def test_invalid_values_and_collisions(self):
        for layer in [SculptLayer('bad', [[0, 0, 0]], 1), SculptLayer('bad', [[float('nan'),0,0]]*4, 1),
                      SculptLayer('bad', [[1e9,0,0]]*4, 1), SculptLayer('bad', [[0,0,0]]*4, float('inf')),
                      SculptLayer('bad', [[0,0,0]]*4, 3)]:
            with self.subTest(layer=layer), self.assertRaises(ValueError): compose(self.mesh, [layer])
        self.mesh.morphs['a'] = {'POSITION': np.zeros((4, 3))}
        with self.assertRaises(ValueError): bake_morphs(self.mesh, [SculptLayer('a', np.zeros((4, 3)))])
        with self.assertRaises(ValueError): compose(self.mesh, [SculptLayer('x', np.zeros((4, 3))), SculptLayer('x', np.zeros((4, 3)))])
        with self.assertRaises(ValueError): grab(self.mesh, [0, 0, 0], 0, [1, 0, 0])


if __name__ == '__main__': unittest.main()
