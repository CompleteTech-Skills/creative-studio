"""Signed vertex displacement visualization and encoded GLB regression tests."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from pygltflib import GLTF2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
from rig_errors import RigError
from cad_tolerance_perturb import visualize_deviation, export_deviation


class DeviationTests(unittest.TestCase):
    def setUp(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                              [1, 1, 0], [2, 0, 0]], dtype=float)
        triangles = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3]])
        self.nominal = Geometry([Mesh('part', positions, triangles)], materials=[{}])
        self.perturbed = deepcopy(self.nominal)
        self.perturbed.meshes[0].positions[:, 2] = [0, .5, -.5, 2, -2]
        self.normals = np.tile([0., 0., 1.], (5, 1))

    def test_dark_source_material_does_not_hide_exported_colors(self):
        source = {'pbrMetallicRoughness': {'baseColorFactor': [0, 0, 0, 0],
                                          'metallicFactor': 1},
                  'alphaMode': 'BLEND', 'emissiveFactor': [1, 1, 1]}
        self.perturbed.materials[0] = deepcopy(source)
        colored, _ = visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=1)
        material = colored.materials[colored.meshes[0].material]
        self.assertEqual(material['pbrMetallicRoughness']['baseColorFactor'], [1, 1, 1, 1])
        self.assertNotIn('baseColorTexture', material['pbrMetallicRoughness'])
        self.assertIn('KHR_materials_unlit', material['extensions'])
        self.assertNotIn('alphaMode', material)
        self.assertNotIn('emissiveFactor', material)
        self.assertEqual(self.perturbed.materials[0], source)
        with tempfile.TemporaryDirectory() as tmp:
            export_deviation(self.nominal, self.perturbed, self.normals, Path(tmp) / 'export', scale_m=1)
            gltf = GLTF2().load(str(Path(tmp) / 'export' / 'model.glb'))
            primitive = gltf.meshes[0].primitives[0]
            exported = gltf.materials[primitive.material]
            self.assertEqual(exported.pbrMetallicRoughness.baseColorFactor, [1, 1, 1, 1])
            self.assertIsNone(exported.pbrMetallicRoughness.baseColorTexture)
            self.assertIn('KHR_materials_unlit', exported.extensions)
            self.assertIn('KHR_materials_unlit', gltf.extensionsUsed)
            self.assertEqual(exported.alphaMode, 'OPAQUE')

    def test_colors_extrema_export_and_originals(self):
        original = deepcopy(self.perturbed)
        colored, report = visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=1.)
        expected = np.array([[1, 1, 1, 1], [1, .5, .5, 1], [.5, .5, 1, 1],
                             [1, 0, 0, 1], [0, 0, 1, 1]])
        np.testing.assert_allclose(colored.meshes[0].attributes['COLOR_0'], expected)
        self.assertEqual(report['minimum_m'], -2.)
        self.assertEqual(report['maximum_m'], 2.)
        self.assertEqual(report['negative_saturated'], 1)
        self.assertEqual(report['positive_saturated'], 1)
        np.testing.assert_array_equal(self.perturbed.meshes[0].positions, original.meshes[0].positions)
        self.assertNotIn('COLOR_0', self.perturbed.meshes[0].attributes)
        self.assertNotIn('COLOR_0', self.nominal.meshes[0].attributes)
        colored.meshes[0].positions[0, 0] = 20
        self.assertEqual(self.perturbed.meshes[0].positions[0, 0], 0)
        with tempfile.TemporaryDirectory() as tmp:
            report2 = export_deviation(self.nominal, self.perturbed, self.normals,
                                       Path(tmp) / 'export', scale_m=1.)
            self.assertEqual(report, report2)
            gltf = GLTF2().load(str(Path(tmp) / 'export' / 'model.glb'))
            accessor = gltf.accessors[gltf.meshes[0].primitives[0].attributes.COLOR_0]
            view = gltf.bufferViews[accessor.bufferView]
            self.assertEqual((accessor.type, accessor.componentType, accessor.count), ('VEC4', 5126, 5))
            values = np.frombuffer(gltf.binary_blob(), dtype='<f4', count=20,
                                   offset=(view.byteOffset or 0) + (accessor.byteOffset or 0)).reshape(-1, 4)
            np.testing.assert_allclose(values, expected)

    def test_projection_fixed_scale_and_exact_endpoints(self):
        changed = deepcopy(self.perturbed)
        changed.meshes[0].positions[:, 2] = [0, 1, -1, .25, -.25]
        # Tangential motion is not part of the signed normal displacement.
        changed.meshes[0].positions[:, 0] += 10
        colored, report = visualize_deviation(self.nominal, changed, self.normals, scale_m=1)
        np.testing.assert_allclose(colored.meshes[0].attributes['COLOR_0'],
            [[1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 1, 1],
             [1, .75, .75, 1], [.75, .75, 1, 1]])
        self.assertEqual((report['negative_saturated'], report['positive_saturated']), (0, 0))
        self.assertEqual((report['minimum_m'], report['maximum_m']), (-1, 1))
        self.assertEqual(report['scale_m'], 1)

    def test_subtraction_preserves_small_normal_component(self):
        component = 1 / np.sqrt(2)
        self.nominal.meshes[0].positions[0] = [-1, 0, 0]
        self.perturbed.meshes[0].positions[0] = [2**53, 2**53, 0]
        self.normals[0] = [component, -component, 0]
        self.perturbed.meshes[0].positions[:, 2] = 0
        colored, report = visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=1)
        self.assertEqual(report['maximum_m'], component)
        np.testing.assert_allclose(colored.meshes[0].attributes['COLOR_0'][0],
                                   [1, 1 - component, 1 - component, 1])

    def test_projection_preserves_product_residual(self):
        self.perturbed.meshes[0].positions[:] = self.nominal.meshes[0].positions
        self.perturbed.meshes[0].positions[0] = [4, 3, 0]
        self.normals[0] = [.6, -.8, 0]
        # With these binary64 inputs, 4 * .6 - 3 * .8 is exactly -2**-52.
        colored, report = visualize_deviation(self.nominal, self.perturbed, self.normals,
                                               scale_m=2**-51)
        self.assertEqual(report['minimum_m'], -2**-52)
        np.testing.assert_array_equal(colored.meshes[0].attributes['COLOR_0'][0], [.5, .5, 1, 1])

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant,
                         'longdouble has no additional precision')
    def test_projection_preserves_extended_normal_precision(self):
        normals = self.normals.astype(np.longdouble)
        normals[0] = [.5 + np.longdouble(2)**-60, -.5, np.sqrt(.5)]
        self.perturbed.meshes[0].positions[0] = [2**60, 2**60, 0]
        self.perturbed.meshes[0].positions[:, 2] = 0
        _, report = visualize_deviation(self.nominal, self.perturbed, normals, scale_m=1)
        self.assertEqual(report['maximum_m'], 1)

    def test_saturation_uses_unrounded_displacement(self):
        self.nominal.meshes[0].positions[:2, 2] = [-2**-54, 2**-54]
        self.perturbed.meshes[0].positions[:, 2] = [1, -1, 0, 1, -1]
        _, report = visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=1)
        self.assertEqual((report['negative_saturated'], report['positive_saturated']), (1, 1))

    def test_lossy_integer_scales_are_rejected(self):
        # The displacement equals the requested limit, but exceeds its float64 rounding.
        self.nominal.meshes[0].positions[0, 2] = -1
        self.perturbed.meshes[0].positions[0, 2] = 2**53
        for dtype in (int, np.int64, np.uint64):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, 'scale_m'):
                visualize_deviation(self.nominal, self.perturbed, self.normals,
                                    scale_m=dtype(2**53 + 1))

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant,
                         'longdouble has no additional precision')
    def test_lossy_longdouble_scale_is_rejected(self):
        self.perturbed.meshes[0].positions[0, 2] = 1
        with self.assertRaisesRegex(ValueError, 'scale_m'):
            visualize_deviation(self.nominal, self.perturbed, self.normals,
                                scale_m=1 - np.longdouble(2)**-60)

    def test_exact_large_scales_match_report_and_colors(self):
        limit = 2**53 + 2
        self.nominal.meshes[0].positions[:2, 2] = [-2, 2]
        self.perturbed.meshes[0].positions[:3, 2] = [2**53, -2**53, limit // 2]
        for dtype in (int, np.int64, np.uint64, np.longdouble):
            with self.subTest(dtype=dtype):
                colored, report = visualize_deviation(self.nominal, self.perturbed, self.normals,
                                                       scale_m=dtype(limit))
                self.assertEqual(report['scale_m'], limit)
                self.assertEqual((report['negative_saturated'], report['positive_saturated']), (0, 0))
                np.testing.assert_array_equal(colored.meshes[0].attributes['COLOR_0'][:3],
                                              [[1, 0, 0, 1], [0, 0, 1, 1], [1, .5, .5, 1]])

    def test_unrepresentable_nonzero_projection_is_rejected(self):
        self.perturbed.meshes[0].positions[0] = [0, 0, np.nextafter(0., 1.)]
        self.normals[0] = [np.sqrt(.75), 0, .5]
        with self.assertRaisesRegex(ValueError, 'underflow'):
            visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=1)

    def test_invalid_inputs(self):
        for normals in [np.zeros((5, 3)), np.ones((5, 3)), np.full((5, 3), np.nan), np.ones((4, 3))]:
            with self.subTest(normals=normals), self.assertRaises((ValueError, RigError)):
                visualize_deviation(self.nominal, self.perturbed, normals, scale_m=1)
        for scale in [0, -1, float('nan'), float('inf'), True, 2**1024, np.timedelta64(1, 'ns')]:
            with self.subTest(scale=scale), self.assertRaises((ValueError, RigError)):
                visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=scale)
        changed = deepcopy(self.perturbed)
        changed.meshes[0].triangles[0] = [0, 2, 1]
        with self.assertRaises((ValueError, RigError)):
            visualize_deviation(self.nominal, changed, self.normals, scale_m=1)
        changed = deepcopy(self.perturbed)
        changed.meshes[0].positions[0, 0] = np.nan
        with self.assertRaises((ValueError, RigError)):
            visualize_deviation(self.nominal, changed, self.normals, scale_m=1)

    def test_complex_normals_are_rejected_before_conversion(self):
        normals = np.tile(np.array([0, 0, 1 + 2j]), (5, 1))
        with self.assertRaises(ValueError):
            visualize_deviation(self.nominal, self.perturbed, normals, scale_m=1)

    def test_object_normals_with_complex_scalars_are_rejected(self):
        normals = np.array([[0, 0, np.complex128(1 + 2j)]] * 5, dtype=object)
        with self.assertRaises(ValueError):
            visualize_deviation(self.nominal, self.perturbed, normals, scale_m=1)

    def test_active_morph_defaults_are_rejected_on_either_mesh(self):
        for index in (0, 1):
            for weight in (1., -.5):
                with self.subTest(mesh=index, weight=weight):
                    pair = [deepcopy(self.nominal), deepcopy(self.nominal)]
                    mesh = pair[index].meshes[0]
                    mesh.morphs['lift'] = {'POSITION': self.normals.copy()}
                    mesh.morph_defaults['lift'] = weight
                    with self.assertRaisesRegex(ValueError, 'morph'):
                        visualize_deviation(*pair, self.normals, scale_m=1)

    def test_zero_morph_default_preserves_base_displacement(self):
        mesh = self.perturbed.meshes[0]
        mesh.morphs['lift'] = {'POSITION': self.normals.copy()}
        mesh.morph_defaults['lift'] = 0.
        colored, report = visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=1)
        self.assertEqual((report['minimum_m'], report['maximum_m']), (-2, 2))
        self.assertEqual(colored.meshes[0].morph_defaults, {'lift': 0.})

    def test_complex_positions_are_rejected_on_either_mesh(self):
        for index in (0, 1):
            with self.subTest(mesh=index):
                pair = [deepcopy(self.nominal), deepcopy(self.perturbed)]
                mesh = pair[index].meshes[0]
                mesh.positions = mesh.positions.astype(complex) + 1j
                with self.assertRaisesRegex(ValueError, 'real'):
                    visualize_deviation(*pair, self.normals, scale_m=1)

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant,
                         'longdouble has no additional precision')
    def test_lossy_longdouble_positions_are_rejected_on_either_mesh(self):
        self.nominal.meshes[0].positions = self.nominal.meshes[0].positions.astype(np.longdouble)
        self.nominal.meshes[0].positions[:, 2] = 1
        shifted = deepcopy(self.nominal)
        shifted.meshes[0].positions[:, 2] += np.longdouble(2)**-60
        for index in (0, 1):
            with self.subTest(mesh=index):
                pair = [self.nominal, self.nominal]
                pair[index] = shifted
                with self.assertRaisesRegex(ValueError, 'float64'):
                    visualize_deviation(*pair, self.normals, scale_m=2**-61)

    def test_exact_longdouble_positions_are_accepted(self):
        for geometry in (self.nominal, self.perturbed):
            mesh = geometry.meshes[0]
            mesh.positions = mesh.positions.astype(np.longdouble)
        _, report = visualize_deviation(self.nominal, self.perturbed, self.normals, scale_m=1)
        self.assertEqual((report['minimum_m'], report['maximum_m']), (-2, 2))

    def test_integer_coordinates_outside_float64_exact_range_are_rejected(self):
        for dtype, coordinate in [(np.int64, 2**53 + 1),
                                  (np.int64, -(2**53 + 1)),
                                  (np.uint64, 2**53 + 1)]:
            for bad_mesh in ('nominal', 'perturbed'):
                with self.subTest(dtype=dtype, coordinate=coordinate, mesh=bad_mesh):
                    positions = np.array([[2**53, 0, 0], [2**53, 1, 0],
                                          [2**53, 0, 1]], dtype=dtype)
                    nominal = Geometry([Mesh('part', positions, np.array([[0, 1, 2]]))], materials=[{}])
                    perturbed = deepcopy(nominal)
                    target = nominal if bad_mesh == 'nominal' else perturbed
                    target.meshes[0].positions[:, 0] = coordinate
                    with self.assertRaises((ValueError, RigError)):
                        visualize_deviation(nominal, perturbed, np.tile([1., 0., 0.], (3, 1)), scale_m=.5)


if __name__ == '__main__':
    unittest.main()
