"""Bounded grayscale relief construction and canonical geometry regressions."""
import hashlib
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_heightfield import heightfield
from rig_errors import RigError
from rig_geometry import analyze_geometry


def png_bytes(values, mode='L'):
    array = np.asarray(values, dtype=np.uint8)
    if mode == 'RGB':
        image = Image.fromarray(np.repeat(array[..., None], 3, axis=2))
    elif mode == '1':
        image = Image.fromarray(array).convert('1')
    else:
        image = Image.fromarray(array, mode=mode)
    stream = BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


class HeightfieldTests(unittest.TestCase):
    def build(self, values, **kwargs):
        return heightfield(png_bytes(values), width=2.0, height=4.0,
                           relief=1.0, backing_thickness=0.5, **kwargs)

    def test_constant_field_has_flat_front_and_expected_box_volume(self):
        result = self.build([[127, 127], [127, 127]])
        geometry = result.geometry()
        self.assertEqual(len(geometry.meshes), 1)
        mesh = geometry.meshes[0]
        # Check converted Geometry vertices independently of the result wrapper.
        front = mesh.positions[mesh.positions[:, 1] > 0]
        np.testing.assert_allclose(np.unique(front[:, 1]), [127 / 255], atol=1e-12)
        report = analyze_geometry(geometry)['meshes'][0]
        self.assertEqual(report['boundary_edges'], 0)
        self.assertGreater(report['signed_volume_m3'], 0)
        self.assertAlmostEqual(report['signed_volume_m3'],
                               2 * 4 * (127 / 255 + 0.5), delta=1e-10)
        self.assertEqual(result.source_digest, hashlib.sha256(png_bytes([[127, 127], [127, 127]])).hexdigest())

    def test_asymmetric_ramp_corner_samples_and_sampling_orientation(self):
        source = png_bytes([[0, 64], [128, 255]])
        result = heightfield(source, width=6.0, height=10.0, relief=2.0,
                             backing_thickness=0.25)
        geometry = result.geometry()
        # The image top row maps to +Z; left/right map to -X/+X. Grayscale
        # zero is the bottom of the bounded relief and 255 its top.
        corners = {(round(float(x), 8), round(float(z), 8)): float(y)
                   for x, y, z in geometry.meshes[0].positions
                   if abs(abs(x) - 3.0) < 1e-8 and abs(abs(z) - 5.0) < 1e-8 and y >= 0}
        expected = {(-3.0, 5.0): 0.0, (3.0, 5.0): 2 * 64 / 255,
                    (-3.0, -5.0): 2 * 128 / 255, (3.0, -5.0): 2.0}
        for point, value in expected.items():
            self.assertAlmostEqual(corners[point], value, places=8)
        self.assertIn('top', result.sampling_orientation.lower())
        self.assertEqual(result.inferred_surfaces,
                         ('sealed perimeter side walls', 'flat rear surface'))

    def test_closed_edge_incidence_and_positive_volume_for_ramp(self):
        result = self.build([[0, 40, 90], [130, 200, 255]])
        triangles = result.mesh.triangles
        incidence = {}
        for tri in triangles:
            for a, b in zip(tri, np.roll(tri, -1)):
                edge = tuple(sorted((int(a), int(b))))
                incidence[edge] = incidence.get(edge, 0) + 1
        self.assertTrue(incidence)
        self.assertEqual(set(incidence.values()), {2})
        report = analyze_geometry(result.geometry())['meshes'][0]
        self.assertEqual(report['boundary_edges'], 0)
        self.assertGreater(report['signed_volume_m3'], 0)

    def test_rejects_ambiguous_modes_invalid_dimensions_and_resource_excess(self):
        for values, mode in [([[0, 1], [2, 3]], 'RGB'), ([[0, 1], [2, 3]], '1')]:
            with self.subTest(mode=mode), self.assertRaises(RigError):
                heightfield(png_bytes(values, mode=mode), width=1, height=1,
                            relief=1, backing_thickness=.1)
        valid = png_bytes([[0, 255], [255, 0]])
        for parameters in [dict(width=0), dict(height=-1), dict(relief=0),
                           dict(backing_thickness=0), dict(width=float('nan'))]:
            with self.subTest(parameters=parameters), self.assertRaises(RigError):
                supplied = dict(width=1, height=1, relief=1, backing_thickness=.1)
                supplied.update(parameters)
                heightfield(valid, **supplied)
        with self.assertRaises(RigError):
            heightfield(valid, width=1, height=1, relief=1,
                        backing_thickness=.1, limits={'vertices': 7})
        with patch('model3d_heightfield.editable_mesh',
                   side_effect=AssertionError('mesh allocation must not begin')):
            with self.assertRaises(RigError):
                heightfield(valid, width=1, height=1, relief=1,
                            backing_thickness=.1, limits={'vertices': 7})
        with self.assertRaises(RigError):
            heightfield(valid, width=1, height=1, relief=1,
                        backing_thickness=.1, limits={'source_bytes': len(valid) - 1})
        with self.assertRaises(RigError):
            heightfield(png_bytes(np.zeros((3, 3), dtype=np.uint8)), width=1,
                        height=1, relief=1, backing_thickness=.1, max_dimension=2)
        with self.assertRaises(RigError):
            heightfield(png_bytes(np.zeros((1, 2), dtype=np.uint8)), width=1,
                        height=1, relief=1, backing_thickness=.1)


if __name__ == '__main__':
    unittest.main()
