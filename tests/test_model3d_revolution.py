"""Sketch profile conversion into native Model3D revolution geometry."""
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import model3d_revolution
from model3d_revolution import profile_to_mesh
from rig_geometry import analyze_geometry
from rig_gltf import export_geometry
from rig_import import load_character_model


class ProfileRevolutionTests(unittest.TestCase):
    image_buffer = io.BytesIO()
    Image.new('RGB', (64, 64), 'white').save(image_buffer, format='PNG')
    image = image_buffer.getvalue()

    def build(self, profile, *, scale=10, segments=24):
        return profile_to_mesh(self.image, profile, axis_x=10, axis_y=30,
                               pixels_per_unit=scale, segments=segments)

    def test_vase_and_cone_sections_poles_normals_and_glb_roundtrip(self):
        fixtures = {
            'vase': ([(10, 50), (30, 50), (40, 40), (25, 30), (20, 20), (10, 20)],
                     [-3, -2, -3], [3, 1, 3]),
            'cone': ([(10, 50), (30, 50), (10, 30)], [-2, -2, -2], [2, 0, 2]),
        }
        for label, (points, low, high) in fixtures.items():
            with self.subTest(shape=label), tempfile.TemporaryDirectory() as directory:
                result = self.build(points)
                mesh, geometry = result['mesh'], result['geometry']
                self.assertIs(geometry.meshes[0], mesh)
                report = analyze_geometry(geometry)['meshes'][0]
                self.assertEqual(report['boundary_edges'], 0)
                self.assertEqual(report['nonmanifold_edges'], 0)
                self.assertEqual(report['degenerate_triangles'], 0)
                self.assertGreater(report['signed_volume_m3'], 0)
                self.assertTrue(np.isfinite(mesh.attributes['NORMAL']).all())
                np.testing.assert_allclose(np.linalg.norm(mesh.attributes['NORMAL'], axis=1), 1, atol=1e-6)
                self.assertEqual(np.count_nonzero(np.linalg.norm(mesh.positions[:, [0, 2]], axis=1) == 0), 2)
                np.testing.assert_allclose(mesh.positions.min(axis=0), low, atol=1e-6)
                np.testing.assert_allclose(mesh.positions.max(axis=0), high, atol=1e-6)
                path = Path(directory) / 'profile.glb'
                export_geometry(geometry, path)
                loaded = load_character_model(path).geometry
                self.assertEqual(loaded.triangle_count, geometry.triangle_count)
                np.testing.assert_allclose(loaded.meshes[0].positions, mesh.positions, atol=1e-6)

    def test_source_binding_conversion_and_rotational_assumption(self):
        profile = [(10, 50), (30, 50), (10, 30)]
        result = self.build(profile, scale=20)
        source, conversion = result['source'], result['conversion']
        self.assertEqual(source['image_sha256'], hashlib.sha256(self.image).hexdigest())
        self.assertEqual(source['image_bytes'], self.image)
        self.assertEqual(source['profile_points_px'], profile)
        self.assertEqual(conversion['scale_kind'], 'measured')
        self.assertEqual(conversion['pixels_per_unit'], 20)
        self.assertIn('radius', conversion['radius_equation'].lower())
        self.assertIn('height', conversion['height_equation'].lower())
        self.assertIn('rotational', result['metadata']['rotational_symmetry_assumption'].lower())

    def test_reversed_traversal_has_same_cross_section(self):
        profile = [(10, 50), (30, 50), (30, 40), (10, 30)]
        forward = self.build(profile)
        reverse = self.build(list(reversed(profile)))
        np.testing.assert_allclose(forward['mesh'].positions.min(axis=0), reverse['mesh'].positions.min(axis=0))
        np.testing.assert_allclose(forward['mesh'].positions.max(axis=0), reverse['mesh'].positions.max(axis=0))
        for result in (forward, reverse):
            self.assertGreater(analyze_geometry(result['geometry'])['meshes'][0]['signed_volume_m3'], 0)

    def test_rejects_invalid_coordinates_axis_crossings_intersections_and_budgets(self):
        invalid_profiles = [
            [(10, 50), (float('nan'), 50), (10, 30)],
            [(10, 50), (-1, 40), (10, 30)],
            [(10, 50), (64, 40), (10, 30)],
            [(10, 50), (20, 40), (10, 50)],
            [(10, 50), (30, 30), (30, 50), (10, 30)],
            [(10, 50)] * 257,
        ]
        for profile in invalid_profiles:
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                self.build(profile)
        for kwargs in ({'axis_x': float('nan')}, {'axis_y': float('inf')},
                       {'axis_x': 64}, {'axis_y': -1},
                       {'pixels_per_unit': 0}, {'pixels_per_unit': float('nan')},
                       {'pixels_per_unit': 2, 'scale_kind': 'guessed'}, {'segments': 257}):
            options = dict(axis_x=10, axis_y=30, pixels_per_unit=10)
            options.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_to_mesh(self.image, [(10, 50), (30, 50), (10, 30)], **options)

    def test_rejects_projected_output_budget_before_revolution(self):
        from scene3d_geometry import revolve
        for limit in ('_MAX_VERTICES', '_MAX_TRIANGLES'):
            with self.subTest(limit=limit), patch.object(model3d_revolution, limit, 10), \
                    patch('scene3d_geometry.revolve', wraps=revolve) as revolver:
                with self.assertRaises(ValueError):
                    self.build([(10, 50), (30, 50), (10, 30)])
                revolver.assert_not_called()

    def test_rejects_invalid_image_bytes(self):
        with self.assertRaises(ValueError):
            profile_to_mesh(b'not an image', [(10, 50), (30, 50), (10, 30)],
                            axis_x=10, axis_y=30, pixels_per_unit=10)


if __name__ == '__main__':
    unittest.main()
