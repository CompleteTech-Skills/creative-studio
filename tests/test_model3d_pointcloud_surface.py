"""Closed surface extraction from oriented MLS samples."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mesh_isosurface import extract_isosurface
from pointcloud_reconstruct import extract_mls_surface
from model3d_ply import read_ply, write_ply
from rig_models import Mesh


def signed_volume(vertices, faces):
    tri = vertices[faces]
    return np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6


def topology(faces):
    edges = {}
    for a, b, c in faces:
        for x, y in ((a, b), (b, c), (c, a)):
            key = tuple(sorted((int(x), int(y))))
            edges[key] = edges.get(key, 0) + 1
    return edges


class SurfaceExtractionTests(unittest.TestCase):
    def sphere_field(self, shape=(25, 25, 25), radius=0.72):
        bounds = ((-1., -1., -1.), (1., 1., 1.))
        axes = [np.linspace(bounds[0][i], bounds[1][i], shape[i]) for i in range(3)]
        x, y, z = np.meshgrid(*axes, indexing='ij')
        return np.sqrt(x*x + y*y + z*z) - radius, bounds

    def assert_closed_outward(self, vertices, faces):
        self.assertGreater(len(faces), 0)
        counts = topology(faces)
        self.assertTrue(all(count == 2 for count in counts.values()), 'surface must be a closed 2-manifold')
        self.assertGreater(signed_volume(vertices, faces), 0, 'faces must wind outward')

    def test_sphere_surface_is_closed_oriented_and_tracks_analytical_radius(self):
        field, bounds = self.sphere_field()
        vertices, faces = extract_isosurface(field, bounds)
        self.assert_closed_outward(vertices, faces)
        error = np.abs(np.linalg.norm(vertices, axis=1) - .72)
        self.assertLess(float(error.max()), .09)

    def test_anisotropic_grid_maps_to_bounds_and_preserves_sphere(self):
        bounds = ((-1., -2., -.5), (1., 2., .5))
        shape = (29, 37, 17)
        axes = [np.linspace(bounds[0][i], bounds[1][i], shape[i]) for i in range(3)]
        x, y, z = np.meshgrid(*axes, indexing='ij')
        field = np.sqrt(x*x + y*y + z*z) - .4
        vertices, faces = extract_isosurface(field, bounds)
        self.assert_closed_outward(vertices, faces)
        self.assertTrue(np.all(vertices >= np.asarray(bounds[0]) - 1e-12))
        self.assertTrue(np.all(vertices <= np.asarray(bounds[1]) + 1e-12))
        self.assertLess(float(np.max(np.abs(np.linalg.norm(vertices, axis=1) - .4))), .09)

    def test_mls_surface_wrapper_uses_field_grid_bounds(self):
        field, bounds = self.sphere_field(radius=.72)
        vertices, faces = extract_mls_surface(field, bounds)
        self.assert_closed_outward(vertices, faces)
        self.assertLess(float(np.max(np.abs(np.linalg.norm(vertices, axis=1) - .72))), .09)

    def test_torus_samples_produce_one_closed_surface(self):
        bounds = ((-1.5, -1.5, -.75), (1.5, 1.5, .75))
        shape = (37, 37, 25)
        axes = [np.linspace(bounds[0][i], bounds[1][i], shape[i]) for i in range(3)]
        x, y, z = np.meshgrid(*axes, indexing='ij')
        field = (np.sqrt((np.sqrt(x*x + y*y) - .85)**2 + z*z) - .28)
        vertices, faces = extract_isosurface(field, bounds)
        self.assert_closed_outward(vertices, faces)
        radial = np.sqrt(vertices[:, 0]**2 + vertices[:, 1]**2)
        distance = np.sqrt((radial - .85)**2 + vertices[:, 2]**2)
        self.assertLess(float(np.max(np.abs(distance - .28))), .11)

    def test_unknown_coverage_is_rejected_instead_of_capped(self):
        field, bounds = self.sphere_field()
        field[:4, :, :] = np.nan
        with self.assertRaisesRegex(ValueError, 'incomplete|unsupported|coverage'):
            extract_isosurface(field, bounds)

    def test_triangle_budget_is_checked_before_overrun(self):
        field, bounds = self.sphere_field()
        with self.assertRaisesRegex(ValueError, 'triangle budget'):
            extract_isosurface(field, bounds, max_triangles=8)

    def test_closed_surface_round_trips_through_native_ply_geometry(self):
        field, bounds = self.sphere_field(shape=(15, 15, 15), radius=.65)
        vertices, faces = extract_isosurface(field, bounds)
        mesh = Mesh('sphere', vertices, faces)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'surface.ply'
            write_ply(path, mesh)
            loaded = read_ply(path).geometry().meshes[0]
        self.assertEqual(loaded.positions.shape, vertices.shape)
        self.assertEqual(loaded.triangles.shape, faces.shape)
        self.assert_closed_outward(loaded.positions, loaded.triangles)


if __name__ == '__main__':
    unittest.main()
