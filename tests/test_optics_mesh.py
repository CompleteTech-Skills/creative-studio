import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import optics_mesh


class OpticsMeshTests(unittest.TestCase):
    def closed_mesh(self, mesh):
        vertices = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.triangles, dtype=int)
        self.assertEqual(faces.ndim, 2)
        self.assertEqual(faces.shape[1], 3)
        self.assertTrue(np.isfinite(vertices).all())
        incidence = Counter()
        for face in faces:
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                incidence[tuple(sorted((int(a), int(b))))] += 1
        self.assertTrue(incidence)
        self.assertTrue(all(count == 2 for count in incidence.values()))
        a, b, c = (vertices[faces[:, i]] for i in range(3))
        return np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6

    def test_plano_convex_has_measured_center_and_rim_thickness(self):
        lens = optics_mesh.build_singlet(
            front={'type': 'sphere', 'radius_m': 0.04},
            back={'type': 'plane'},
            clear_radius_m=0.01,
            center_thickness_m=0.004,
            radial_samples=12,
            angular_samples=32,
        )
        self.assertAlmostEqual(lens.thickness_at(0.0), 0.004, places=10)
        expected_rim = 0.004 - (0.04 - np.sqrt(0.04**2 - 0.01**2))
        self.assertAlmostEqual(lens.thickness_at(0.01), expected_rim, places=10)
        self.assertGreater(expected_rim, 0)
        self.assertGreater(self.closed_mesh(lens.mesh), 0)

    def test_meniscus_is_closed_and_has_positive_edge_thickness(self):
        lens = optics_mesh.build_singlet(
            front={'type': 'sphere', 'radius_m': 0.03},
            back={'type': 'sphere', 'radius_m': -0.05},
            clear_radius_m=0.008,
            center_thickness_m=0.002,
            radial_samples=10,
            angular_samples=24,
        )
        self.assertGreater(lens.thickness_at(0.0), 0)
        self.assertGreater(lens.thickness_at(0.008), 0)
        self.assertGreater(self.closed_mesh(lens.mesh), 0)

    def test_conic_rejects_radius_outside_real_sag_domain(self):
        with self.assertRaises(ValueError):
            optics_mesh.build_singlet(
                front={'type': 'conic', 'radius_m': 0.005, 'conic_constant': -1.0},
                back={'type': 'plane'},
                clear_radius_m=0.01,
                center_thickness_m=0.004,
            )

    def test_lens_rejects_nonpositive_edge_thickness(self):
        with self.assertRaises(ValueError):
            optics_mesh.build_singlet(
                front={'type': 'sphere', 'radius_m': 0.025},
                back={'type': 'plane'},
                clear_radius_m=0.01,
                center_thickness_m=0.001,
            )

    def test_lens_rejects_interior_crossing_between_radial_samples(self):
        with self.assertRaises(ValueError):
            optics_mesh.build_singlet(
                front={'type': 'conic', 'radius_m': -0.04862233135010591,
                       'conic_constant': 1.2491664613124123},
                back={'type': 'conic', 'radius_m': -0.048381139235557605,
                      'conic_constant': -0.21030333325727668},
                clear_radius_m=0.008887818256398094,
                center_thickness_m=4.1e-7,
                radial_samples=2,
            )

    def test_sampling_is_bounded(self):
        for args in ({'radial_samples': 1}, {'angular_samples': 100000}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                optics_mesh.build_singlet(
                    front={'type': 'plane'}, back={'type': 'plane'},
                    clear_radius_m=0.01, center_thickness_m=0.004, **args)


if __name__ == '__main__':
    unittest.main()
