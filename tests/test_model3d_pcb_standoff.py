"""Parametric PCB standoff boss mesh and validation contracts."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_enclosure_joints import pcb_standoff_boss
from model3d_topology import topology_report


class PcbStandoffBossTests(unittest.TestCase):
    def parameters(self):
        return dict(height=0.012, wall=0.002, through_bore=0.003,
                    insert_counterbore=0.006, shoulder_depth=0.002,
                    segments=48)

    @staticmethod
    def signed_volume(mesh):
        points = mesh.positions
        triangles = mesh.triangles
        a, b, c = (points[triangles[:, i]] for i in range(3))
        return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6)

    def check_closed_outward_mesh(self, mesh):
        report = topology_report(mesh)
        for key in ('boundary_edges', 'inconsistent_edges', 'degenerate_faces',
                    'nonmanifold_edges'):
            self.assertEqual(report[key], [], key)
        self.assertEqual(len(report['face_components']), 1)
        self.assertGreater(self.signed_volume(mesh), 0)

    def test_explicit_metric_bores_and_annular_shoulder(self):
        params = self.parameters()
        mesh, result = pcb_standoff_boss(**params)
        self.check_closed_outward_mesh(mesh)

        # +Y is the boss axis; the bore and counterbore are diameters in meters.
        self.assertAlmostEqual(mesh.positions[:, 1].min(), 0)
        self.assertAlmostEqual(mesh.positions[:, 1].max(), params['height'])
        self.assertTrue(np.any(np.isclose(mesh.positions[:, 1],
                                          params['height'] - params['shoulder_depth'])))
        for y, radius in ((params['height'], params['insert_counterbore'] / 2),
                          (params['height'] - params['shoulder_depth'], params['through_bore'] / 2)):
            ring = mesh.positions[np.isclose(mesh.positions[:, 1], y)]
            radii = np.linalg.norm(ring[:, [0, 2]], axis=1)
            self.assertTrue(np.any(np.isclose(radii, radius, atol=1e-10)), (y, radius, radii))
        # The shoulder is an annulus around the open bore rather than a cap.
        self.assertGreater(params['insert_counterbore'], params['through_bore'])
        self.assertIsInstance(result, dict)

    def test_optional_radial_ribs_remain_one_closed_mesh(self):
        params = self.parameters()
        params.update(rib_count=4, rib_width=0.001)
        mesh, _ = pcb_standoff_boss(**params)
        self.check_closed_outward_mesh(mesh)

    def test_minimum_rib_width_reaches_every_rib_center(self):
        params = self.parameters()
        params.update(through_bore=0.003, wall=0.002, segments=36,
                      rib_count=8)
        outer_radius = params['through_bore'] / 2 + params['wall']
        params['rib_width'] = 4 * np.pi * outer_radius / params['segments']

        mesh, _ = pcb_standoff_boss(**params)
        lower_ring = mesh.positions[:params['segments']]
        angles = np.arctan2(lower_ring[:, 2], lower_ring[:, 0]) % (2 * np.pi)
        radii = np.linalg.norm(lower_ring[:, [0, 2]], axis=1)
        for rib_index in range(params['rib_count']):
            center = 2 * np.pi * rib_index / params['rib_count']
            angular_distance = np.abs((angles - center + np.pi) % (2 * np.pi) - np.pi)
            nearest_radius = radii[np.argmin(angular_distance)]
            with self.subTest(rib_index=rib_index):
                minimum_radius = outer_radius + params['wall'] / 2 - 1e-12
                self.assertGreaterEqual(nearest_radius, minimum_radius)

    def test_invalid_wall_recess_and_rib_spacing_are_rejected(self):
        cases = (
            {'wall': 0}, {'wall': -0.001},
            {'shoulder_depth': 0}, {'shoulder_depth': 0.012},
            {'rib_count': 8, 'rib_width': 0.01},
            {'rib_count': 4, 'rib_width': 1e-6},
        )
        for update in cases:
            with self.subTest(update=update), self.assertRaises(ValueError):
                pcb_standoff_boss(**(self.parameters() | update))

    def test_nonfinite_and_unbounded_dimensions_and_tessellation_rejected(self):
        cases = (
            {'height': float('nan')}, {'wall': float('inf')},
            {'through_bore': 0}, {'insert_counterbore': -1},
            {'height': 1e4}, {'segments': 2}, {'segments': 10001},
            {'segments': 3.0},
        )
        for update in cases:
            with self.subTest(update=update), self.assertRaises(ValueError):
                pcb_standoff_boss(**(self.parameters() | update))


if __name__ == '__main__':
    unittest.main()
