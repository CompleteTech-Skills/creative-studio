"""Offline contracts for a metric, hollow flanged pipe elbow."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_interchange import export_mesh
from opencad_manifold import solid_measure_report
from opencad_pipe_elbow import flanged_pipe_elbow
from rig_import import load_character_model

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples' / 'opencad' / 'environment' / 'flanged_pipe_elbow.json'


class PipeElbowTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(EXAMPLE.read_text(encoding='utf-8'))

    def test_named_solids_are_closed_and_outward(self):
        geometry = flanged_pipe_elbow(self.config)
        self.assertEqual({m.name for m in geometry.meshes},
                         {'pipe_elbow', 'flange_inlet', 'flange_outlet'})
        self.assertEqual(len({m.id for m in geometry.meshes}), 3)
        for mesh in geometry.meshes:
            with self.subTest(part=mesh.name):
                report = solid_measure_report(mesh)
                for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                            'degenerate_faces', 'isolated_vertices', 'duplicate_positions'):
                    self.assertFalse(report['topology'][key], key)
                self.assertFalse(report['nonmanifold_vertices'])
                self.assertEqual(len(report['components']), 1)
                self.assertGreater(report['signed_volume_m3'], 0)
                expected_euler = (0 if mesh.name == 'pipe_elbow'
                                  else 2 - 2 * (self.config['bolt_count'] + 1))
                self.assertEqual(report['components'][0]['euler_characteristic'], expected_euler)

    def test_hollow_pipe_has_bore_and_outer_wall(self):
        geometry = flanged_pipe_elbow(self.config)
        pipe = next(m for m in geometry.meshes if m.name == 'pipe_elbow')
        # Both radial boundaries must occur in the swept mesh, including its
        # curved run; a capped or solid sweep cannot satisfy this pair.
        bore = self.config['bore_diameter_mm'] / 2000
        outer = bore + self.config['wall_thickness_mm'] / 1000
        p = pipe.positions
        n = self.config['resolution']
        self.assertGreaterEqual(len(p), 4 * n)
        start_center = (p[:n].mean(axis=0) + p[n:2*n].mean(axis=0)) / 2
        radii = np.linalg.norm(p[:2*n] - start_center, axis=1)
        self.assertTrue(np.any(np.isclose(radii, bore, atol=2e-6)))
        self.assertTrue(np.any(np.isclose(radii, outer, atol=2e-6)))

    def test_perpendicular_flange_axes_and_holes_survive_glb(self):
        geometry = flanged_pipe_elbow(self.config)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'out'
            export_mesh(geometry, out, format='glb')
            loaded = load_character_model(out / 'model.glb').geometry
        self.assertEqual({m.name for m in loaded.meshes},
                         {'pipe_elbow', 'flange_inlet', 'flange_outlet'})
        flanges = [next(m for m in loaded.meshes if m.name == name)
                   for name in ('flange_inlet', 'flange_outlet')]
        normals = []
        for mesh in flanges:
            p = mesh.positions
            normal_axis = int(np.argmin(np.ptp(p, axis=0)))
            normal = np.eye(3)[normal_axis]
            normals.append(normal)
            face = p[np.isclose(p[:, normal_axis], p[:, normal_axis].min(), atol=1e-7)]
            axes = [i for i in range(3) if i != normal_axis]
            center = (face[:, axes].min(axis=0) + face[:, axes].max(axis=0)) / 2
            bolt_radius = self.config['bolt_circle_diameter_mm'] / 2000
            hole_radius = self.config['bolt_hole_diameter_mm'] / 2000
            for i in range(self.config['bolt_count']):
                angle = math.tau * i / self.config['bolt_count']
                hole_center = center + bolt_radius * np.array([math.cos(angle), math.sin(angle)])
                radii = np.hypot(face[:, axes[0]] - hole_center[0],
                                 face[:, axes[1]] - hole_center[1])
                self.assertGreaterEqual(np.count_nonzero(np.isclose(radii, hole_radius, atol=2e-5)), 8)
        self.assertAlmostEqual(abs(float(np.dot(*normals))), 0.0, places=7)
        all_positions = np.concatenate([mesh.positions for mesh in loaded.meshes])
        lower, upper = all_positions.min(axis=0), all_positions.max(axis=0)
        self.assertAlmostEqual(float(lower[1]), 0.0, places=7)
        self.assertAlmostEqual(float((lower[0] + upper[0]) / 2), 0.0, places=7)
        self.assertAlmostEqual(float((lower[2] + upper[2]) / 2), 0.0, places=7)

    def test_rejects_invalid_dimensions_clearance_and_resolution(self):
        for change in (
            {'bore_diameter_mm': 0}, {'wall_thickness_mm': 0},
            {'bend_radius_mm': 0}, {'flange_thickness_mm': 0},
            {'flange_outer_diameter_mm': 20}, {'bolt_circle_diameter_mm': 1000},
            {'bolt_hole_diameter_mm': 1000}, {'bolt_count': 1},
            {'resolution': 7}, {'resolution': 100000},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                flanged_pipe_elbow({**self.config, **change})


if __name__ == '__main__':
    unittest.main()
