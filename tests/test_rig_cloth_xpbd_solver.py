"""Deterministic NumPy cloth stretch and sewing solver contracts."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cloth_xpbd_solver import solve_cloth


def mesh_pair(*, coincident=False):
    # Two independent square panels. Their inner vertical edges are stitched.
    right = 0.0 if coincident else 0.8
    positions = [
        (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 1.0, 0.0), (0.0, 1.0, 0.0),
        (right, 0.0, 0.0), (right + 0.5, 0.0, 0.0),
        (right + 0.5, 1.0, 0.0), (right, 1.0, 0.0),
    ]
    return {
        'positions': positions,
        'pattern_coordinates': [(x, y) for x, y, _ in positions],
        'panels': {
            'left': {'offset': 0, 'count': 4, 'triangles': [(0, 1, 2), (0, 2, 3)],
                     'grain_angle_degrees': 0.0},
            'right': {'offset': 4, 'count': 4, 'triangles': [(4, 5, 6), (4, 6, 7)],
                      'grain_angle_degrees': 0.0},
        },
        'stitch_pairs': [(1, 4, 0.0), (2, 7, 0.0)],
    }


def material(warp=0.02, weft=0.02):
    return {
        'warp_stretch_compliance_m_per_n': warp,
        'weft_stretch_compliance_m_per_n': weft,
    }


class ClothXPBDSolverTests(unittest.TestCase):
    def test_seams_contract_while_pinned_anchors_stay_fixed(self):
        source = mesh_pair()
        anchors = (0, 3)
        initial = np.asarray(source['positions'], dtype=float)
        result = solve_cloth(source, material(), pinned_vertices=anchors,
                             gravity=(0.0, -9.81, 0.0), dt=1 / 30,
                             substeps=4, iterations=24, seam_ramp_interval=0.5)
        self.assertLess(result['max_seam_gap'], 0.8)
        self.assertTrue(np.array_equal(np.asarray(result['positions'])[list(anchors)], initial[list(anchors)]))
        self.assertTrue(np.isfinite(result['max_strain']))

    def test_directional_compliance_uses_panel_grain(self):
        # Anisotropic material should produce unequal reported compliances for
        # horizontal warp and vertical weft structural edges.
        source = mesh_pair(coincident=True)
        result = solve_cloth(source, material(warp=0.001, weft=0.08),
                             gravity=(0.0, 0.0, 0.0), dt=1 / 60,
                             grain_angles_deg={'left': 0.0, 'right': 0.0}, substeps=1, iterations=1, seam_ramp_interval=0.0)
        edges = result['structural_edges']
        coordinates = np.asarray(source['pattern_coordinates'], dtype=float)
        horizontal, vertical = [], []
        for edge in edges:
            a, b = edge['vertices']
            delta = np.abs(coordinates[b] - coordinates[a])
            if delta[1] <= 1e-12:
                horizontal.append(edge['compliance'])
            elif delta[0] <= 1e-12:
                vertical.append(edge['compliance'])
        self.assertTrue(horizontal and vertical)
        self.assertAlmostEqual(np.mean(horizontal), 0.001)
        self.assertAlmostEqual(np.mean(vertical), 0.08)

    def test_repeatable_and_coincident_stitches_remain_finite(self):
        source = mesh_pair(coincident=True)
        kwargs = dict(pinned_vertices=(0,), gravity=(0.0, -1.0, 0.0), dt=1 / 60,
                      substeps=2, iterations=8, seam_ramp_interval=0.25)
        first = solve_cloth(source, material(), **kwargs)
        second = solve_cloth(source, material(), **kwargs)
        self.assertTrue(np.array_equal(np.asarray(first['positions']), np.asarray(second['positions'])))
        self.assertTrue(np.isfinite(np.asarray(first['positions'])).all())
        self.assertTrue(np.isfinite(first['max_seam_gap']))
        self.assertTrue(np.isfinite(first['max_strain']))

    def test_rejects_invalid_masses_time_steps_and_indices(self):
        source = mesh_pair()
        for masses in ((1.0,), (1.0,) * 7, (1.0,) * 7 + (-1.0,), (1.0,) * 7 + (float('nan'),)):
            with self.subTest(masses=masses), self.assertRaises(ValueError):
                solve_cloth(source, material(), masses=masses)
        for dt in (0.0, -0.01, float('inf'), float('nan')):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                solve_cloth(source, material(), dt=dt)
        invalid = dict(source)
        invalid['stitch_pairs'] = [(1, 99, 0.0)]
        with self.assertRaises(ValueError):
            solve_cloth(invalid, material())
        with self.assertRaises(ValueError):
            solve_cloth(source, material(), pinned_vertices=(len(source['positions']),))

    def test_rejects_unbounded_iterations(self):
        with self.assertRaises(ValueError):
            solve_cloth(mesh_pair(), material(), iterations=1000000)


if __name__ == '__main__':
    unittest.main()
