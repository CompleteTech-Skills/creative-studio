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
                     'grain_angle_deg': 0.0},
            'right': {'offset': 4, 'count': 4, 'triangles': [(4, 5, 6), (4, 6, 7)],
                      'grain_angle_deg': 0.0},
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
        self.assertLess(result['max_seam_gap'], 0.005)
        self.assertTrue(np.array_equal(np.asarray(result['positions'])[list(anchors)], initial[list(anchors)]))
        self.assertTrue(np.isfinite(result['max_strain']))

    def test_contract_grain_angle_rotates_warp_to_panel_y(self):
        # At 90 degrees vertical edges follow warp and horizontal edges follow weft.
        source = mesh_pair(coincident=True)
        for panel in source['panels'].values():
            panel['grain_angle_deg'] = 90.0
        result = solve_cloth(source, material(warp=0.001, weft=0.08),
                             gravity=(0.0, 0.0, 0.0), dt=1 / 60,
                             substeps=1, iterations=1, seam_ramp_interval=0.0)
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
        self.assertAlmostEqual(np.mean(horizontal), 0.04)
        self.assertAlmostEqual(np.mean(vertical), 0.002)

    def test_edge_compliance_scales_with_strip_length_over_width(self):
        source = {
            'positions': [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.05, 0.0)],
            'pattern_coordinates': [(0.0, 0.0), (0.5, 0.0), (0.0, 0.05)],
            'panels': {'narrow': {'triangles': [(0, 1, 2)], 'grain_angle_deg': 0.0}},
            'stitch_pairs': [],
        }
        result = solve_cloth(source, material(warp=0.02, weft=0.02), gravity=(0, 0, 0),
                             substeps=1, iterations=1)
        edge = next(item for item in result['structural_edges'] if item['vertices'] == (0, 1))
        self.assertAlmostEqual(edge['compliance'], 0.2)

    def test_free_vertex_receives_full_gravity_acceleration(self):
        source = {'positions': [(0.0, 0.0, 0.0)], 'pattern_coordinates': [(0.0, 0.0)],
                  'panels': {}, 'stitch_pairs': []}
        gravity = np.array((0.0, -9.81, 0.0))
        duration = 1.0
        result = solve_cloth(source, material(), masses=(1.0,), gravity=gravity,
                             dt=duration, substeps=128, iterations=1)
        final = np.asarray(result['positions'])[0]
        self.assertAlmostEqual(final[1], 0.5 * gravity[1] * duration ** 2, delta=0.05)

    def test_nonzero_stitch_rest_length_is_preserved_during_ramp(self):
        source = mesh_pair()
        source['stitch_pairs'] = [(1, 4, 0.1), (2, 7, 0.1)]
        duration = 1 / 30
        fraction = duration / 1.0
        result = solve_cloth(source, material(), gravity=(0, 0, 0), dt=duration,
                             substeps=4, iterations=24, seam_ramp_interval=1.0)
        positions = np.asarray(result['positions'])
        target = 0.1 * (1.0 - fraction)
        for a, b, _ in source['stitch_pairs']:
            self.assertAlmostEqual(np.linalg.norm(positions[b] - positions[a]), target, delta=0.002)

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

    def test_rejects_panel_without_grain_angle(self):
        source = mesh_pair()
        for panel in source['panels'].values():
            del panel['grain_angle_deg']
        with self.assertRaisesRegex(ValueError, 'missing panel grain angle'):
            solve_cloth(source, material())


if __name__ == '__main__':
    unittest.main()
