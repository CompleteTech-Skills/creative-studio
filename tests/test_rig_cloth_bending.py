"""Interior-edge XPBD dihedral bending tests for the cloth solver."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cloth_xpbd_solver import solve_cloth


def _dihedral_angle(positions, hinge):
    """Signed dihedral angle in radians for a hinge (a, b, c, d)."""
    a, b, c, d = hinge
    p0, p1, p2, p3 = (np.asarray(positions[i], dtype=np.float64) for i in (a, b, c, d))
    edge = p1 - p0
    edge_len = float(np.linalg.norm(edge))
    if edge_len <= 1e-15:
        return 0.0
    n1 = np.cross(edge, p2 - p0)
    n2 = np.cross(p3 - p0, edge)
    n1_len = float(np.linalg.norm(n1))
    n2_len = float(np.linalg.norm(n2))
    if n1_len <= 1e-15 or n2_len <= 1e-15:
        return 0.0
    n1_hat = n1 / n1_len
    n2_hat = n2 / n2_len
    edge_hat = edge / edge_len
    sin_phi = float(np.dot(np.cross(n1_hat, n2_hat), edge_hat))
    cos_phi = float(np.dot(n1_hat, n2_hat))
    return math.atan2(sin_phi, cos_phi)


def _folded_strip(fold_angle_deg=90.0):
    """Two adjacent triangles forming a diamond strip folded along the Y axis.

    Pattern coordinates are flat in the XY plane so the rest dihedral angle is 0.
    The initial 3D positions are folded around the interior hinge edge (0, 1).
    """
    angle = math.radians(fold_angle_deg)
    # Hinge runs from (0, 0, 0) to (0, 1, 0).
    # Triangle 0: (0, 1, 2) with v2 at (-0.5, 0.5, 0).
    # Triangle 1: (1, 0, 3) with v3 rotated from (+0.5, 0.5, 0) around Y by fold_angle.
    v3 = (0.5 * math.cos(angle), 0.5, 0.5 * math.sin(angle))
    return {
        'positions': [
            (0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (-0.5, 0.5, 0.0),
            v3,
        ],
        'pattern_coordinates': [
            (0.0, 0.0),
            (0.0, 1.0),
            (-0.5, 0.5),
            (0.5, 0.5),
        ],
        'panels': {
            'strip': {
                'triangles': [(0, 1, 2), (1, 0, 3)],
                'grain_angle_deg': 0.0,
            }
        },
        'stitch_pairs': [],
    }


def _material(bend=0.1, warp=0.005, weft=0.005, density=1000.0):
    return {
        'warp_stretch_compliance_m_per_n': warp,
        'weft_stretch_compliance_m_per_n': weft,
        'bend_stiffness_n_m': bend,
        'areal_density_g_per_m2': density,
    }


def _rotation_matrix(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


class ClothBendingTests(unittest.TestCase):
    def test_folded_strip_relaxes_toward_flat(self):
        mesh = _folded_strip(fold_angle_deg=90.0)
        initial_angle = abs(_dihedral_angle(mesh['positions'], (0, 1, 2, 3)))
        result = solve_cloth(
            mesh,
            _material(bend=50.0, density=150.0),
            gravity=(0.0, 0.0, 0.0),
            dt=1 / 60,
            substeps=4,
            iterations=16,
        )
        final_angle = abs(_dihedral_angle(result['positions'], (0, 1, 2, 3)))
        self.assertIn('bending_hinges', result)
        self.assertEqual(len(result['bending_hinges']), 1)
        self.assertAlmostEqual(result['bending_hinges'][0]['rest_angle'], 0.0, places=12)
        self.assertLess(final_angle, initial_angle * 0.25)
        self.assertTrue(np.isfinite(np.asarray(result['positions'])).all())

    def test_hinges_are_deterministic_and_within_panel_only(self):
        mesh = _folded_strip(fold_angle_deg=60.0)
        reordered = _folded_strip(fold_angle_deg=60.0)
        reordered['panels']['strip']['triangles'] = [(1, 0, 3), (0, 1, 2)]

        first = solve_cloth(mesh, _material(bend=0.2), gravity=(0.0, 0.0, 0.0), substeps=2, iterations=8)
        second = solve_cloth(reordered, _material(bend=0.2), gravity=(0.0, 0.0, 0.0), substeps=2, iterations=8)
        self.assertEqual(first['bending_hinges'], second['bending_hinges'])
        self.assertTrue(np.allclose(first['positions'], second['positions'], atol=1e-12, rtol=1e-12))

        # Two separate panels sharing the same vertex coordinates must NOT form a cross-panel hinge.
        split_panels = {
            'positions': mesh['positions'],
            'pattern_coordinates': mesh['pattern_coordinates'],
            'panels': {
                'a': {'triangles': [(0, 1, 2)], 'grain_angle_deg': 0.0},
                'b': {'triangles': [(1, 0, 3)], 'grain_angle_deg': 0.0},
            },
            'stitch_pairs': [],
        }
        split_result = solve_cloth(split_panels, _material(bend=0.2), gravity=(0.0, 0.0, 0.0), substeps=2, iterations=8)
        self.assertEqual(split_result['bending_hinges'], [])

    def test_pinned_vertices_stay_fixed_and_boundary_edges_unconstrained(self):
        mesh = _folded_strip(fold_angle_deg=90.0)
        pinned = (0, 1, 2)
        initial = np.asarray(mesh['positions'], dtype=np.float64)
        result = solve_cloth(
            mesh,
            _material(bend=50.0, density=150.0),
            pinned_vertices=pinned,
            gravity=(0.0, 0.0, 0.0),
            dt=1 / 60,
            substeps=4,
            iterations=16,
        )
        final = np.asarray(result['positions'], dtype=np.float64)
        self.assertTrue(np.array_equal(final[list(pinned)], initial[list(pinned)]))
        # Only the free vertex should move toward the flat plane (z -> 0).
        self.assertLess(abs(final[3, 2]), abs(initial[3, 2]) * 0.5)

        # Single triangle has only free boundary edges and produces no hinges.
        tri = {
            'positions': [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)],
            'pattern_coordinates': [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)],
            'panels': {'one': {'triangles': [(0, 1, 2)], 'grain_angle_deg': 0.0}},
            'stitch_pairs': [],
        }
        tri_result = solve_cloth(tri, _material(bend=1.0), gravity=(0.0, 0.0, 0.0), substeps=1, iterations=4)
        self.assertEqual(tri_result['bending_hinges'], [])
        self.assertTrue(np.array_equal(tri_result['positions'], tri['positions']))

    def test_rigid_rotation_invariance(self):
        mesh = _folded_strip(fold_angle_deg=75.0)
        rot = _rotation_matrix((1.0, 2.0, -0.5), 1.13)
        rotated_positions = (np.asarray(mesh['positions'], dtype=np.float64) @ rot.T).tolist()
        rotated_mesh = dict(mesh, positions=rotated_positions)

        kwargs = dict(gravity=(0.0, 0.0, 0.0), dt=1 / 60, substeps=4, iterations=12)
        base_out = solve_cloth(mesh, _material(bend=0.3), **kwargs)
        rot_out = solve_cloth(rotated_mesh, _material(bend=0.3), **kwargs)

        expected_rotated = np.asarray(base_out['positions'], dtype=np.float64) @ rot.T
        actual_rotated = np.asarray(rot_out['positions'], dtype=np.float64)
        self.assertTrue(np.allclose(actual_rotated, expected_rotated, atol=1e-10, rtol=1e-10))

    def test_stronger_resistance_with_increased_stiffness(self):
        mesh = _folded_strip(fold_angle_deg=90.0)
        kwargs = dict(pinned_vertices=(0, 1, 2), gravity=(0.0, 0.0, 0.0),
                      dt=1 / 60, substeps=2, iterations=8)
        soft = solve_cloth(mesh, _material(bend=0.005), **kwargs)
        medium = solve_cloth(mesh, _material(bend=0.05), **kwargs)
        stiff = solve_cloth(mesh, _material(bend=5.0), **kwargs)

        angle_soft = abs(_dihedral_angle(soft['positions'], (0, 1, 2, 3)))
        angle_medium = abs(_dihedral_angle(medium['positions'], (0, 1, 2, 3)))
        angle_stiff = abs(_dihedral_angle(stiff['positions'], (0, 1, 2, 3)))
        self.assertGreater(angle_soft, angle_medium)
        self.assertGreater(angle_medium, angle_stiff)

    def test_stable_repeated_steps_converge_without_drift(self):
        mesh = _folded_strip(fold_angle_deg=110.0)
        current = dict(mesh, positions=list(mesh['positions']))
        angles = []
        for _ in range(15):
            out = solve_cloth(
                current,
                _material(bend=50.0, density=150.0),
                gravity=(0.0, 0.0, 0.0),
                dt=1 / 60,
                substeps=4,
                iterations=12,
            )
            positions = np.asarray(out['positions'], dtype=np.float64)
            self.assertTrue(np.isfinite(positions).all())
            angles.append(abs(_dihedral_angle(positions, (0, 1, 2, 3))))
            current = dict(current, positions=out['positions'])
        self.assertLess(angles[-1], 0.05)
        self.assertLess(max(abs(a) for a in angles[5:]), angles[0] + 1e-6)

    def test_zero_stiffness_matches_disabled_bending_without_division_by_zero(self):
        source = {
            'positions': [
                (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 1.0, 0.0), (0.0, 1.0, 0.0),
                (0.8, 0.0, 0.0), (1.3, 0.0, 0.0), (1.3, 1.0, 0.0), (0.8, 1.0, 0.0),
            ],
            'pattern_coordinates': [
                (0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0),
                (0.8, 0.0), (1.3, 0.0), (1.3, 1.0), (0.8, 1.0),
            ],
            'panels': {
                'left': {'triangles': [(0, 1, 2), (0, 2, 3)], 'grain_angle_deg': 0.0},
                'right': {'triangles': [(4, 5, 6), (4, 6, 7)], 'grain_angle_deg': 0.0},
            },
            'stitch_pairs': [(1, 4, 0.0), (2, 7, 0.0)],
        }
        kwargs = dict(pinned_vertices=(0, 3), gravity=(0.0, -9.81, 0.0),
                      dt=1 / 30, substeps=4, iterations=16, seam_ramp_interval=0.5)
        omitted = solve_cloth(
            source,
            {'warp_stretch_compliance_m_per_n': 0.02, 'weft_stretch_compliance_m_per_n': 0.02},
            **kwargs,
        )
        zero = solve_cloth(source, _material(bend=0.0, warp=0.02, weft=0.02), **kwargs)
        self.assertEqual(omitted['positions'], zero['positions'])
        self.assertEqual(omitted['max_seam_gap'], zero['max_seam_gap'])
        self.assertEqual(omitted['max_strain'], zero['max_strain'])
        self.assertEqual(omitted['structural_edges'], zero['structural_edges'])

    def test_diagnoses_nonmanifold_and_inconsistent_hinges(self):
        # Three triangles sharing edge (0, 1).
        fan = {
            'positions': [
                (0.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                (-0.5, 0.5, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.5),
            ],
            'pattern_coordinates': [
                (0.0, 0.0), (0.0, 1.0),
                (-0.5, 0.5), (0.5, 0.5), (0.25, 0.75),
            ],
            'panels': {
                'bad': {'triangles': [(0, 1, 2), (1, 0, 3), (0, 1, 4)], 'grain_angle_deg': 0.0}
            },
            'stitch_pairs': [],
        }
        with self.assertRaisesRegex(ValueError, 'nonmanifold'):
            solve_cloth(fan, _material(bend=0.1))

        # Two triangles using the same oriented half-edge (0, 1).
        inconsistent = {
            'positions': [
                (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-0.5, 0.5, 0.0), (0.5, 0.5, 0.0),
            ],
            'pattern_coordinates': [
                (0.0, 0.0), (0.0, 1.0), (-0.5, 0.5), (0.5, 0.5),
            ],
            'panels': {
                'bad': {'triangles': [(0, 1, 2), (0, 1, 3)], 'grain_angle_deg': 0.0}
            },
            'stitch_pairs': [],
        }
        with self.assertRaisesRegex(ValueError, 'nonmanifold|winding'):
            solve_cloth(inconsistent, _material(bend=0.1))

        # Duplicate opposite vertex (degenerate hinge).
        duplicate = {
            'positions': [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-0.5, 0.5, 0.0)],
            'pattern_coordinates': [(0.0, 0.0), (0.0, 1.0), (-0.5, 0.5)],
            'panels': {
                'bad': {'triangles': [(0, 1, 2), (1, 0, 2)], 'grain_angle_deg': 0.0}
            },
            'stitch_pairs': [],
        }
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            solve_cloth(duplicate, _material(bend=0.1))

    def test_rejects_invalid_bend_stiffness(self):
        mesh = _folded_strip()
        for value in (-0.1, float('nan'), float('inf'), 'bad'):
            with self.subTest(bend=value), self.assertRaises(ValueError):
                solve_cloth(mesh, _material(bend=value))


if __name__ == '__main__':
    unittest.main()
