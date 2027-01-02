"""Capsule contact contracts for the bounded cloth XPBD solver."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cloth_xpbd_solver import solve_cloth


def point_mesh(point):
    return {'positions': [point], 'pattern_coordinates': [(0.0, 0.0)],
            'panels': {}, 'stitch_pairs': []}


def material():
    return {'warp_stretch_compliance_m_per_n': 0.02,
            'weft_stretch_compliance_m_per_n': 0.02}


def signed_capsule_distance(point, start, end, radius):
    point, start, end = (np.asarray(v, dtype=float) for v in (point, start, end))
    axis = end - start
    t = np.clip(np.dot(point - start, axis) / np.dot(axis, axis), 0.0, 1.0)
    return np.linalg.norm(point - (start + t * axis)) - radius


class ClothCapsuleContactTests(unittest.TestCase):
    def test_projects_analytic_cylinder_side(self):
        capsule = {'start': (0, -2, 0), 'end': (0, 2, 0), 'radius': 0.5}
        result = solve_cloth(point_mesh((0.2, 0.25, 0.0)), material(),
                             capsules=[capsule], gravity=(0, 0, 0),
                             masses=(1.0,),
                             dt=1 / 60, substeps=1, iterations=4)
        point = np.asarray(result['positions'][0])
        self.assertAlmostEqual(point[0], 0.5, places=7)
        self.assertAlmostEqual(signed_capsule_distance(point, capsule['start'], capsule['end'], 0.5), 0.0, places=7)

    def test_projects_spherical_end_cap(self):
        capsule = {'start': (0, 0, 0), 'end': (0, 1, 0), 'radius': 0.5}
        source = (0.3, 1.2, 0.0)
        result = solve_cloth(point_mesh(source), material(), capsules=[capsule],
                             masses=(1.0,), gravity=(0, 0, 0), dt=1 / 60,
                             substeps=1, iterations=4)
        point = np.asarray(result['positions'][0])
        cap_delta = np.array((0.3, 0.2, 0.0))
        expected = np.array((0.0, 1.0, 0.0)) + cap_delta / np.linalg.norm(cap_delta) * 0.5
        self.assertTrue(np.allclose(point, expected, atol=1e-7))
        self.assertAlmostEqual(signed_capsule_distance(point, capsule['start'], capsule['end'], 0.5), 0.0, places=7)

    def test_projects_axis_points_in_one_iteration(self):
        for half_axis in ((6, 0, 0), (3, -2, 4), (0, 0, 0)):
            with self.subTest(half_axis=half_axis):
                capsule = {'start': -np.array(half_axis), 'end': half_axis, 'radius': 0.5}
                result = solve_cloth(point_mesh((0, 0, 0)), material(), capsules=[capsule],
                                     masses=(1.0,), gravity=(0, 0, 0), substeps=1, iterations=1)
                point = result['positions'][0]
                self.assertAlmostEqual(np.linalg.norm(point), 0.5)
                self.assertAlmostEqual(np.dot(point, half_axis), 0.0)

    def test_sweeps_fast_cloth_crossing_stationary_capsule(self):
        # The diagonal path crosses the axis away from its starting closest point.
        capsule = {'start': (0, -1, 0), 'end': (0, 1, 0), 'radius': 0.25}
        result = solve_cloth(point_mesh((2, 3, 0)), material(), capsules=[capsule],
                             masses=(1.0,), gravity=(-8, -12, 0), dt=1.0,
                             substeps=1, iterations=8)
        point = np.asarray(result['positions'][0])
        self.assertGreaterEqual(signed_capsule_distance(point, capsule['start'], capsule['end'], 0.25), -1e-7)
        self.assertTrue(np.isfinite(point).all())

    def test_sweep_stops_at_first_end_cap_contact(self):
        capsule = {'start': (0, -1, 0), 'end': (0, 1, 0), 'radius': 0.5}
        result = solve_cloth(point_mesh((-1, 1.2, 0)), material(), capsules=[capsule],
                             masses=(1.0,), gravity=(2, 0, 0), dt=1.0,
                             substeps=1, iterations=1)
        point = np.asarray(result['positions'][0])
        self.assertTrue(np.allclose(point, (-np.sqrt(0.21), 1.2, 0), atol=1e-7))
        self.assertAlmostEqual(signed_capsule_distance(
            point, capsule['start'], capsule['end'], capsule['radius']), 0.0, places=7)

    def test_sweep_pushes_particle_to_leading_side_without_tangential_drag(self):
        # The support also slides up its axis. Only its normal motion should
        # carry a frictionless particle, even when it starts slightly inside.
        for start_x in (-2, -0.5, -0.25):
            with self.subTest(start_x=start_x):
                track = {'start': [(start_x, -2, 0), (2, -1, 0)],
                         'end': [(start_x, 2, 0), (2, 3, 0)], 'radius': 0.5}
                result = solve_cloth(point_mesh((0, 0, 0)), material(), capsules=[track],
                                     masses=(1.0,), gravity=(0, 0, 0), substeps=1, iterations=1)
                np.testing.assert_allclose(result['positions'][0], (2.5, 0, 0), atol=1e-8)
                self.assertEqual(result['unsatisfiable_contacts'], [])

    def test_swept_pin_reports_crossings_once_and_ignores_grazing(self):
        crossing = {'start': [(-2, -1, 0), (2, -1, 0), (-2, -1, 0)],
                    'end': [(-2, 1, 0), (2, 1, 0), (-2, 1, 0)], 'radius': 0.5}
        grazing = dict(crossing, start=np.array(crossing['start']) + (0, 0, 0.5),
                       end=np.array(crossing['end']) + (0, 0, 0.5))
        departing = {'start': [(0, -1, 0), (2, -1, 0), (3, -1, 0)],
                     'end': [(0, 1, 0), (2, 1, 0), (3, 1, 0)], 'radius': 0.5}
        result = solve_cloth(point_mesh((0, 0, 0)), material(), masses=(1.0,),
                             capsules=[grazing, crossing, departing], pinned_vertices=(0,),
                             substeps=2, iterations=1)
        self.assertEqual(result['positions'][0], [0, 0, 0])
        self.assertEqual(result['unsatisfiable_contacts'],
                         [{'vertex': 0, 'capsule': 1}, {'vertex': 0, 'capsule': 2}])

    def test_swinging_capsule_distinguishes_pin_crossing_from_near_miss(self):
        # Both pins are inside the swept bounds. Only the second is in
        # reach of the segment as it turns about its fixed midpoint.
        track = {'start': [(-2, -1, 0), (2, -1, 0)],
                 'end': [(2, 1, 0), (-2, 1, 0)], 'radius': 0.1}
        mesh = point_mesh((0.9, 0, 0))
        mesh['positions'].append((0, 0.5, 0))
        mesh['pattern_coordinates'].append((0, 0))
        result = solve_cloth(mesh, material(), capsules=[track], masses=(1.0, 1.0),
                             pinned_vertices=(0, 1), substeps=1, iterations=1)
        np.testing.assert_array_equal(result['positions'], mesh['positions'])
        self.assertEqual(result['unsatisfiable_contacts'], [{'vertex': 1, 'capsule': 0}])

    def test_swinging_side_keeps_free_particle_on_the_leading_face(self):
        track = {'start': [(-2, -1, 0), (2, -1, 0)],
                 'end': [(2, 1, 0), (-2, 1, 0)], 'radius': 0.1}
        result = solve_cloth(point_mesh((0, 0.5, 0)), material(), capsules=[track],
                             masses=(1.0,), gravity=(0, 0, 0), substeps=1, iterations=1)
        # The normal of the face sweeping left turns with the axis.
        leading_normal = np.array((-1, -2, 0)) / np.sqrt(5)
        self.assertGreaterEqual(np.dot(result['positions'][0], leading_normal), 0.1 - 1e-8)

    def test_moving_support_and_zero_friction_are_bounded(self):
        samples = {'start': [(0, -1, 0), (0.2, -1, 0)],
                   'end': [(0, 1, 0), (0.2, 1, 0)], 'radius': 0.5}
        zero = solve_cloth(point_mesh((0.4, 0, 0)), material(), capsules=[samples],
                           masses=(1.0,), friction=0.0, gravity=(0, 0, 0), dt=1 / 60,
                           substeps=1, iterations=6)
        point = np.asarray(zero['positions'][0])
        self.assertGreaterEqual(signed_capsule_distance(point, (0.2, -1, 0), (0.2, 1, 0), 0.5), -1e-7)
        self.assertEqual(zero['unsatisfiable_contacts'], [])

    def test_pinned_contact_is_preserved_and_reported(self):
        source = point_mesh((0.2, 0, 0))
        result = solve_cloth(source, material(), capsules=[{'start': (0, -1, 0),
                             'end': (0, 1, 0), 'radius': 0.5}], masses=(1.0,),
                             pinned_vertices=(0,), gravity=(0, 0, 0), substeps=1)
        self.assertEqual(result['positions'][0], [0.2, 0.0, 0.0])
        self.assertEqual(result['unsatisfiable_contacts'], [{'vertex': 0, 'capsule': 0}])

    def test_nonzero_friction_reduces_motion_relative_to_support(self):
        track = {'start': [(0, -1, 0), (0.1, -1, 0), (0.2, -1, 0)],
                 'end': [(0, 1, 0), (0.1, 1, 0), (0.2, 1, 0)], 'radius': 0.5}
        source = point_mesh((0.4, 0, 0))
        free_slide = solve_cloth(source, material(), capsules=[track], masses=(1.0,),
                                 friction=0.0, gravity=(0, 0.5, 0), dt=0.2,
                                 substeps=2, iterations=4)
        friction_slide = solve_cloth(source, material(), capsules=[track], masses=(1.0,),
                                     friction=1.0, gravity=(0, 0.5, 0), dt=0.2,
                                     substeps=2, iterations=4)
        self.assertLess(abs(friction_slide['positions'][0][1]),
                        abs(free_slide['positions'][0][1]))

    def test_swept_oblique_impact_limits_friction_by_normal_correction(self):
        capsule = {'start': (0, -4, 0), 'end': (0, 4, 0), 'radius': 0.5}
        # h = 0.5. The first prediction moves (-1, 0.5, 0), so the side
        # corrects x by 0.5 and friction can remove up to mu * 1 m/s in y.
        for friction, height in ((0.0, 1.5), (0.5, 1.25), (3.0, 1.0)):
            with self.subTest(friction=friction):
                result = solve_cloth(point_mesh((1, 0, 0)), material(), capsules=[capsule],
                                     masses=(1.0,), friction=friction, gravity=(-4, 2, 0),
                                     dt=1.0, substeps=2, iterations=4)
                np.testing.assert_allclose(result['positions'][0], (0.5, height, 0), atol=1e-8)

    def test_touching_capsule_cannot_reuse_another_capsules_friction(self):
        pushing = {'start': (0, -4, 0), 'end': (0, 4, 0), 'radius': 0.5}
        touching = {'start': [(1, -4, 0), (1, -4, 0), (3, -4, 0)],
                    'end': [(1, 4, 0), (1, 4, 0), (3, 4, 0)], 'radius': 0.5}
        # Only the first capsule supplies a 0.25 m correction in substep one.
        result = solve_cloth(point_mesh((0.25, 0, 0)), material(), capsules=[pushing, touching],
                             masses=(1.0,), friction=1.0, gravity=(0, 2, 0),
                             dt=1.0, substeps=2, iterations=4)
        self.assertAlmostEqual(result['positions'][0][1], 1.25)

    def test_swept_friction_uses_motion_at_the_contact_along_the_axis(self):
        track = {'start': [(0, -2, 0), (0.5, -2, 0), (0.5, -2, 0)],
                 'end': [(0, 2, 0), (0.5, 4, 0), (0.5, 4, 0)], 'radius': 0.5}
        # Halfway through the first substep the hit is 2/5 up the axis.
        # Sticking gives 2/5 of the upper end's vertical speed on release.
        result = solve_cloth(point_mesh((0.75, 0, 0)), material(), capsules=[track],
                             masses=(1.0,), friction=4.0, gravity=(0, 0, 0),
                             dt=1.0, substeps=2, iterations=1)
        self.assertAlmostEqual(result['positions'][0][1], 0.8)

    def test_sewn_panel_under_gravity_reports_distance_and_seam_gap(self):
        positions = [(0, 0.3, 0), (0.5, 0.3, 0), (0.5, 1.3, 0), (0, 1.3, 0),
                     (0.8, 0.3, 0), (1.3, 0.3, 0), (1.3, 1.3, 0), (0.8, 1.3, 0)]
        mesh = {'positions': positions, 'pattern_coordinates': [(x, y) for x, y, _ in positions],
                'panels': {
                    'left': {'triangles': [(0, 1, 2), (0, 2, 3)], 'grain_angle_deg': 0.0},
                    'right': {'triangles': [(4, 5, 6), (4, 6, 7)], 'grain_angle_deg': 0.0}},
                'stitch_pairs': [(1, 4, 0.0), (2, 7, 0.0)]}
        capsule = {'start': (-0.5, 0, 0), 'end': (1.8, 0, 0), 'radius': 0.12}
        result = solve_cloth(mesh, material(), capsules=[capsule], pinned_vertices=(0, 3),
                             gravity=(0, -9.81, 0), dt=1 / 30, substeps=4, iterations=24)
        final = np.asarray(result['positions'])
        signed = [signed_capsule_distance(p, capsule['start'], capsule['end'], capsule['radius']) for p in final]
        self.assertGreaterEqual(min(signed), -1e-6)
        self.assertLess(result['max_seam_gap'], 0.01)
        self.assertEqual(result['unsatisfiable_contacts'], [])

    def test_capsule_work_is_bounded_before_step(self):
        capsule = {'start': (0, 0, 0), 'end': (0, 1, 0), 'radius': 0.5}
        with self.assertRaises(ValueError):
            solve_cloth(point_mesh((1, 1, 1)), material(), masses=(1.0,),
                        capsules=[capsule] * 100000)


if __name__ == '__main__':
    unittest.main()
