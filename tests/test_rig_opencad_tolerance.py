"""Sampled wall measurements on indexed, outward-wound solids."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from opencad_tolerance import overhang_area_report, wall_thickness_report


def box(dimensions):
    p = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                  [0,0,1], [1,0,1], [1,1,1], [0,1,1]], dtype=float) * dimensions
    t = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7],
                  [0,1,5], [0,5,4], [1,2,6], [1,6,5],
                  [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
    return Mesh('box', p, t)


def notched_prism(polygon):
    positions = np.array([(x, y, z) for z in (0, 1) for x, y in polygon])
    top = [(0, 1, 4), (0, 4, 5), (0, 5, 7), (5, 6, 7),
           (1, 2, 3), (1, 3, 4)]
    caps = [tuple(reversed(face)) for face in top] + [tuple(i + 8 for i in face) for face in top]
    sides = []
    for i in range(8):
        j = (i + 1) % 8
        sides.extend([(i, j, j + 8), (i, j + 8, i + 8)])
    return Mesh('notch', positions, np.array(caps + sides))


class WallTests(unittest.TestCase):
    def test_exact_wall_limit(self):
        limit = 1000 / 1024
        mesh = box([49 / 1024, 49 / 1024, 1 / 1024])
        report = wall_thickness_report(mesh, min_wall_mm=limit)
        self.assertEqual(report['violations'], [])
        self.assertEqual(report['sampled_minimum_mm'], limit)
        self.assertEqual(len(report['samples']), 12)

    def test_thinner_than_limit_even_when_display_rounds_to_limit(self):
        mesh = box([1, 1, 1 / 1024])
        mesh.positions[:4, 2] = 2**-65
        report = wall_thickness_report(mesh, min_wall_mm=1000 / 1024)
        self.assertEqual([s['source_face'] for s in report['violations']], [0, 1, 2, 3])

    def test_minimum_breaks_rounded_tie(self):
        mesh = box([1, 1, 1])
        mesh.positions[mesh.positions[:, 0] == 0, 0] = 2**-55
        report = wall_thickness_report(mesh, min_wall_mm=1000)
        self.assertEqual(report['minimum_sample']['source_face'], 6)
        self.assertIn(report['minimum_sample'], report['violations'])

    def test_translated_integer_box(self):
        mesh = box([3, 6, 6])
        mesh.positions = mesh.positions.astype(np.int64)
        mesh.positions[:, 0] += 2**53
        self.assertAlmostEqual(wall_thickness_report(mesh)['sampled_minimum_mm'], 3000)

    def test_unused_vertex_does_not_change_report(self):
        mesh = box([.01, .01, .0004])
        expected = wall_thickness_report(mesh)
        mesh.positions = np.vstack((mesh.positions, [1e9, 0, 0]))
        self.assertEqual(wall_thickness_report(mesh), expected)

    def test_subdivided_cube_preserves_unaffected_rays(self):
        # The short edge can disappear when translated by one, or its
        # squared length can underflow even with vertex 1 as the origin.
        for length in (2**-55, 2**-600):
            cube = box([1, 1, 1])
            cube.positions[:, 0] -= 1
            cube.positions = np.vstack((cube.positions, [-length, 0, 0]))
            cube.triangles[[0, 4]] = [[0, 2, 8], [0, 8, 5]]
            cube.triangles = np.vstack((cube.triangles, [8, 2, 1], [8, 1, 5]))
            for first in (0, 1):
                with self.subTest(length=length, first=first):
                    order = np.arange(9)
                    order[[0, 1]] = [first, 1 - first]
                    mesh = Mesh('cube', cube.positions[order], order[cube.triangles])
                    with np.errstate(invalid='raise', divide='raise'):
                        report = wall_thickness_report(mesh, min_wall_mm=1000)
                    self.assertEqual([s['source_face'] for s in report['samples']], list(range(12)))
                    self.assertEqual([s['thickness_mm'] for s in report['samples']], [1000] * 12)
                    self.assertEqual(report['violations'], [])
                    # Only the new centroids lie within tolerance of the x=0 wall.
                    self.assertEqual(report['unresolved_samples'], [
                        dict(source_face=i, reason='ambiguous first hit') for i in (12, 13)])

    def test_grazing_notch(self):
        # A ray from face 15 grazes the vertical edge at the notch tip.
        polygon = [(0, 0), (2, 0), (2, 2), (4/3, 4/3), (0, 2)]
        self.assert_grazing_unresolved(polygon, 1)

    def test_grazing_shallow_notch(self):
        # Rounding the centroid one ulp above the tip separates the two
        # computed ray distances by much more than the spatial tolerance.
        polygon = [(0, 0), (3, 0), (3, 2 + 3 * 2**-20), (1.5, 2), (0, 3)]
        self.assert_grazing_unresolved(polygon, 3)

    def test_grazing_shallow_approach(self):
        # The shallow incoming face puts the computed hit short of the
        # steep departing face, even though the ray grazes their edge.
        polygon = [(0, 0), (3, 0), (3, 3), (1.5, 2),
                   (.75, 2 + 3 * 2**-20), (0, 3)]
        self.assert_grazing_unresolved(polygon, 3)

    def assert_grazing_unresolved(self, polygon, height):
        n = len(polygon)
        positions = np.array([(x, y, z) for z in (0, height) for x, y in polygon])
        top = [(0, 1, 3), (1, 2, 3)] + [(0, i, i + 1) for i in range(3, n - 1)]
        caps = [tuple(reversed(face)) for face in top] + [tuple(i + n for i in face) for face in top]
        sides = []
        for i in range(n):
            j = (i + 1) % n
            sides.extend([(i, j, j + n), (i, j + n, i + n)])
        mesh = Mesh('notch', positions, np.array(caps + sides))
        source = len(mesh.triangles) - 1
        departing, approaching = len(caps) + 4, len(caps) + 7
        for swap in (False, True):
            if swap:
                mesh.triangles[[departing, approaching]] = mesh.triangles[[approaching, departing]]
            report = wall_thickness_report(mesh, min_wall_mm=2000)
            self.assertIn(source, [item['source_face'] for item in report['unresolved_samples']])
            self.assertNotIn(source, [item['source_face'] for item in report['samples']])
            self.assertNotIn(source, [item['source_face'] for item in report['violations']])

    def test_crease_excludes_triangle_extension(self):
        # Face 27 casts along +x at y=.5. The nearer plane ends just
        # below the ray. Cycle its vertices to exercise all three edges.
        d = 2**-44
        mesh = notched_prism([(0, 0), (1, 0), (1, 1), (.75, .375 - d),
                              (.5, .5 - d), (.25, .75 - d), (.125, .875), (0, .75)])
        for turn in range(3):
            with self.subTest(turn=turn):
                mesh.triangles[18] = np.roll(mesh.triangles[18], 1)
                report = wall_thickness_report(mesh, min_wall_mm=500 - 1500*d)
                sample = next(s for s in report['samples'] if s['source_face'] == 27)
                self.assertEqual(sample['hit_face'], 21)
                self.assertEqual(sample['thickness_mm'], 500 - 1000*d)
                self.assertNotIn(sample, report['violations'])

    def test_coplanar_seams(self):
        # Face 0's ray lands on the diagonal shared by the two top faces.
        cube = box([1, 1, 1])
        cube.triangles[2:4] = [[4, 5, 7], [5, 6, 7]]
        cube_report = wall_thickness_report(cube)
        sample = next(item for item in cube_report['samples'] if item['source_face'] == 0)
        self.assertAlmostEqual(sample['thickness_mm'], 1000)

    def test_ray_along_notch_floor_is_unresolved(self):
        mesh = notched_prism([(0, 0), (3, 0), (3, 3), (2, 3),
                              (2, 2), (1, 2), (1, 3), (0, 3)])
        for swap in (False, True):
            if swap:
                mesh.triangles[[20, 22]] = mesh.triangles[[22, 20]]
            report = wall_thickness_report(mesh)
            self.assertIn(27, [item['source_face'] for item in report['unresolved_samples']])
            self.assertNotIn(27, [item['source_face'] for item in report['samples']])

    def test_near_parallel_notch_crossings_are_unresolved(self):
        # Face 27 exits at x=.375 and reenters at .625 before the far wall.
        d = 2**-45
        # Move the shoulders in the second case so adjacent edges fall
        # outside the intersection tolerance and cannot mask the crossings.
        for height, shoulder_x in ((.75, .125), (.505, .249)):
            with self.subTest(height=height):
                mesh = notched_prism([(0, 0), (1, 0), (1, height), (.75, .5 + d),
                                      (.5, .5 - d), (.25, .5 + d), (shoulder_x, height), (0, .75)])
                report = wall_thickness_report(mesh, min_wall_mm=500)
                self.assertNotIn(27, [item['source_face'] for item in report['samples']])
                self.assertIn(dict(source_face=27, reason='ambiguous first hit'),
                              report['unresolved_samples'])

    def test_near_origin_notch_is_unresolved(self):
        mesh = notched_prism([(0, 0), (1, 0), (1, 1), (6e-13, 1),
                              (6e-13, .5), (3e-13, .5), (3e-13, 1), (0, 1)])
        report = wall_thickness_report(mesh)
        self.assertIn(27, [item['source_face'] for item in report['unresolved_samples']])
        self.assertNotIn(27, [item['source_face'] for item in report['samples']])

    def test_plate_and_rotation(self):
        mesh = box([.01, .01, .0004])
        report = wall_thickness_report(mesh, min_wall_mm=1.2)
        self.assertAlmostEqual(report['sampled_minimum_mm'], .4)
        self.assertTrue(report['violations'])
        self.assertEqual(report['unresolved_samples'], [])
        self.assertFalse(report['global_minimum_certified'])
        hit = min(report['violations'], key=lambda x: x['thickness_mm'])
        self.assertNotEqual(hit['source_face'], hit['hit_face'])
        angle = .71
        mesh.positions = mesh.positions @ np.array([[np.cos(angle), 0, np.sin(angle)], [0,1,0], [-np.sin(angle),0,np.cos(angle)]])
        rotated = wall_thickness_report(mesh, min_wall_mm=1.2)
        self.assertAlmostEqual(rotated['sampled_minimum_mm'], .4)

    def test_thick_box(self):
        report = wall_thickness_report(box([.005, .006, .007]), min_wall_mm=1.2)
        self.assertAlmostEqual(report['sampled_minimum_mm'], 5)
        self.assertEqual(report['violations'], [])

    def test_unsuitable_meshes(self):
        mesh = box([.01]*3)
        mesh.triangles = mesh.triangles[:-1]
        with self.assertRaisesRegex(ValueError, 'suitable'):
            wall_thickness_report(mesh)
        mesh = box([.01]*3)
        mesh.triangles = mesh.triangles[:, ::-1]
        with self.assertRaisesRegex(ValueError, 'outward'):
            wall_thickness_report(mesh)

    def test_multiple_shells_rejected(self):
        mesh = box([.01]*3)
        other = box([.01]*3)
        mesh.positions = np.vstack((mesh.positions, other.positions + [.02, 0, 0]))
        mesh.triangles = np.vstack((mesh.triangles, other.triangles + 8))
        with self.assertRaisesRegex(ValueError, 'single'):
            wall_thickness_report(mesh)

    def test_unresolved_sample_is_reported(self):
        # Isolate the ray behavior on a single open face by substituting the
        # suitability result; real open meshes are rejected before ray casting.
        mesh = box([.01]*3)
        mesh.triangles = mesh.triangles[:1]
        with patch('opencad_tolerance.solid_measure_report', return_value={
                'components': [{'signed_volume_m3': 1.0}]}):
            report = wall_thickness_report(mesh)
        self.assertIsNone(report['sampled_minimum_mm'])
        self.assertEqual(report['unresolved_samples'], [
            {'source_face': 0, 'reason': 'no forward hit'}])
        self.assertEqual(report['violations'], [])

    def test_work_budget_precedes_solid_and_ray_arrays(self):
        with patch('opencad_tolerance.solid_measure_report', side_effect=AssertionError('too late')):
            with self.assertRaisesRegex(ValueError, 'work'):
                wall_thickness_report(box([.01]*3), max_intersections=143)

    def test_bad_parameters(self):
        for value in [0, -1, float('nan'), True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                wall_thickness_report(box([.01]*3), min_wall_mm=value)


class OverhangAreaTests(unittest.TestCase):
    def test_plate_contact_and_area_report(self):
        mesh = box([.01, .02, .03])
        report = overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=45)
        # Both downward triangles lie on the plate. Contact is reported
        # separately and does not count as unsupported overhang area.
        self.assertEqual(report['buildplate_faces'], [0, 1])
        self.assertEqual(report['affected_faces'], [])
        self.assertEqual(report['affected_area_m2'], 0)
        self.assertAlmostEqual(report['total_surface_area_m2'], 2 * (.01*.02 + .01*.03 + .02*.03))
        self.assertEqual(report['area_fraction'], 0)

    def test_build_axis_rotation_and_scale_preserve_face_classification(self):
        mesh = box([.01, .02, .03])
        base = overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=45)
        # Rotate Z-up to Y-up and express that same build axis in the new frame.
        rotated = box([.01, .03, .02])
        rotated.positions = mesh.positions @ np.array([[1,0,0], [0,0,-1], [0,1,0]])
        turned = overhang_area_report(rotated, build_plate_normal=(0, 1, 0), max_overhang_deg=45)
        self.assertEqual(turned['buildplate_faces'], base['buildplate_faces'])
        self.assertEqual(turned['affected_faces'], base['affected_faces'])
        enlarged = box([.02, .04, .06])
        scaled = overhang_area_report(enlarged, build_plate_normal=(0, 0, 1), max_overhang_deg=45)
        self.assertEqual(scaled['affected_faces'], base['affected_faces'])
        self.assertAlmostEqual(scaled['area_fraction'], base['area_fraction'])
        self.assertAlmostEqual(scaled['total_surface_area_m2'], 4 * base['total_surface_area_m2'])

    def test_threshold_equality_and_reversed_winding(self):
        mesh = box([.01, .02, .03])
        # A face whose angle is exactly the threshold is not selected: the
        # support convention is strict rather than inclusive.
        at_zero = overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=0)
        self.assertEqual(at_zero['affected_faces'], [])
        mesh.triangles = mesh.triangles[:, ::-1]
        with self.assertRaisesRegex(ValueError, 'outward'):
            overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=45)

    def test_different_tessellations_preserve_surface_area_report(self):
        first = box([.01, .02, .03])
        second = box([.01, .02, .03])
        # Flip the top and bottom face diagonals while keeping the same planar
        # surfaces and outward winding.
        second.triangles[0:2] = [[0, 3, 1], [1, 3, 2]]
        second.triangles[2:4] = [[4, 5, 7], [5, 6, 7]]
        a = overhang_area_report(first, build_plate_normal=(0, 0, 1), max_overhang_deg=45)
        b = overhang_area_report(second, build_plate_normal=(0, 0, 1), max_overhang_deg=45)
        self.assertAlmostEqual(a['total_surface_area_m2'], b['total_surface_area_m2'])
        self.assertAlmostEqual(a['affected_area_m2'], b['affected_area_m2'])
        self.assertAlmostEqual(a['area_fraction'], b['area_fraction'])

    def test_sixty_degree_surface_overhang_matches_support_convention(self):
        # A detached triangle has a downward normal 60 degrees from the
        # build axis. An unused lower vertex defines the plate plane.
        from cad_print_support import select_support_sites
        from math import sqrt

        vertices = np.array([[0, 0, 2], [1, 0, 2], [0, 1, 2-sqrt(3)], [0, 0, 0]])
        faces = np.array([[0, 2, 1]])
        mesh = Mesh('sixty-degree-overhang', vertices, faces)
        with patch('opencad_tolerance.solid_measure_report', return_value={
                'components': [{'signed_volume_m3': 1.0}]}):
            report = overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=45)
            at_threshold = overhang_area_report(
                mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=60)
        # Rotate Z-up to Y-up for the existing support selector.
        y_up = vertices @ np.array([[1,0,0], [0,0,-1], [0,1,0]])
        support = select_support_sites(y_up, faces, overhang_deg=45, buildplate_y=0)
        self.assertTrue(report['affected_faces'])
        self.assertEqual(at_threshold['affected_faces'], [])
        self.assertNotIn(report['affected_faces'][0], [site['face'] for site in support['sites']])
        self.assertAlmostEqual(report['area_fraction'], report['affected_area_m2'] / report['total_surface_area_m2'])

    def test_matches_y_up_support_plate_classification(self):
        from cad_print_support import select_support_sites

        mesh = box([.01, .02, .03])
        # Map Z-up coordinates to the support module's Y-up convention.
        vertices = mesh.positions @ np.array([[1,0,0], [0,0,-1], [0,1,0]])
        report = overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=45)
        support = select_support_sites(vertices, mesh.triangles, overhang_deg=45, buildplate_y=0)
        self.assertEqual(report['buildplate_faces'], support['buildplate_faces'])

    def test_rejects_degenerate_axis_angle_and_work(self):
        mesh = box([.01, .02, .03])
        for axis in ((0, 0, 0), (float('nan'), 0, 1), (True, 0, 1)):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                overhang_area_report(mesh, build_plate_normal=axis, max_overhang_deg=45)
        for angle in (-1, 91, float('inf'), True):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=angle)
        with self.assertRaisesRegex(ValueError, 'work'):
            overhang_area_report(mesh, build_plate_normal=(0, 0, 1), max_overhang_deg=45,
                                 max_triangles=1)


if __name__ == '__main__':
    unittest.main()
