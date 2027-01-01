import math
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_threads import external_thread, internal_thread
from model3d_topology import topology_report


class ThreadTests(unittest.TestCase):
    def test_m12_mating_internal_sleeve_clearance_and_topology(self):
        pitch, length, clearance = 1.75, 4.1, 0.15
        for resolution in (24, 48):
            with self.subTest(resolution=resolution):
                male = external_thread(12, pitch, length, resolution=resolution)
                female = internal_thread(12, pitch, length, clearance_mm=clearance,
                                         wall_thickness_mm=2.0,
                                         resolution=resolution)
                for mesh in (male, female):
                    report = topology_report(mesh)
                    for key in ('boundary_edges', 'nonmanifold_edges',
                                'inconsistent_edges', 'degenerate_faces',
                                'isolated_vertices', 'duplicate_positions'):
                        self.assertFalse(report[key], key)
                    self.assertEqual(len(report['face_components']), 1)
                    p, t = mesh.positions, mesh.triangles
                    volume = np.einsum('ij,ij->i', p[t[:, 0]],
                                       np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6
                    self.assertGreater(volume, 0)

                def inner_samples(mesh):
                    points = mesh.positions
                    radii = np.hypot(points[:, 0], points[:, 2])
                    result = {}
                    # The 2 mm sleeve wall puts its outer skin well outside this bound.
                    for point, radius in zip(points, radii):
                        if 0.005 <= radius <= 0.0065:
                            y = round(float(point[1]), 12)
                            angle = round(math.atan2(-point[2], point[0]) %
                                          (2 * math.pi), 12)
                            result[(y, angle)] = float(radius)
                    return result

                male_radii = inner_samples(male)
                female_radii = inner_samples(female)
                # The 4.1 mm length ends partway through a turn. Exclude only
                # the clipped terminal ring; sample several complete interior rings.
                self.assertNotAlmostEqual(length / pitch,
                                          round(length / pitch))
                sections = {key[0] for key in male_radii
                            if 0.00025 < key[0] < length / 1000 - 0.00025}
                self.assertGreaterEqual(len(sections), 3)
                selected = [(key, radius) for key, radius in male_radii.items()
                            if key[0] in sections]
                self.assertGreater(len(selected), resolution * 3)
                for key, male_radius in selected:
                    self.assertIn(key, female_radii)
                    self.assertAlmostEqual(female_radii[key] - male_radius,
                                           clearance / 1000, delta=1e-12)

                def radial_at_angle(ring, angle):
                    vertices = sorted((a, r) for (y, a), r in ring.items()
                                      if y == section)
                    self.assertEqual(len(vertices), resolution)
                    unit = np.array((math.cos(angle), -math.sin(angle)))
                    for index, (a0, r0) in enumerate(vertices):
                        a1, r1 = vertices[(index + 1) % len(vertices)]
                        if index == len(vertices) - 1:
                            a1 += 2 * math.pi
                        sample_angle = angle if angle >= a0 else angle + 2 * math.pi
                        if not a0 <= sample_angle <= a1:
                            continue
                        p0 = np.array((r0 * math.cos(a0), -r0 * math.sin(a0)))
                        p1 = np.array((r1 * math.cos(a1), -r1 * math.sin(a1)))
                        delta = p1 - p0
                        cross = delta[0] * unit[1] - delta[1] * unit[0]
                        t = -(p0[0] * unit[1] - p0[1] * unit[0]) / cross
                        point = p0 + t * delta
                        return float(np.dot(point, unit))
                    self.fail('intermediate angle was not bracketed by ring vertices')

                # Measure the actual polygonal cross-section at every angular
                # midpoint, along the same ray for the male and female surfaces.
                for section in sorted(sections):
                    for j in range(resolution):
                        angle = 2 * math.pi * (j + 0.5) / resolution
                        male_radius = radial_at_angle(male_radii, angle)
                        female_radius = radial_at_angle(female_radii, angle)
                        self.assertAlmostEqual(female_radius - male_radius,
                                               clearance / 1000,
                                               delta=2e-6)

    def test_internal_sleeve_rejects_impossible_geometry_before_allocation(self):
        for kwargs in (
                {'clearance_mm': -0.01},
                {'clearance_mm': float('nan')},
                {'wall_thickness_mm': 0},
                {'wall_thickness_mm': 1e-6},
                {'wall_thickness_mm': True},
                {'resolution': 7}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                internal_thread(12, 1.75, 4.1, **kwargs)
        with patch('opencad_threads.np.empty', side_effect=AssertionError('allocated')):
            with self.assertRaises(ValueError):
                internal_thread(1, 1.75, 4.1, wall_thickness_mm=2)
            with self.assertRaises(ValueError):
                internal_thread(12, 1.75, 100, max_triangles=1000)

    def test_m12_partial_turn_and_topology(self):
        pitch, length, n = 1.75, 4.1, 32
        mesh = external_thread(12, pitch, length, resolution=n)
        p, t = mesh.positions, mesh.triangles
        report = topology_report(mesh)
        for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                    'degenerate_faces', 'isolated_vertices', 'duplicate_positions'):
            self.assertFalse(report[key], key)
        self.assertEqual(len(report['face_components']), 1)
        edges = Counter((int(a), int(b)) for face in t
                        for a, b in zip(face, np.roll(face, -1)))
        self.assertTrue(all(count == 1 and edges[b, a] == 1
                            for (a, b), count in edges.items()))
        volume = np.einsum('ij,ij->i', p[t[:, 0]],
                           np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6
        self.assertGreater(volume, 0)
        self.assertAlmostEqual(p[:, 1].min(), 0)
        self.assertAlmostEqual(p[:, 1].max(), length / 1000)
        self.assertAlmostEqual(np.linalg.norm(p[:, [0, 2]], axis=1).max(), .006)
        # At angle zero the crest repeats exactly one pitch later.
        self.assertAlmostEqual(p[0, 0], .006)
        self.assertAlmostEqual(p[n * n, 0], .006)
        self.assertAlmostEqual(p[n * n, 1] - p[0, 1], pitch / 1000)
        # A quarter turn about +Y advances the crest by a quarter pitch.
        self.assertAlmostEqual(p[(n // 4) * n + n // 4, 1], pitch / 4000)
        self.assertAlmostEqual(np.hypot(*p[(n // 4) * n + n // 4, [0, 2]]), .006)
        # Quarter-pitch offset at angle zero is on the 60-degree flank.
        expected = (6 - math.sqrt(3) * (pitch / 4 - pitch / 16)) / 1000
        self.assertAlmostEqual(p[(n // 4) * n, 0], expected)

    def test_validation_and_preflight(self):
        for args in [(12, 0, 3), (12, -1, 3), (1, 2, 3),
                     (12, float('nan'), 3), (12, 1, float('inf')),
                     (True, 1, 3), (12, 1, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                external_thread(*args)
        for opts in ({'resolution': 7}, {'resolution': True},
                     {'resolution': 32.0}, {'max_triangles': 0},
                     {'max_triangles': True}, {'max_triangles': 100}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                external_thread(12, 1.75, 4.1, **opts)
        with self.assertRaises(ValueError):
            external_thread(12, 1e-300, 1e300)
        with patch('opencad_threads.np.empty', side_effect=AssertionError('allocated')):
            with self.assertRaises(ValueError):
                external_thread(12, 1, 1000, max_triangles=1000)

    def test_triangle_budget_exact_boundary(self):
        mesh = external_thread(12, 1.75, 1, resolution=16)
        count = len(mesh.triangles)
        self.assertEqual(len(external_thread(12, 1.75, 1, resolution=16,
                                             max_triangles=count).triangles), count)
        with self.assertRaises(ValueError):
            external_thread(12, 1.75, 1, resolution=16, max_triangles=count - 1)

    def test_integral_turn_count_rounding(self):
        for opts in ({}, {'max_triangles': 6208}):
            with self.subTest(opts=opts):
                mesh = external_thread(4, 0.7, 2.1, **opts)
                self.assertEqual(len(mesh.triangles), 6208)
                self.assertEqual(mesh.positions[:, 1].max(), 2.1 / 1000)
        with self.assertRaises(ValueError):
            external_thread(4, 0.7, 2.1, max_triangles=6207)

    def test_zero_radius_root_rejected_before_allocation(self):
        with patch('opencad_threads.np.empty', side_effect=AssertionError('allocated')):
            with self.assertRaises(ValueError):
                external_thread(1.6237976320958225, 1.5, 1.5)


if __name__ == '__main__':
    unittest.main()
