"""Regression tests for deterministic sampled triangle-surface error."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_lod_error import compare_surfaces


def exhaustive_point_triangle_distance(point, triangle):
    """Independent closest point calculation by checking face and all edges."""
    p = np.asarray(point, dtype=float)
    a, b, c = np.asarray(triangle, dtype=float)
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    norm2 = np.dot(normal, normal)
    projected = p - normal * (np.dot(p - a, normal) / norm2)
    v0, v1, v2 = ab, ac, projected - a
    d00, d01, d11 = np.dot(v0, v0), np.dot(v0, v1), np.dot(v1, v1)
    d20, d21 = np.dot(v2, v0), np.dot(v2, v1)
    denom = d00 * d11 - d01 * d01
    u = (d11 * d20 - d01 * d21) / denom
    v = (d00 * d21 - d01 * d20) / denom
    if u >= 0 and v >= 0 and u + v <= 1:
        return float(np.linalg.norm(p - projected))
    best = np.inf
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = np.clip(np.dot(p - start, edge) / np.dot(edge, edge), 0., 1.)
        best = min(best, float(np.linalg.norm(p - (start + t * edge))))
    return best


def sampled_points(vertices, faces, spacing):
    """Dense deterministic barycentric points used only to audit the bound."""
    points = []
    for face in faces:
        tri = vertices[face]
        longest = max(np.linalg.norm(tri[(i + 1) % 3] - tri[i]) for i in range(3))
        divisions = max(1, int(np.ceil(longest / spacing)))
        for i in range(divisions + 1):
            for j in range(divisions + 1 - i):
                points.append(tri[0] + (i / divisions) * (tri[1] - tri[0])
                              + (j / divisions) * (tri[2] - tri[0]))
    return np.asarray(points)


def nearest_exhaustive(points, vertices, faces):
    triangles = vertices[faces]
    return np.array([min(exhaustive_point_triangle_distance(point, tri) for tri in triangles)
                     for point in points])


class Model3DLodErrorTests(unittest.TestCase):
    def test_parallel_patches_report_known_offset_and_conservative_bound(self):
        base = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        lifted = base + [0., 0., .125]
        faces = np.array([[0, 1, 2]])
        result = compare_surfaces(base, faces, lifted, faces, sample_spacing_m=.2)
        self.assertAlmostEqual(result['a_to_b_sample_max_m'], .125, places=12)
        self.assertAlmostEqual(result['b_to_a_sample_max_m'], .125, places=12)
        self.assertAlmostEqual(result['max_error_m'], .125, places=12)
        self.assertGreaterEqual(result['conservative_bound_m'], result['max_error_m'])

    def test_closest_projection_covers_face_interior_and_edge(self):
        target = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        target_faces = np.array([[0, 1, 2]])
        # One face-interior projection and one point whose projection is beyond
        # the hypotenuse, where the closest point lies on the edge.
        points = np.array([[.5, .5, .3], [1.5, 1.5, .4], [0., 0., .2]])
        point_faces = np.array([[0, 1, 2]])
        result = compare_surfaces(points, point_faces, target, target_faces, sample_spacing_m=10.)
        expected = max(exhaustive_point_triangle_distance(point, target) for point in points)
        self.assertAlmostEqual(result['a_to_b_sample_max_m'], expected, places=12)
        # The in-plane distance from (1.5, 1.5) to x + y = 2 is
        # sqrt(.5**2 + .5**2), in addition to the .4 normal offset.
        self.assertAlmostEqual(expected, np.sqrt(.4**2 + .5), places=12)

    def test_nearest_triangle_matches_exhaustive_oracle_on_unequal_tessellation(self):
        # A coarser upper surface spans two triangles while the lower surface
        # uses a diagonal fan and a small elevated feature.
        coarse = np.array([[0., 0., 0.], [3., 0., 0.], [3., 2., 0.], [0., 2., 0.]])
        coarse_faces = np.array([[0, 1, 2], [0, 2, 3]])
        fine = np.array([[0., 0., .1], [1., 0., .1], [2., 0., .1], [3., 0., .1],
                         [0., 1., .1], [1., 1., .1], [2., 1., .1], [3., 1., .1],
                         [0., 2., .1], [1., 2., .1], [2., 2., .1], [3., 2., .1]])
        fine_faces = []
        for y in range(2):
            for x in range(3):
                i = y * 4 + x
                fine_faces.extend(([i, i + 1, i + 5], [i, i + 5, i + 4]))
        result = compare_surfaces(coarse, coarse_faces, fine, np.array(fine_faces), sample_spacing_m=.37)
        oracle = nearest_exhaustive(coarse, fine, np.array(fine_faces))
        self.assertAlmostEqual(result['a_to_b_sample_max_m'], float(oracle.max()), places=12)

    def test_reversing_face_order_does_not_change_measurement(self):
        a = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [2., 2., .2]])
        af = np.array([[0, 1, 2], [1, 3, 2]])
        b = a.copy()
        b[:, 2] += .03
        bf = af.copy()
        first = compare_surfaces(a, af, b, bf, sample_spacing_m=.23)
        second = compare_surfaces(a, af[::-1], b, bf[::-1], sample_spacing_m=.23)
        self.assertEqual(first, second)

    def test_removed_feature_and_dense_samples_stay_inside_bound(self):
        detailed = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., 0.],
                             [0., 2., 0.], [1., 1., .4]])
        detailed_faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        flat = detailed[:4]
        flat_faces = np.array([[0, 1, 2], [0, 2, 3]])
        result = compare_surfaces(detailed, detailed_faces, flat, flat_faces, sample_spacing_m=.31)
        dense_a = sampled_points(detailed, detailed_faces, .04)
        dense_b = sampled_points(flat, flat_faces, .04)
        dense_error = max(float(nearest_exhaustive(dense_a, flat, flat_faces).max()),
                          float(nearest_exhaustive(dense_b, detailed, detailed_faces).max()))
        self.assertGreater(result['max_error_m'], 0.)
        self.assertGreaterEqual(result['conservative_bound_m'], dense_error)


if __name__ == '__main__':
    unittest.main()
