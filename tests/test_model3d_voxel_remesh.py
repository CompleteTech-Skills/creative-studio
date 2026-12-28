"""Tests for the bounded post-extraction smoothing stage only."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mesh_voxel_remesh import taubin_smooth
from rig_errors import RigError


def tetrahedron():
    return (np.array([[1., 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]),
            np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))


def sphere():
    vertices = [np.array(v, dtype=float) for v in
                [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
             (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    for _ in range(3):
        cache, refined = {}, []
        def midpoint(a, b):
            key = tuple(sorted((a, b)))
            if key not in cache:
                v = vertices[a] + vertices[b]
                vertices.append(v / np.linalg.norm(v))
                cache[key] = len(vertices) - 1
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        faces = refined
    p = np.array(vertices)
    p *= (1 + 0.04 * np.random.default_rng(42).standard_normal(len(p)))[:, None]
    return p, np.array(faces)


def volume(p, t):
    return np.einsum('ij,ij->', p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])) / 6


class TaubinTests(unittest.TestCase):
    def test_duplicate_faces_are_rejected_in_either_winding(self):
        p, _ = tetrahedron()
        for duplicate in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
            for iterations in (0, 1):
                with self.subTest(duplicate=duplicate, iterations=iterations):
                    with self.assertRaises(RigError) as raised:
                        taubin_smooth(p[:3], np.array([[0, 1, 2], duplicate]), iterations)
                    self.assertEqual(raised.exception.report['code'], 'MODEL3D_TOPOLOGY')

    def test_zero_and_hand_computed_pair(self):
        p, t = tetrahedron()
        np.testing.assert_array_equal(taubin_smooth(p, t, 0), p)
        result = taubin_smooth(p, t, 1)
        # Each tetrahedron vertex has the other three as its neighbors.
        np.testing.assert_allclose(result, p * (1 / 3) * (1 + 0.53 * 4 / 3))
        np.testing.assert_array_equal(p, tetrahedron()[0])
        np.testing.assert_array_equal(t, tetrahedron()[1])

    def test_translation(self):
        p, t = sphere()
        shift = np.array([10., -20, 30])
        np.testing.assert_allclose(taubin_smooth(p + shift, t, 3),
                                   taubin_smooth(p, t, 3) + shift, atol=1e-13)

    def test_noisy_sphere_volume_winding_and_finite(self):
        p, t = sphere()
        smoothed = taubin_smooth(p, t, 8)
        neighbors = [set() for _ in p]
        for a, b, c in t:
            for x, y in ((a, b), (b, c), (c, a)):
                neighbors[x].add(y); neighbors[y].add(x)
        ordinary = p.copy()
        for _ in range(8):
            ordinary = np.array([v + .5 * (ordinary[list(n)].mean(axis=0) - v)
                                 for v, n in zip(ordinary, neighbors)])
        initial = volume(p, t)
        self.assertGreater(initial, 0)
        self.assertLess(abs(volume(smoothed, t) - initial), abs(volume(ordinary, t) - initial))
        before = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        after = np.cross(smoothed[t[:, 1]] - smoothed[t[:, 0]], smoothed[t[:, 2]] - smoothed[t[:, 0]])
        self.assertTrue(np.all(np.einsum('ij,ij->i', before, after) > 0))
        self.assertTrue(np.isfinite(smoothed).all())
        self.assertGreater(volume(smoothed, t), 0)

    def test_invalid_inputs_and_limits(self):
        p, t = tetrahedron()
        bad_p = p.copy(); bad_p[0, 0] = np.nan
        for positions, triangles, iterations in [(bad_p, t, 0), (p, t[:-1], 1),
                (np.vstack((p, [2, 2, 2])), t, 1), (p, t + 1, 1),
                (p, np.array([[-1, 2, 1], *t[1:]]), 1),
                (p, t.astype(float), 1), (p, t, -1), (p, t, True), (p, t, 129)]:
            with self.subTest(iterations=iterations), self.assertRaises(RigError):
                taubin_smooth(positions, triangles, iterations)
        for limits in ({'vertices': 3}, {'triangles': 3}, {'memory_bytes': 100}, {'solver_iterations': 1}):
            with self.subTest(limits=limits), self.assertRaises(RigError) as raised:
                taubin_smooth(p, t, 2, limits=limits)
            self.assertEqual(raised.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')


if __name__ == '__main__':
    unittest.main()
