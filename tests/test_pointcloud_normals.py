"""Statistical filtering and bounded neighborhoods for native point clouds."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from pointcloud_normals import nearest_neighbors, statistical_outlier_removal


def cloud(points, **attributes):
    return Mesh('scan', np.asarray(points, dtype=float), np.empty((0, 3), dtype=np.int64),
                attributes={k: np.asarray(v, dtype=float) for k, v in attributes.items()}, name='scan')


def brute_neighbors(points, k):
    points = np.asarray(points, dtype=float)
    result_i, result_d = [], []
    for query, point in enumerate(points):
        rows = [(float(np.linalg.norm(other - point)), i)
                for i, other in enumerate(points) if i != query]
        rows.sort(key=lambda row: (row[0], row[1]))
        result_i.append([i for _, i in rows[:k]])
        result_d.append([d for d, _ in rows[:k]])
    return np.asarray(result_i), np.asarray(result_d)


class NeighborhoodTests(unittest.TestCase):
    def test_matches_brute_force_on_duplicates_negative_cells_gaps_and_ties(self):
        points = np.array([
            [-2.0, -1.0, 0.0], [-2.0, -1.0, 0.0], [-1.0, -1.0, 0.0],
            [-3.0, -1.0, 0.0], [20.0, 4.0, 0.0], [21.0, 4.0, 0.0],
            [20.0, 5.0, 0.0], [20.0, 3.0, 0.0],
        ])
        expected_i, expected_d = brute_neighbors(points, 4)
        for repeat in range(2):
            actual_i, actual_d = nearest_neighbors(points, 4)
            np.testing.assert_array_equal(actual_i, expected_i)
            np.testing.assert_allclose(actual_d, expected_d, rtol=0, atol=0)
            self.assertTrue(np.all(actual_i != np.arange(len(points))[:, None]))

    def test_duplicates_exclude_only_query_index(self):
        points = [[0, 0, 0]] * 4
        indices, distances = nearest_neighbors(points, 3)
        np.testing.assert_array_equal(indices, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        np.testing.assert_array_equal(distances, np.zeros((4, 3)))

    def test_rejects_invalid_counts_coordinates_and_budgets(self):
        for points, k in (([[0, 0, 0]], 1), ([[0, 0, 0], [1, 0, 0]], 0),
                          ([[0, 0, 0], [1, 0, 0]], 2),
                          ([[0, 0, 0], [float('nan'), 0, 0]], 1)):
            with self.subTest(points=points, k=k), self.assertRaises(ValueError):
                nearest_neighbors(points, k)
        with self.assertRaises(ValueError):
            nearest_neighbors([[0, 0, 0], [1, 0, 0]], 1, max_scratch_bytes=1)
        with self.assertRaises(ValueError):
            nearest_neighbors([[0, 0, 0], [1, 0, 0]], 1, max_search_work=1)


class StatisticalOutlierTests(unittest.TestCase):
    def test_returns_aligned_selection_and_preserves_input(self):
        source = cloud([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [.01, .01, 0], [100, 100, 100]],
                       COLOR_0=[[i, 0, 0, 1] for i in range(5)],
                       NORMAL=[[0, 0, 1]] * 5)
        before = source.positions.copy()
        result, selected = statistical_outlier_removal(source, 2, 1.0)
        np.testing.assert_array_equal(selected, [0, 1, 2, 3])
        np.testing.assert_array_equal(result.positions, source.positions[selected])
        np.testing.assert_array_equal(result.attributes['COLOR_0'], source.attributes['COLOR_0'][selected])
        np.testing.assert_array_equal(result.attributes['NORMAL'], source.attributes['NORMAL'][selected])
        np.testing.assert_array_equal(source.positions, before)
        self.assertEqual(result.triangles.shape, (0, 3))

    def test_rejects_invalid_parameters_and_point_clouds(self):
        source = cloud([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        for k, ratio in ((0, 1), (3, 1), (1, -1), (1, float('nan')), (1, float('inf'))):
            with self.subTest(k=k, ratio=ratio), self.assertRaises(ValueError):
                statistical_outlier_removal(source, k, ratio)
        with self.assertRaises(ValueError):
            statistical_outlier_removal(source, 1, 1, max_scratch_bytes=1)
        with self.assertRaises(ValueError):
            statistical_outlier_removal(source, 1, 1, max_search_work=1)
        source.positions[0, 0] = float('inf')
        with self.assertRaises(ValueError):
            statistical_outlier_removal(source, 1, 1)

    @staticmethod
    def _shape_points(shape, count, rng):
        if shape == 'sphere':
            v = rng.normal(size=(count, 3))
            return v / np.linalg.norm(v, axis=1)[:, None]
        if shape == 'torus':
            u, v = rng.uniform(0, 2 * np.pi, (2, count))
            return np.column_stack(((1 + .35 * np.cos(v)) * np.cos(u),
                                    (1 + .35 * np.cos(v)) * np.sin(u), .35 * np.sin(v)))
        # Uniform samples from all six faces of a closed unit box.
        face = rng.integers(0, 3, count)
        sign = rng.choice((-1., 1.), count)
        points = rng.uniform(-1, 1, (count, 3))
        points[np.arange(count), face] = sign
        return points

    @staticmethod
    def _surface_distance(shape, points):
        points = np.asarray(points)
        if shape == 'sphere':
            return np.abs(np.linalg.norm(points, axis=1) - 1.0)
        if shape == 'torus':
            radial = np.hypot(points[:, 0], points[:, 1])
            return np.abs(np.hypot(radial - 1.0, points[:, 2]) - .35)
        return np.min(np.abs(np.abs(points) - 1.0), axis=1)

    def test_rejects_distant_clutter_and_retains_inlier_geometry(self):
        rng = np.random.default_rng(73)
        for shape in ('sphere', 'torus', 'box'):
            with self.subTest(shape=shape):
                clean = self._shape_points(shape, 360, rng)
                noisy = clean + rng.normal(0, .001, clean.shape)
                clutter = rng.uniform(12, 20, (36, 3))
                points = np.vstack((noisy, clutter))
                retained, selected = statistical_outlier_removal(cloud(points), 12, 1.0)
                retained_clutter = selected[selected >= len(noisy)]
                self.assertGreaterEqual(36 - len(retained_clutter), 35)
                self.assertLessEqual(len(retained.positions), len(noisy) + 1)
                # Surface distance allows the full six-sigma envelope of the
                # injected 0.001 coordinate noise while still detecting drift.
                inlier_rows = selected[selected < len(noisy)]
                self.assertGreaterEqual(len(inlier_rows), 350)
                distances = self._surface_distance(shape, retained.positions[selected < len(noisy)])
                self.assertLessEqual(float(distances.max()), .006)


if __name__ == '__main__':
    unittest.main()
