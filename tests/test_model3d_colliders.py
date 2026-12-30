"""Tests for bounded, single-mesh collision proxy generation."""
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_colliders import build_convex_collider
from opencad_manifold import solid_measure_report
from physics_contracts import validate_contract
from rig_models import Mesh


class Model3DColliderTests(unittest.TestCase):
    def source(self, points=None):
        if points is None:
            points = np.array([
                [-1.0, -0.5, -0.25], [2.0, -0.5, -0.25],
                [-1.0, 1.5, -0.25], [2.0, 1.5, -0.25],
                [-1.0, -0.5, 2.75], [2.0, -0.5, 2.75],
                [-1.0, 1.5, 2.75], [2.0, 1.5, 2.75],
                [0.25, 0.25, 0.25],
            ])
        return Mesh('asymmetric-source', np.asarray(points), np.empty((0, 3), dtype=np.int64))

    def test_numpy_fallback_encloses_translated_asymmetric_input_and_is_closed(self):
        offset = np.array([2**10, -(2**9), 2**8], dtype=np.int64)
        source = self.source(self.source().positions.astype(np.int64) + offset)
        result = build_convex_collider(source)

        proxy = result['mesh']
        self.assertEqual(proxy.name, 'asymmetric-source_col')
        self.assertEqual(result['method'], 'numpy-aabb')
        self.assertTrue(np.all(source.positions >= proxy.positions.min(axis=0)))
        self.assertTrue(np.all(source.positions <= proxy.positions.max(axis=0)))

        incidence = defaultdict(list)
        for tri in proxy.triangles:
            for a, b in zip(tri, np.roll(tri, -1)):
                incidence[tuple(sorted((int(a), int(b))))].append((int(a), int(b)))
        self.assertTrue(incidence)
        for directed in incidence.values():
            self.assertEqual(len(directed), 2)
            self.assertEqual(directed[0], directed[1][::-1])

        measured = solid_measure_report(proxy)
        self.assertEqual(measured['topology']['boundary_edges'], [])
        self.assertGreater(measured['signed_volume_m3'], 0)
        self.assertEqual(result['volume_m3'], measured['signed_volume_m3'])
        self.assertEqual(result['shape']['type'], 'convex-hull')
        self.assertEqual(result['shape']['source'], source.id)
        validate_contract(result['shape'], 'ColliderShape')
        self.assertIn('assumption', result['inertia_approx'])
        self.assertIn('unit', result['inertia_approx']['assumption'].lower())

    def test_explicit_scipy_reports_the_method_that_ran(self):
        try:
            import scipy.spatial  # noqa: F401
        except ImportError:
            self.skipTest('SciPy is not installed')
        result = build_convex_collider(self.source(), method='scipy')
        self.assertEqual(result['method'], 'scipy-convex-hull')
        self.assertGreater(solid_measure_report(result['mesh'])['signed_volume_m3'], 0)

    def test_explicit_scipy_fails_when_optional_dependency_is_missing(self):
        with patch.dict(sys.modules, {'scipy': None, 'scipy.spatial': None}):
            with self.assertRaisesRegex((ImportError, ValueError), 'SciPy|scipy|dependency|optional'):
                build_convex_collider(self.source(), method='scipy')

    def test_invalid_flat_and_duplicate_point_sets_are_rejected(self):
        invalid = [
            np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [np.nan, 0, 1]]),
            np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]),
            np.zeros((5, 3)),
        ]
        for points in invalid:
            with self.subTest(points=points), self.assertRaises(ValueError):
                build_convex_collider(self.source(points))

    def test_point_and_output_limits_are_checked(self):
        source = self.source()
        with self.assertRaisesRegex(ValueError, 'limit|budget|bound|exceed'):
            build_convex_collider(source, limits={'vertices': 4})

        with self.assertRaisesRegex(ValueError, 'limit|budget|bound|exceed'):
            build_convex_collider(source, limits={'triangles': 4})

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            build_convex_collider(self.source(), method='automatic')


if __name__ == '__main__':
    unittest.main()
