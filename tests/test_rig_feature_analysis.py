"""Offline geometric checks for conservative CAD feature analysis."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_models import Mesh
from cad_feature_diag import analyze_cad_features


def mesh(points, faces):
    return Mesh('fixture', np.asarray(points, dtype=float), np.asarray(faces, dtype=np.int64))


def edge_record(result, classification):
    return next(edge for edge in result['edges'] if edge['classification'] == classification)


class CadFeatureAnalysisTests(unittest.TestCase):
    def test_right_angle_inside_corner_and_world_endpoints(self):
        # Two outward-oriented patches meet along the x axis at a right angle.
        obj = mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                   [(0, 1, 2), (1, 0, 3)])
        result = analyze_cad_features(obj)
        edge = edge_record(result, 'concave')
        self.assertAlmostEqual(edge['dihedral_angle_deg'], 90, places=6)
        self.assertEqual({tuple(p) for p in edge['endpoints']}, {(0., 0., 0.), (1., 0., 0.)})
        self.assertIn(edge['severity'], ('moderate', 'high'))

    def test_outward_cube_edge_is_convex(self):
        # Adjacent outward cube faces: bottom and the y=0 side.
        obj = mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                   [(0, 2, 1), (0, 1, 3)])
        result = analyze_cad_features(obj)
        edge = edge_record(result, 'convex')
        self.assertAlmostEqual(edge['dihedral_angle_deg'], 90, places=6)

    def test_thin_web_requires_overlapping_opposing_patches(self):
        # Two 2x1 meter parallel plates with a 0.2 mm clear separation.
        obj = mesh([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0),
                    (0, 0, .0002), (2, 0, .0002), (2, 1, .0002), (0, 1, .0002)],
                   [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)])
        result = analyze_cad_features(obj, thin_web_threshold_mm=.5)
        self.assertTrue(result['thin_webs'])
        self.assertAlmostEqual(result['thin_webs'][0]['thickness_mm'], .2, places=6)
        self.assertGreater(result['thin_webs'][0]['overlap_area'], 0)

    def test_nearby_disjoint_plates_are_not_a_web(self):
        obj = mesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                    (3, 0, .0002), (4, 0, .0002), (4, 1, .0002), (3, 1, .0002)],
                   [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)])
        self.assertEqual(analyze_cad_features(obj, thin_web_threshold_mm=.5)['thin_webs'], [])

    def test_large_mesh_reports_thin_web_check_skipped(self):
        # Above the bounded patch-analysis budget, absence of findings is not
        # reported as a completed thin-web check.
        points, faces = [], []
        for i in range(257):
            x = float(i * 2)
            base = len(points)
            points.extend([(x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0)])
            faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
        result = analyze_cad_features(mesh(points, faces))
        self.assertEqual(result['thin_web_check']['status'], 'skipped_mesh_limit')
        self.assertEqual(result['thin_web_check']['max_triangles'], 512)

    def test_smooth_control_has_no_sharp_corner(self):
        # A shallow tessellated bend stays below the default sharp-angle cut.
        obj = mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, .05)],
                   [(0, 1, 2), (1, 0, 3)])
        result = analyze_cad_features(obj)
        self.assertFalse(any(e['classification'] in ('convex', 'concave') for e in result['edges']))

    def test_rigid_motion_preserves_classification_and_angle(self):
        points = np.asarray([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=float)
        faces = [(0, 1, 2), (1, 0, 3)]
        base = analyze_cad_features(mesh(points, faces))
        angle = edge_record(base, 'concave')['dihedral_angle_deg']
        rotation = np.asarray([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float)
        moved = analyze_cad_features(mesh(points @ rotation.T + [13, -7, 4], faces))
        self.assertAlmostEqual(edge_record(moved, 'concave')['dihedral_angle_deg'], angle, places=6)
        self.assertEqual(len(base['edges']), len(moved['edges']))

    def test_boundaries_inconsistent_winding_and_nonmanifold_are_reported(self):
        # Three faces share edge (0,1), one pair shares a same-direction edge,
        # and an unrelated triangle has boundary edges.
        obj = mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0),
                    (0, 0, 1), (3, 0, 0), (4, 0, 0), (3, 1, 0),
                    (6, 0, 0), (6, 1, 0), (7, 0, 1), (7, -1, 0)],
                   [(0, 1, 2), (1, 0, 3), (0, 1, 4), (5, 6, 7),
                    (8, 9, 10), (8, 9, 11)])
        result = analyze_cad_features(obj)
        classes = {e['classification'] for e in
                   result['edges'] + result['unreliable_edges']}
        self.assertIn('nonmanifold', classes)
        self.assertIn('boundary', classes)
        self.assertIn('inconsistent_winding', classes)

    def test_invalid_tolerances_and_source_immutability(self):
        obj = mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                   [(0, 1, 2), (1, 0, 3)])
        before_positions = obj.positions.copy()
        before_triangles = obj.triangles.copy()
        for value in (-1, 0, float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                analyze_cad_features(obj, min_fillet_radius_mm=value)
        for value in (-1, 0, float('nan'), True):
            with self.subTest(web_threshold=value), self.assertRaises((ValueError, TypeError)):
                analyze_cad_features(obj, thin_web_threshold_mm=value)
        analyze_cad_features(obj)
        np.testing.assert_array_equal(obj.positions, before_positions)
        np.testing.assert_array_equal(obj.triangles, before_triangles)


if __name__ == '__main__':
    unittest.main()
