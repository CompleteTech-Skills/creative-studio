"""Acceptance tests for bounded, explicitly requested SVG curve extrusion."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vector_svg import IDENTITY, parse_svg
from vector_svg_extrude import extrude_shape
from opencad_manifold import solid_measure_report


def parse_path(data, *, fill_rule='evenodd', extra=''):
    source = (f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
              f'<path fill="black" fill-rule="{fill_rule}" {extra} d="{data}"/></svg>')
    return parse_svg(source.encode()).layers[0].node


def solid(shape, matrix=IDENTITY, meters_per_unit=.001, tolerance=.00005):
    return extrude_shape(shape, matrix, meters_per_unit, .002,
                         curve_tolerance_m=tolerance)


class CurvedExtrusionTests(unittest.TestCase):
    def assert_closed_positive(self, geometry):
        mesh = geometry.meshes[0]
        report = solid_measure_report(mesh)
        self.assertEqual(len(report['components']), 1)
        self.assertEqual(report['components'][0]['unavailable_reasons'], [])
        self.assertEqual(report['components'][0]['euler_characteristic'], 0
                         if self._has_hole else 2)
        self.assertGreater(report['signed_volume_m3'], 0)
        self.assertFalse(report['topology']['boundary_edges'])
        self.assertFalse(report['topology']['nonmanifold_edges'])
        self.assertFalse(report['topology']['inconsistent_edges'])
        self.assertFalse(report['topology']['degenerate_faces'])

    def test_circle_badge_with_curved_hole_has_expected_radii_and_solid(self):
        self._has_hole = True
        item = parse_path('M10 2 A8 8 0 1 1 10 18 A8 8 0 1 1 10 2 Z '
                          'M10 6 A4 4 0 1 0 10 14 A4 4 0 1 0 10 6 Z')
        geometry = solid(item)
        mesh = geometry.meshes[0]
        points = mesh.positions[:len(mesh.positions) // 2]
        radii = np.hypot(points[:, 0] - .01, points[:, 1] + .01)
        self.assertAlmostEqual(max(radii), .008, delta=.00005)
        self.assertAlmostEqual(min(radii), .004, delta=.00005)
        np.testing.assert_allclose(mesh.positions[:, 2].min(), 0)
        np.testing.assert_allclose(mesh.positions[:, 2].max(), .002)
        self.assert_closed_positive(geometry)

    def test_cubic_silhouette_flipped_nonuniform_ancestor_transform(self):
        self._has_hole = False
        item = parse_path('M2 5 C2 1 8 1 8 5 L8 9 L2 9 Z')
        # Complete ancestor-plus-shape transform: reflect X, scale X/Y differently,
        # then translate. Output is measured after unit conversion and Y-up flip.
        matrix = (-2, 0, 0, 3, 12, 1)
        geometry = solid(item, matrix=matrix, tolerance=.00002)
        mesh = geometry.meshes[0]
        self.assertAlmostEqual(mesh.positions[:, 0].min(), -.004, places=7)
        self.assertAlmostEqual(mesh.positions[:, 0].max(), .008, places=7)
        self.assertAlmostEqual(mesh.positions[:, 1].min(), -.028, places=7)
        self.assertAlmostEqual(mesh.positions[:, 1].max(), -.007, places=7)
        # Reflection and SVG's Y flip leave the top cap's signed volume positive.
        self.assert_closed_positive(geometry)

    def test_curve_opt_in_budget_and_rejection_cases(self):
        circle = parse_path('M10 2 A8 8 0 1 1 10 18 A8 8 0 1 1 10 2 Z')
        with self.assertRaisesRegex(ValueError, '(?i)curv'):
            extrude_shape(circle, IDENTITY, .001, .002)
        with self.assertRaisesRegex(ValueError, '(?i)(budget|many|limit|point)'):
            solid(circle, tolerance=1e-12)

        for data, message in (
            ('M1 1 C2 1 2 2 3 2 L1 3', '(?i)open'),
            ('M1 1 C1 1 1 1 1 1 Z', '(?i)(area|collapsed|degenerate)'),
            ('M1 1 C3 1 3 3 1 3 C3 3 3 1 1 1 Z', '(?i)(intersect|cross|touch)'),
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, message):
                solid(parse_path(data))

        clipped_svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
                       '<defs><clipPath id="cut"><circle cx="10" cy="10" r="5"/>'
                       '</clipPath></defs><path fill="black" clip-path="url(#cut)" '
                       'd="M1 1 L19 1 L19 19 L1 19 Z"/></svg>')
        document = parse_svg(clipped_svg.encode())
        with self.assertRaisesRegex(ValueError, '(?i)clip'):
            extrude_shape(document.layers[0].node, IDENTITY, .001, .002,
                          unsupported_features=document.unsupported)


if __name__ == '__main__':
    unittest.main()
