"""Metric bevels for the explicitly supported convex SVG badge subset."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vector_svg import IDENTITY, parse_svg
from vector_svg_bevel import bevel_shape
from vector_svg_extrude import extrude_shape
from model3d_topology import topology_report
from opencad_manifold import solid_measure_report


def shape(path):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
           f'<path fill-rule="evenodd" d="{path}"/></svg>')
    return parse_svg(svg.encode()).layers[0].node


def polygon(points):
    return 'M ' + ' L '.join(f'{x} {y}' for x, y in points) + ' Z'


SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


class SvgBevelTests(unittest.TestCase):
    def build(self, points=SQUARE, matrix=IDENTITY, bevel=.1, depth=.5):
        return bevel_shape(shape(polygon(points)), matrix, .1, depth, bevel)

    def test_documented_example_svg_parses(self):
        reference = Path(__file__).resolve().parents[1] / 'references' / 'vector-svg-bevel.md'
        source = reference.read_text(encoding='utf-8')
        example = source.split("document = parse_svg(b'''", 1)[1].split("''')", 1)[0]
        document = parse_svg(example.encode())
        self.assertEqual(len(document.layers), 1)

    def test_skill_entry_links_bevel_reference(self):
        skill = Path(__file__).resolve().parents[1] / 'SKILL.md'
        self.assertIn('references/vector-svg-bevel.md', skill.read_text(encoding='utf-8'))

    def test_square_metric_cross_sections_and_volume(self):
        mesh = self.build().meshes[0]
        # One meter square, a 0.1 m bevel at both faces, and 0.5 m total depth.
        levels = {}
        for x, y, z in mesh.positions:
            levels.setdefault(round(float(z), 8), set()).add(
                (round(float(x), 8), round(float(y), 8)))
        self.assertEqual(set(levels), {0.0, .1, .4, .5})
        self.assertEqual(levels[.5], {(0.1, -0.1), (.9, -0.1), (.9, -.9), (.1, -.9)})
        self.assertEqual(levels[0.0], levels[.5])
        self.assertEqual(levels[.1], {(0.0, 0.0), (1.0, 0.0), (1.0, -1.0), (0.0, -1.0)})
        self.assertEqual(levels[.4], levels[.1])
        # A square frustum has volume h/3*(A0+A1+sqrt(A0*A1)).
        expected = .3 + 2 * (.1 / 3) * (1 + .64 + .8)
        report = solid_measure_report(mesh)
        self.assertAlmostEqual(report['signed_volume_m3'], expected)
        topology = topology_report(mesh)
        self.assertEqual(topology['boundary_edges'], [])
        self.assertEqual(topology['nonmanifold_edges'], [])
        self.assertEqual(topology['inconsistent_edges'], [])
        self.assertGreater(report['signed_volume_m3'], 0)

    def test_zero_bevel_is_exact_straight_extrusion(self):
        item = shape(polygon(SQUARE))
        straight = extrude_shape(item, IDENTITY, .1, .5).meshes[0]
        zero = bevel_shape(item, IDENTITY, .1, .5, 0).meshes[0]
        np.testing.assert_array_equal(zero.positions, straight.positions)
        np.testing.assert_array_equal(zero.triangles, straight.triangles)

    def test_reflected_polygon_keeps_positive_solid_winding(self):
        geometry = self.build(matrix=(-1, 0, 0, 1, 10, 0))
        mesh = geometry.meshes[0]
        topology = topology_report(mesh)
        report = solid_measure_report(mesh)
        self.assertEqual(topology['boundary_edges'], [])
        self.assertEqual(topology['inconsistent_edges'], [])
        self.assertAlmostEqual(report['signed_volume_m3'], .46266666666666667)

    def test_near_collinear_edges_are_refused(self):
        points = [(0, 0), (10, 0), (10, 10), (5, 10 + 1e-12), (0, 10)]
        with self.assertRaisesRegex(ValueError, '(?i)collinear|collapsed|unsupported|convex'):
            self.build(points=points)

    def test_excessive_bevel_and_collapsed_inset_are_refused(self):
        with self.assertRaisesRegex(ValueError, '(?i)bevel|thickness'):
            self.build(bevel=.5)
        for bevel in (.5, .500001):
            with self.subTest(bevel=bevel), self.assertRaisesRegex(ValueError, '(?i)collapse|inset|invalid'):
                self.build(bevel=bevel, depth=2)

    def test_holes_and_concave_badges_are_refused(self):
        with self.assertRaisesRegex(ValueError, '(?i)hole|contour|unsupported'):
            bevel_shape(shape(polygon(SQUARE) + ' ' + polygon([(2, 2), (2, 4), (4, 4), (4, 2)])),
                        IDENTITY, .1, .5, .1)
        concave = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
        with self.assertRaisesRegex(ValueError, '(?i)concave|convex|unsupported'):
            self.build(points=concave)


if __name__ == '__main__':
    unittest.main()
