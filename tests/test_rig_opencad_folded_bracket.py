import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_manifold import solid_measure_report
from opencad_sheetmetal import Flange, SheetMetalSpec
from opencad_sheetmetal_fold import folded_bracket
from rig_gltf import export_geometry, read_gltf


class FoldedBracketTests(unittest.TestCase):
    def spec(self, angle, direction='up', *, width=12, lengths=(40, 40), radius=3, thickness=2):
        flanges = (Flange(lengths[0], angle, direction), Flange(lengths[1]))
        return SheetMetalSpec(thickness, radius, width, flanges)

    def test_right_oblique_and_reverse_bends_match_outside_dimensions_and_thickness(self):
        # Each outside flange dimension is measured to the theoretical sharp
        # intersection. A tangent arc must preserve those dimensions.
        for angle, direction in ((90, 'up'), (45, 'up'), (90, 'down')):
            with self.subTest(angle=angle, direction=direction):
                geometry = folded_bracket(self.spec(angle, direction))
                self.assertEqual(len(geometry.meshes), 1)
                mesh = geometry.meshes[0]
                bounds = np.ptp(mesh.positions, axis=0) * 1000
                if angle == 90:
                    np.testing.assert_allclose(sorted(bounds[:2]), [40, 40], atol=1e-6)
                else:
                    radians = math.radians(angle)
                    projection = (mesh.positions[:, 0] * math.cos(radians) +
                                  mesh.positions[:, 1] * math.sin(radians)) * 1000
                    self.assertAlmostEqual(float(projection.max()),
                                           40 * math.cos(radians) + 40 -
                                           (2 / 2) * math.sin(radians), places=6)
                self.assertAlmostEqual(bounds[2], 12, places=7)

    def test_bend_arc_has_analytic_tangent_and_thickness_spacing(self):
        # The circular offset surfaces have radii R and R+T. Their endpoints
        # are tangent to the two straight runs at the setback on each flange.
        radius, thickness, angle = 3.0, 2.0, 90.0
        geometry = folded_bracket(self.spec(angle, 'up', radius=radius,
                                            thickness=thickness, lengths=(60, 60)))
        mesh = geometry.meshes[0]
        p = mesh.positions * 1000
        # At least one sampled cross-section point must be exactly one inside
        # radius and one outside radius from the analytic bend center.
        center_x = 60 - (radius + thickness)
        center_y = radius + thickness / 2
        section = p[np.isclose(p[:, 2], p[:, 2].min())]
        radial = np.hypot(section[:, 0] - center_x, section[:, 1] - center_y)
        self.assertTrue(np.any(np.isclose(radial, radius, atol=1e-6)))
        self.assertTrue(np.any(np.isclose(radial, radius + thickness, atol=1e-6)))
        setback = (radius + thickness) * math.tan(math.radians(angle) / 2)
        self.assertTrue(np.any(np.isclose(section[:, 0], 60 - setback, atol=1e-6)))
        self.assertTrue(np.any(np.isclose(section[:, 1], radius + thickness / 2, atol=1e-6)))

    def test_closed_positive_solid_and_glb_readback(self):
        geometry = folded_bracket(self.spec(60, 'down'), segments_per_bend=12)
        mesh = geometry.meshes[0]
        report = solid_measure_report(mesh)
        topology = report['topology']
        for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                    'degenerate_faces', 'isolated_vertices', 'duplicate_positions'):
            self.assertFalse(topology[key], key)
        self.assertFalse(report['nonmanifold_vertices'])
        self.assertGreater(report['signed_volume_m3'], 0)
        self.assertEqual(len(report['components']), 1)
        self.assertGreater(report['components'][0]['signed_volume_m3'], 0)
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'bracket.glb'
            export_geometry(geometry, target)
            document = read_gltf(target)
            self.assertEqual(document.json['asset']['version'], '2.0')
            self.assertEqual(len(document.json['meshes']), 1)
            positions = document.accessor(document.json['meshes'][0]['primitives'][0]['attributes']['POSITION'])
            np.testing.assert_allclose(np.sort(positions, axis=0), np.sort(mesh.positions, axis=0), atol=1e-7)

    def test_rejects_intersections_and_bounds_tessellation(self):
        # The middle straight is shorter than the two adjacent bend setbacks.
        crossing = SheetMetalSpec(2, 3, 12,
            (Flange(20, 90, 'up'), Flange(5, 90, 'down'), Flange(20)))
        with self.assertRaises(ValueError):
            folded_bracket(crossing)
        for segments in (0, 1, 513, True, 4.0):
            with self.subTest(segments=segments), self.assertRaises(ValueError):
                folded_bracket(self.spec(90), segments_per_bend=segments)
        for segments in (4, 32):
            geometry = folded_bracket(self.spec(90), segments_per_bend=segments)
            self.assertLessEqual(geometry.vertex_count, 8 * (segments + 1) + 8)


if __name__ == '__main__':
    unittest.main()
