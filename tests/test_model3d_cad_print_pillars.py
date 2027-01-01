"""Native Model3D tests for indexed breakaway support pillars."""
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_print_support import build_support_pillars, select_support_sites
from model3d_topology import _closed_volume_sign, topology_report
from rig_models import Mesh


class SupportPillarTests(unittest.TestCase):
    """End-to-end checks for generated indexed breakaway support columns."""

    def island(self):
        # One downward-facing triangular overhang at y=4.
        return ([(0, 4, 0), (2, 4, 0), (0, 4, 2)], [(0, 1, 2)])

    def test_simple_overhanging_island_emits_closed_positive_mesh_with_gap(self):
        vertices, faces = self.island()
        result = build_support_pillars(vertices, faces, buildplate_y=0,
                                       tip_gap=.5, pillar_radius=.2, segments=12)
        self.assertEqual(result['skipped'], [])
        self.assertEqual(result['unresolved'], [])
        self.assertEqual([entry['face'] for entry in result['supports']], [0])
        mesh = Mesh('supports', np.asarray(result['vertices'], dtype=float),
                    np.asarray(result['triangles'], dtype=np.int64))
        report = topology_report(mesh)
        for key in ('boundary_edges', 'inconsistent_edges', 'degenerate_faces', 'nonmanifold_edges'):
            self.assertEqual(report[key], [], key)
        self.assertEqual(_closed_volume_sign(mesh.positions, mesh.triangles), 1)
        self.assertEqual(min(point[1] for point in result['vertices']), 0)
        self.assertAlmostEqual(max(point[1] for point in result['vertices']), 3.5)

    def test_builder_passes_actual_radius_gap_and_plate_to_site_selector(self):
        vertices, faces = self.island()
        with patch('cad_print_support.select_support_sites', wraps=select_support_sites) as select:
            build_support_pillars(vertices, faces, buildplate_y=0,
                                  tip_gap=.375, pillar_radius=.125, segments=8)
        expected_radius = Fraction.from_float(math.nextafter(float(.125 / math.cos(math.pi / 8)), math.inf))
        self.assertEqual(select.call_args.kwargs['pillar_radius'], expected_radius)
        self.assertEqual(select.call_args.kwargs['tip_gap'], .375)
        self.assertEqual(select.call_args.kwargs['buildplate_y'], 0)

    def test_thin_wall_blocks_column_and_keeps_face_reason(self):
        vertices, faces = self.island()
        vertices += [(2 / 3, 1, 0), (2 / 3, 3, 0), (2 / 3, 2, 2)]
        faces += [(3, 4, 5)]
        result = build_support_pillars(vertices, faces, buildplate_y=0,
                                       tip_gap=.5, pillar_radius=.2, segments=8)
        self.assertEqual(result['supports'], [])
        self.assertTrue(any(row['face'] == 0 and row['reason'] for row in result['skipped']))

    def test_wall_in_circumscribed_ring_is_reported_as_blocking(self):
        vertices, faces = self.island()
        vertices += [(0.88, 1, 0.4), (0.88, 3, 0.4), (0.88, 2, 1.0)]
        faces += [(3, 4, 5)]
        result = build_support_pillars(vertices, faces, buildplate_y=0,
                                       tip_gap=.5, pillar_radius=.2, segments=8)
        self.assertEqual(result['supports'], [])
        blocked = [row for row in result['skipped'] if row['face'] == 0]
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0]['reason'], 'obstructed')
        self.assertEqual(blocked[0]['blocking_faces'], [1])

    def test_close_candidates_are_reported_unresolved_instead_of_overlapping(self):
        vertices = [(0, 4, 0), (1, 4, 0), (0, 4, 1),
                    (.2, 4, 0), (1.2, 4, 0), (.2, 4, 1)]
        result = build_support_pillars(vertices, [(0, 1, 2), (3, 4, 5)],
                                       buildplate_y=0, tip_gap=.5,
                                       pillar_radius=.3, segments=8)
        self.assertFalse(result['supports'])
        self.assertEqual([row['face'] for row in result['unresolved']], [0, 1])
        self.assertTrue(all(row['reason'] for row in result['unresolved']))

    def test_large_coordinate_offset_preserves_plate_and_tip_bounds(self):
        offset = 2**40
        vertices = [(offset, 4, offset), (offset + 2, 4, offset), (offset, 4, offset + 2)]
        result = build_support_pillars(vertices, [(0, 1, 2)], buildplate_y=0,
                                       tip_gap=.5, pillar_radius=.2, segments=8)
        self.assertEqual(min(point[1] for point in result['vertices']), 0)
        self.assertEqual(max(point[1] for point in result['vertices']), 3.5)
        self.assertEqual(_closed_volume_sign(np.asarray(result['vertices'], dtype=float),
                                             np.asarray(result['triangles'], dtype=np.int64)), 1)

    def test_float_heights_keep_exact_pillar_bounds(self):
        for plate in (-1.0, None):
            with self.subTest(buildplate_y=plate):
                height = Fraction(1, 3)
                vertices = [(0, height, 0), (2, height, 0), (0, height, 2),
                            (5, -1.0, 5)]
                result = build_support_pillars(vertices, [(0, 1, 2)],
                                               buildplate_y=plate, tip_gap=.5,
                                               pillar_radius=.2, segments=8)
                support, = result['supports']
                self.assertIsInstance(support['tip_y'], Fraction)
                self.assertEqual(support['tip_y'], Fraction(-1, 6))
                self.assertIsInstance(support['buildplate_y'], Fraction)
                self.assertEqual(support['buildplate_y'], -1)
                self.assertEqual({p[1] for p in result['vertices']},
                                 {Fraction(-1), Fraction(-1, 6)})
                self.assertTrue(all(isinstance(p[1], Fraction) for p in result['vertices']))

    def test_large_y_offset_preserves_exact_float_gap(self):
        height = 2**54
        vertices = [(0, height, 0), (2, height, 0), (0, height, 2)]
        result = build_support_pillars(vertices, [(0, 1, 2)],
                                       buildplate_y=float(height - 4), tip_gap=2.5,
                                       pillar_radius=.2, segments=8)
        support, = result['supports']
        self.assertEqual(support['tip_y'], Fraction(height) - Fraction(5, 2))
        self.assertEqual(Fraction(height) - support['tip_y'], Fraction(5, 2))
        self.assertIsInstance(support['tip_y'], Fraction)
        self.assertTrue(all(isinstance(p[1], Fraction) for p in result['vertices']))

    def test_triangle_budget_rejected_before_mesh_output(self):
        with self.assertRaisesRegex(ValueError, 'triangle|budget|limit'):
            build_support_pillars(*self.island(), buildplate_y=0,
                                  tip_gap=.5, pillar_radius=.2,
                                  segments=8, max_triangles=1)

    def test_segment_budget_rejected_before_mesh_output(self):
        with self.assertRaisesRegex(ValueError, 'segment.*limit'):
            build_support_pillars(*self.island(), buildplate_y=0,
                                  tip_gap=.5, pillar_radius=.2,
                                  segments=8, max_segments=7)


if __name__ == '__main__':
    unittest.main()
