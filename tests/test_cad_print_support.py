"""Offline tests for indexed Y-up support-site analysis."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_print_support import select_support_sites


class SupportSiteTests(unittest.TestCase):
    def test_cantilever_cluster_and_buildplate_contact(self):
        vertices = [(0, 2, 0), (2, 2, 0), (2, 2, 2), (0, 2, 2),
                    (0, 0, 0), (1, 0, 0), (0, 0, 1)]
        result = select_support_sites(vertices, [(0, 1, 2), (0, 2, 3), (4, 5, 6)],
                                      overhang_deg=45, tip_gap=0.2, pillar_radius=0.1)
        self.assertEqual(result['clusters'], [[0, 1], [2]])
        self.assertEqual(result['buildplate_faces'], [2])
        self.assertEqual([s['status'] for s in result['sites']], ['clear', 'clear'])
        self.assertAlmostEqual(result['sites'][0]['tip_y'], 1.8)
        self.assertAlmostEqual(result['sites'][0]['clearance'], 1.8)

    def test_isolated_shelves_and_blocked_radius(self):
        vertices = [(0, 3, 0), (3, 3, 0), (0, 3, 3),
                    (10, 4, 0), (13, 4, 0), (10, 4, 3),
                    (1.15, 1, .9), (1.3, 1, .9), (1.15, 1, 1.1)]
        r = select_support_sites(vertices, [(0,1,2), (3,4,5), (6,7,8)],
                                 overhang_deg=45, buildplate_y=0, tip_gap=.2, pillar_radius=.2)
        self.assertEqual(r['clusters'], [[0], [1], [2]])
        self.assertEqual(r['sites'][0]['status'], 'obstructed')
        self.assertEqual(r['sites'][0]['blocking_faces'], [2])
        self.assertEqual(r['sites'][1]['status'], 'clear')
        self.assertAlmostEqual(r['sites'][0]['clearance'], 1.8)

    def test_angle_is_strict(self):
        # normal (0, -cos(a), sin(a))
        a = math.radians(45)
        vertices = [(0,0,0), (1,0,0), (0, math.sin(a), math.cos(a))]
        self.assertEqual(select_support_sites(vertices, [(0,1,2)], overhang_deg=45)['clusters'], [])
        self.assertEqual(select_support_sites(vertices, [(0,1,2)], overhang_deg=46)['clusters'], [[0]])

    def test_limits_and_invalid_input(self):
        v = [(0,1,0), (1,1,0), (0,1,1)]
        for kwargs in ({'max_triangles': 0}, {'max_samples': 0}, {'pillar_radius': -1},
                       {'tip_gap': float('nan')}, {'overhang_deg': 91}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_support_sites(v, [(0,1,2)], **kwargs)
        with self.assertRaises(ValueError):
            select_support_sites(v, [(0,1,3)])
        with self.assertRaises(ValueError):
            select_support_sites(v, [(0,1,2), (0,1,2)], buildplate_y=0, max_samples=1)
        with self.assertRaises(ValueError):
            select_support_sites(v, [(0,1,2), (0,1,2)], buildplate_y=0, max_checks=1)
        result = select_support_sites(v, [(0,1,2)], buildplate_y=0, tip_gap=1)
        self.assertEqual(result['sites'][0]['status'], 'insufficient_clearance')


if __name__ == '__main__':
    unittest.main()
