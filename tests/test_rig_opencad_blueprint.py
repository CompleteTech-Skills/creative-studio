import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from opencad_blueprint import blueprint_svg


def mesh(vertices, triangles):
    return Mesh('test', np.array(vertices, dtype=float), np.array(triangles, dtype=int))


def segments(svg):
    root = ET.fromstring(svg)
    ns = {'s': 'http://www.w3.org/2000/svg'}
    result = []
    for line in root.findall('.//s:line', ns):
        if line.get('class') != 'edge':
            continue
        points = tuple(round(float(line.get(k)), 5) for k in ('x1', 'y1', 'x2', 'y2'))
        result.append((points, 'stroke-dasharray' in line.attrib))
        assert float(line.get('stroke-width')) <= 1
    return root, result


class BlueprintTests(unittest.TestCase):
    def test_box_dimensions_and_no_diagonal(self):
        vertices = [(0,0,0), (2,0,0), (2,1,0), (0,1,0),
                    (0,0,1), (2,0,1), (2,1,1), (0,1,1)]
        triangles = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),
                     (0,1,5),(0,5,4),(1,2,6),(1,6,5),
                     (2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        item = mesh(vertices, triangles)
        svg = blueprint_svg(item)
        self.assertEqual(svg, blueprint_svg(item))
        root, lines = segments(svg)
        text = ' '.join(root.itertext())
        self.assertIn('2000 mm', text)
        self.assertIn('1000 mm', text)
        self.assertTrue(lines)
        self.assertTrue(all(p[0] == p[2] or p[1] == p[3] for p, _ in lines))
        self.assertTrue(any(not hidden for _, hidden in lines))

    def test_partial_occlusion_splits_rear_boundary(self):
        # A rear plate and a raised panel joined along their lower edge.
        vertices = [(0,0,0),(4,0,0),(4,2,0),(0,2,0),
                    (1,1,0),(3,1,0),(1,1,1),(3,1,1),(3,3,1),(1,3,1)]
        triangles = [(0,1,5),(0,5,4),(0,4,3),(3,4,2),(4,5,2),(5,1,2),
                     (6,7,8),(6,8,9),(4,5,7),(4,7,6)]
        item = mesh(vertices, triangles)
        _, lines = segments(blueprint_svg(item))
        def contains(x1, x2, hidden):
            return any(h == hidden and abs(p[1]-1000) < 1e-5 and abs(p[3]-1000) < 1e-5
                       and abs(min(p[0],p[2])-x1) < 1e-5 and abs(max(p[0],p[2])-x2) < 1e-5
                       for p,h in lines)
        self.assertTrue(contains(0, 1000, False), lines)
        self.assertTrue(contains(1000, 3000, True), lines)
        self.assertTrue(contains(3000, 4000, False), lines)

    def test_crease_threshold(self):
        item = mesh([(0,0,0),(2,0,0),(0,1,0),(2,1,1)], [(0,1,2),(1,3,2)])
        _, sharp = segments(blueprint_svg(item, crease_angle_deg=20))
        _, smooth = segments(blueprint_svg(item, crease_angle_deg=100))
        def diagonal(lines):
            return any({(p[0],p[1]),(p[2],p[3])} == {(2000,1000),(0,0)} for p,_ in lines)
        self.assertTrue(diagonal(sharp))
        self.assertFalse(diagonal(smooth))

    def test_rejects_invalid_and_over_budget_meshes(self):
        with self.assertRaises(ValueError):
            blueprint_svg(mesh([(0,0,0),(1,0,0),(2,0,0)], [(0,1,2)]))
        with self.assertRaises(ValueError):
            blueprint_svg(mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,3)]))
        with self.assertRaises(ValueError):
            blueprint_svg(mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)]), -1)
        with self.assertRaises(ValueError):
            blueprint_svg(mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)] * 1000))
