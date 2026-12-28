"""Backing plate mesh geometry and contract validation."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from cad_signage import build_plate
from rig_errors import RigError
from typography_contracts import SCREW_HOLES_M


def record():
    return json.loads((ROOT / 'examples/typography/nameplate.json').read_text(encoding='utf-8'))


class PlateTests(unittest.TestCase):
    def check_mesh(self, value):
        mesh = build_plate(value)
        vertices, faces = mesh['vertices'], mesh['triangles']
        self.assertEqual(mesh['material_slot'], value['plate_material_slot'])
        edges = Counter()
        volume = 0
        for a, b, c in faces:
            self.assertEqual(len({a, b, c}), 3)
            p, q, r = (vertices[i] for i in (a, b, c))
            cross = ((q[1]-p[1])*(r[2]-p[2])-(q[2]-p[2])*(r[1]-p[1]),
                     (q[2]-p[2])*(r[0]-p[0])-(q[0]-p[0])*(r[2]-p[2]),
                     (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0]))
            self.assertGreater(sum(x*x for x in cross), 0)
            volume += sum(p[i]*cross[i] for i in range(3))/6
            for x, y in ((a,b),(b,c),(c,a)):
                edges[tuple(sorted((x,y)))] += 1 if x < y else -1
        counts = Counter(tuple(sorted((x,y))) for f in faces for x,y in zip(f, f[1:]+f[:1]))
        self.assertTrue(all(n == 2 for n in counts.values()))
        self.assertTrue(all(n == 0 for n in edges.values()))
        plate = value['plate']
        w, h, t = (plate[k] for k in ('width_m','height_m','thickness_m'))
        for axis, low, high in ((0,-w/2,w/2),(1,-h/2,h/2),(2,-t,0)):
            self.assertAlmostEqual(min(p[axis] for p in vertices), low)
            self.assertAlmostEqual(max(p[axis] for p in vertices), high)
        chamfer = plate.get('chamfer_m', 0)
        expected = w*h*t - chamfer**2*(w+h) + 4*chamfer**3/3
        holes_volume = sum(math.pi*(SCREW_HOLES_M[hole['screw']]/2)**2*t for hole in value['mounting_holes'])
        self.assertAlmostEqual(volume, expected-holes_volume, delta=holes_volume*.007 + 1e-13)
        # Every sampled bore edge has a vertical wall spanning the thickness.
        for hole in value['mounting_holes']:
            x, y = hole['position_m']; radius = SCREW_HOLES_M[hole['screw']]/(2*math.cos(math.pi/32))
            # No cap triangle may cover the center of a bore.
            for face in faces:
                triangle = [vertices[i] for i in face]
                if not (all(p[2] == 0 for p in triangle) or all(p[2] == -t for p in triangle)):
                    continue
                turns = [(b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0])
                         for a, b in zip(triangle, triangle[1:]+triangle[:1])]
                self.assertFalse(all(v >= 0 for v in turns) or all(v <= 0 for v in turns))
            for z in (0, -t):
                self.assertTrue(any(abs(math.hypot(p[0]-x,p[1]-y)-radius)<1e-12 and p[2] == z for p in vertices))
        return mesh

    def test_flat_and_chamfered(self):
        for shape in ('rect', 'chamfered'):
            for holes in ([], [{'screw':'M3','position_m':[-.03,0]}, {'screw':'M4','position_m':[.03,0]}]):
                value = record(); value['mounting_holes'] = holes
                if shape == 'rect':
                    value['plate'].pop('chamfer_m'); value['plate']['shape'] = shape
                with self.subTest(shape=shape, holes=holes): self.check_mesh(value)

    def test_bore_clearance_across_every_flat(self):
        value = record()
        value['mounting_holes'] = [dict(screw='M3', position_m=[-.03, 0]),
                                   dict(screw='M4', position_m=[.03, 0])]
        mesh = build_plate(value)
        for index, hole in enumerate(value['mounting_holes']):
            x, y = hole['position_m']
            ring = mesh['vertices'][4 + index*32:4 + (index+1)*32]
            for a, b in zip(ring, ring[1:] + ring[:1]):
                distance = abs((b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0])) / math.hypot(b[0]-a[0], b[1]-a[1])
                self.assertGreaterEqual(distance + 1e-15, SCREW_HOLES_M[hole['screw']]/2)

    def test_polygon_must_preserve_minimum_wall(self):
        value = record()
        value['mounting_holes'] = [dict(screw='M3', position_m=[.0553, 0])]
        with self.assertRaisesRegex(ValueError, 'wall'):
            build_plate(value)
        value['mounting_holes'] = [dict(screw='M3', position_m=[-.0027, 0]),
                                   dict(screw='M3', position_m=[.0027, 0])]
        with self.assertRaisesRegex(ValueError, 'wall'):
            build_plate(value)

    def test_contract_and_shape_rejection(self):
        value = record(); value['mounting_holes'][0]['position_m'] = [0.06, 0]
        with self.assertRaises(RigError): build_plate(value)
        value = record(); value['plate'] = dict(shape='stadium', width_m=.12, height_m=.06, thickness_m=.004)
        with self.assertRaisesRegex(ValueError, 'shape'): build_plate(value)

    def test_back_cap_preserves_nonzero_normal_near_diagonal(self):
        value = record()
        value['plate'] = dict(shape='rect', width_m=.032, height_m=.032, thickness_m=.004)
        value['mounting_holes'] = [dict(screw='M3', position_m=[.0032, -.0007958369439657378])]
        self.check_mesh(value)

    def test_many_holes(self):
        value = record(); value['plate'] = dict(shape='rect', width_m=.3, height_m=.3, thickness_m=.004)
        value['mounting_holes'] = [dict(screw='M3', position_m=[-.105+x*.03, -.105+y*.03]) for x in range(8) for y in range(8)]
        self.check_mesh(value)
