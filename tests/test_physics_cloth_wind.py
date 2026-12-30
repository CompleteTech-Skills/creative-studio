"""Standalone aerodynamic nodal loads for current world-space cloth geometry."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_cloth_wind import cloth_wind_forces
from physics_cloth_wind import MAX_FACES, MAX_VERTICES


class ClothWindTests(unittest.TestCase):
    def forces(self, positions, velocities, triangles, **overrides):
        options = dict(time=0.0, density=1.2, drag_coefficient=1.0,
                       preset='steady_breeze', direction=(0, 0, 1), speed=10.0)
        options.update(overrides)
        return cloth_wind_forces(positions, velocities, triangles, **options)

    @staticmethod
    def total(rows):
        return tuple(sum(row[i] for row in rows) for i in range(3))

    @staticmethod
    def moment(points, rows):
        return (sum(p[1]*f[2]-p[2]*f[1] for p,f in zip(points, rows)),
                sum(p[2]*f[0]-p[0]*f[2] for p,f in zip(points, rows)),
                sum(p[0]*f[1]-p[1]*f[0] for p,f in zip(points, rows)))

    def test_flat_flag_hand_calculated_pressure(self):
        # Area=.5 m², q=.5*1.2*10²=60 Pa, total=30 N.
        p = [(0,0,0), (1,0,0), (0,1,0)]
        f = self.forces(p, [(0,0,0)]*3, [(0,1,2)])
        self.assertEqual(len(f), 3)
        for row in f:
            self.assertEqual(row[:2], (0.0,0.0))
            self.assertAlmostEqual(row[2], 10.0)
        self.assertAlmostEqual(self.total(f)[2], 30.0)

    def test_reversed_winding_keeps_two_sided_load(self):
        p=[(0,0,0),(1,0,0),(0,1,0)]; v=[(0,0,0)]*3
        a=self.forces(p,v,[(0,1,2)]); b=self.forces(p,v,[(0,2,1)])
        for x,y in zip(a,b):
            for q,r in zip(x,y): self.assertAlmostEqual(q,r)

    def test_subdivision_preserves_total_force_and_moment(self):
        p=[(0,0,0),(2,0,0),(0,2,0)]; v=[(0,0,0)]*3
        a=self.forces(p,v,[(0,1,2)])
        ps=p+[(2/3,2/3,0)]
        b=self.forces(ps,v+[(0,0,0)],[(0,1,3),(1,2,3),(2,0,3)])
        for x,y in zip(self.total(a),self.total(b)): self.assertAlmostEqual(x,y)
        for x,y in zip(self.moment(p,a),self.moment(ps,b)): self.assertAlmostEqual(x,y)

    def test_oblique_flow_uses_normal_component(self):
        p=[(0,0,0),(1,0,0),(0,1,0)]
        total=self.total(self.forces(p,[(0,0,0)]*3,[(0,1,2)],direction=(3,0,4),speed=5))
        self.assertAlmostEqual(total[2],4.8)
        self.assertAlmostEqual(total[0],0); self.assertAlmostEqual(total[1],0)

    def test_cloth_moving_with_air_has_no_normal_drag(self):
        p=[(0,0,0),(1,0,0),(0,1,0)]
        self.assertEqual(self.forces(p,[(0,0,10)]*3,[(0,1,2)]),((0.,0.,0.),)*3)

    def test_seeded_gust_repeatability(self):
        p=[(0,0,0),(1,0,0),(0,1,0)]; v=[(0,0,0)]*3
        args=dict(preset='gusting_wind', amplitude=2.5, period=.7, seed=429,
                  time=1.25, direction=(0,0,1), speed=8)
        a=self.forces(p,v,[(0,1,2)],**args); b=self.forces(p,v,[(0,1,2)],**args)
        self.assertEqual(a,b)
        self.assertNotEqual(a,self.forces(p,v,[(0,1,2)],**{**args,'seed':430}))

    def test_rejects_invalid_indices_collapsed_faces_and_nonfinite_inputs(self):
        p=[(0,0,0),(1,0,0),(0,1,0)]; v=[(0,0,0)]*3
        for tris in ([(0,1,3)],[(0,0,2)]):
            with self.subTest(triangles=tris), self.assertRaises(ValueError): self.forces(p,v,tris)
        with self.assertRaises(ValueError): self.forces([(0,0,0),(1,0,0),(2,0,0)],v,[(0,1,2)])
        with self.assertRaises(ValueError): self.forces([(0,0,0),(1,0,0),(0,math.inf,0)],v,[(0,1,2)])
        with self.assertRaises(ValueError): self.forces(p,[(0,0,math.nan)]*3,[(0,1,2)])
        with self.assertRaises(ValueError): self.forces(p,v,[(0,1,2)],density=math.inf)

    def test_rejects_nonfinite_force_arithmetic(self):
        p=[(0,0,0),(1e308,0,0),(0,1e308,0)]
        with self.assertRaises(ValueError): self.forces(p,[(0,0,0)]*3,[(0,1,2)])

    def test_rejects_work_over_limit_before_iterating_or_allocating(self):
        class Oversized:
            def __init__(self, count): self.count=count
            def __len__(self): return self.count
            def __iter__(self): raise AssertionError('oversized input must not be iterated')
        with self.assertRaises(ValueError):
            self.forces(Oversized(MAX_VERTICES + 1), Oversized(MAX_VERTICES + 1), [])
        with self.assertRaises(ValueError):
            self.forces([], [], Oversized(MAX_FACES + 1))


if __name__ == '__main__': unittest.main()
