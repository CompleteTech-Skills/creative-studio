"""Exact shot sample scheduling, independent of rendering."""
from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_transitions import Schedule
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
FPS = {'numerator': 24000, 'denominator': 1001}

def time(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1000000}

def shot(identifier, start, end):
    value = json.loads((ROOT / 'examples/cinematics3d/shot.json').read_text())
    value.update(id=identifier, fps=FPS, start=start, end=end)
    return value

def schedule(a, b, kind, duration, ends=(20, 20)):
    return Schedule(a, b, {'type': kind, 'duration': duration},
                    [(time(2), time(ends[0])), (time(3), time(ends[1]))])

class TransitionTests(unittest.TestCase):
    def test_cut_and_terminal(self):
        s = schedule(shot('a', time(0), time(4)), shot('b', time(4), time(8)), 'cut', time(0))
        self.assertEqual(s.sample(0), [('a', F(2*1001, 24000), F(1))])
        self.assertEqual(s.sample(3), [('a', F(5*1001, 24000), F(1))])
        self.assertEqual(s.sample(4), [('b', F(3*1001, 24000), F(1))])
        self.assertEqual(s.sample(7), [('b', F(6*1001, 24000), F(1))])
        for bad in (-1, 8, True, 1.0):
            with self.assertRaises(RigError): s.sample(bad)

    def test_dissolve_fractional_boundary_and_random_access(self):
        s = schedule(shot('a', time(0), time(5, 500000)),
                     shot('b', time(2, 500000), time(8)), 'dissolve', time(3))
        self.assertEqual(s.sample(F(5, 2)), [('a', F(9*1001, 2*24000), F(1)), ('b', F(3*1001, 24000), F(0))])
        self.assertEqual(s.sample(4), [('a', F(6*1001, 24000), F(1, 2)), ('b', F(9*1001, 2*24000), F(1, 2))])
        self.assertEqual(s.sample(F(11, 2)), [('b', F(6*1001, 24000), F(1))])
        sequential = [s.sample(i) for i in range(8)]
        self.assertEqual([s.sample(i) for i in (7, 2, 5, 0, 4)], [sequential[i] for i in (7, 2, 5, 0, 4)])
        for row in sequential:
            self.assertEqual(sum(x[2] for x in row), 1)
        with self.assertRaises(RigError): s.sample(8)

    def test_long_dissolve_exact_weights_and_equivalent_rates(self):
        a = shot('a', time(0), time(1001))
        b = shot('b', time(1), time(1002))
        b['fps'] = {'numerator': 48000, 'denominator': 2002}
        s = schedule(a, b, 'dissolve', time(1000), ends=(1003, 1004))
        for frame in range(1, 1001):
            rows = s.sample(frame)
            self.assertEqual(rows[1][2], F(frame - 1, 1000))
            self.assertEqual(sum(row[2] for row in rows), 1)
        self.assertEqual(s.sample(1001), [('b', F(1003 * 1001, 24000), F(1))])
        with self.assertRaises(RigError): s.sample(1002)

    def test_invalid_inputs(self):
        a = shot('a', time(0), time(5)); b = shot('b', time(3), time(8))
        with self.assertRaises(RigError): schedule(a, b, 'cut', time(0))
        with self.assertRaises(RigError): schedule(a, b, 'dissolve', time(1))
        with self.assertRaises(RigError): schedule(a, b, 'dissolve', time(2), ends=(6, 20))
        with self.assertRaises(RigError): schedule(a, shot('b', time(6), time(8)), 'cut', time(0))
        bad = deepcopy(b); bad['fps'] = {'numerator': 24, 'denominator': 1}
        with self.assertRaises(RigError): schedule(a, bad, 'dissolve', time(2))
        bad = deepcopy(b); bad['start']['ticks_per_frame'] = 100
        with self.assertRaises(RigError): schedule(a, bad, 'dissolve', time(2))
        with self.assertRaises(RigError): schedule(a, b, 'wipe', time(2))
        with self.assertRaises(RigError): schedule(a, dict(b, id='a'), 'dissolve', time(2))
