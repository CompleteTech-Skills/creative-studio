"""Offline integration of board-local, thermal, routing and wire checks.

Routing and clearance assertions cover straight polyline segments only. They do
not certify smooth bends, a board-schema adapter, SVG, or GLB output.
"""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from harness_drawing import check_tension, make_cut_list
from harness_pcb import check_clearances
from harness_router import RouteError, route_waypoints
from harness_thermal import FinArray, evaluate


def _component(name, center):
    return {'name': name, 'center': center, 'size': (.08, .08),
            'angle': 0, 'z': (0, .04)}


def _transform(point, offset):
    """Translate a board-local XYZ point into the shared meter frame."""
    return tuple(a + b for a, b in zip(point, offset))


def _segment_distance(p1, q1, p2, q2):
    """Minimum distance between two closed 3D segments."""
    u = [q1[i] - p1[i] for i in range(3)]
    v = [q2[i] - p2[i] for i in range(3)]
    w = [p1[i] - p2[i] for i in range(3)]
    a, b, c = sum(x*x for x in u), sum(u[i]*v[i] for i in range(3)), sum(x*x for x in v)
    d, e = sum(u[i]*w[i] for i in range(3)), sum(v[i]*w[i] for i in range(3))
    denom = a*c - b*b
    s = 0.0 if denom == 0 else max(0.0, min(1.0, (b*e - c*d) / denom))
    t = max(0.0, min(1.0, (b*s + e) / c)) if c else 0.0
    s = max(0.0, min(1.0, (b*t - d) / a)) if a else 0.0
    return math.dist(tuple(p1[i] + s*u[i] for i in range(3)),
                     tuple(p2[i] + t*v[i] for i in range(3)))


def _segment_box_distance(a, b, box):
    """Exact minimum distance from a segment to an axis-aligned box."""
    lo, hi = box
    delta = tuple(b[i] - a[i] for i in range(3))
    breaks = {0.0, 1.0}
    for i in range(3):
        if delta[i]:
            breaks.update(t for t in ((lo[i] - a[i]) / delta[i],
                                      (hi[i] - a[i]) / delta[i]) if 0 < t < 1)
    breaks = sorted(breaks)
    best_squared = math.inf
    for start, end in zip(breaks, breaks[1:]):
        middle = (start + end) / 2
        active = []
        for i in range(3):
            sample = a[i] + middle * delta[i]
            if sample < lo[i]:
                active.append((delta[i], a[i] - lo[i]))
            elif sample > hi[i]:
                active.append((delta[i], a[i] - hi[i]))
        denominator = sum(slope * slope for slope, _ in active)
        t = (max(start, min(end, -sum(slope * intercept for slope, intercept in active)
                              / denominator)) if denominator else start)
        for candidate in (start, t, end):
            point = tuple(a[i] + candidate * delta[i] for i in range(3))
            squared = sum((lo[i] - point[i]) ** 2 if point[i] < lo[i]
                          else (point[i] - hi[i]) ** 2 if point[i] > hi[i]
                          else 0.0 for i in range(3))
            best_squared = min(best_squared, squared)
    return math.sqrt(best_squared)


class HarnessAcceptanceTests(unittest.TestCase):
    def test_dual_board_routing_thermal_and_wire_checks(self):
        # Each board is checked in its own local frame before its connectors
        # and keep-outs are translated into one common meter coordinate system.
        board_parts = [
            [_component('controller', (0, 0)), _component('controller-clear', (.2, 0))],
            [_component('driver', (0, 0)), _component('driver-clear', (.2, 0))],
        ]
        self.assertEqual([check_clearances(parts, []) for parts in board_parts], [[], []])

        thermal = FinArray(width_m=.1, length_m=.1, fin_height_m=.02,
                           fin_thickness_m=.001, fin_count=5, conductivity_w_mk=200,
                           convection_w_m2k=10, emissivity=.5, ambient_c=22,
                           power_w=8, junction_case_c_w=1, case_sink_c_w=.5,
                           min_boundary_gap_m=.002, max_junction_c=100)
        cool = evaluate(thermal)
        self.assertFalse(cool.overheated)
        self.assertLessEqual(cool.junction_c, thermal.max_junction_c)
        hot = evaluate(FinArray(**{**thermal.__dict__, 'power_w': 100,
                                  'max_junction_c': 80}))
        self.assertTrue(hot.overheated)
        self.assertGreater(hot.junction_c, 80)

        offsets = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        local_connectors = (((0, 0, .02), (1, 0, .02)),
                            ((-1, .5, .02), (0, .5, .02)))
        connectors = [[_transform(p, offsets[i]) for p in pair]
                      for i, pair in enumerate(local_connectors)]
        local_keepouts = (
            ((.4, -.08, 0), (.6, .08, .04)),
            ((-.6, .42, 0), (-.4, .58, .04)),
        )
        keepouts = []
        for i, (lo, hi) in enumerate(local_keepouts):
            keepouts.append((_transform(lo, offsets[i]), _transform(hi, offsets[i])))

        def route_all():
            return [route_waypoints(*pair, wire_diameter=.02, grid_spacing=.05,
                                    obstacles=keepouts,
                                    bounds=((-0.1, -.2, -.1), (1.1, .8, .1)),
                                    max_nodes=5000)
                    for pair in connectors]

        paths = route_all()
        self.assertEqual(paths, route_all())
        wires = [{'wire_id': f'W{i + 1}', 'from_connector': f'J{i + 1}A',
                  'to_connector': f'J{i + 1}B', 'path_m': path}
                 for i, path in enumerate(paths)]

        # Independently check every complete routed segment against actual
        # keep-outs including the wire radius, and both wires against each other.
        for path in paths:
            for a, b in zip(path, path[1:]):
                for box in keepouts:
                    self.assertGreater(_segment_box_distance(a, b, box), .01)
        for a, b in zip(paths[0], paths[0][1:]):
            for c, d in zip(paths[1], paths[1][1:]):
                self.assertGreater(_segment_distance(a, b, c, d), .02)

        cut_list = make_cut_list(wires)
        self.assertEqual([row['wire_id'] for row in cut_list], ['W1', 'W2'])
        for wire, row in zip(wires, cut_list):
            expected_m = math.fsum(math.dist(a, b) for a, b in
                                   zip(wire['path_m'], wire['path_m'][1:]))
            self.assertAlmostEqual(row['cut_length_mm'], expected_m * 1000, places=8)

        poses = {
            'safe': {wire['wire_id']: [wire['path_m'][0],
                                       tuple((a + b) / 2 for a, b in
                                             zip(*connectors[i]))]
                     for i, wire in enumerate(wires)},
            'extended': {wire['wire_id']: [wire['path_m'][0],
                                           tuple(wire['path_m'][0][j] + 2.0 *
                                                 (wire['path_m'][-1][j] - wire['path_m'][0][j])
                                                 for j in range(3))]
                         for wire in wires},
        }
        tension = check_tension(wires, poses)
        self.assertEqual({(row['wire_id'], row['pose']) for row in tension},
                         {('W1', 'extended'), ('W2', 'extended')})

        # Closed corridor is blocked after wire-radius inflation.
        with self.assertRaises(RouteError):
            route_waypoints((0, 0, 0), (1, 0, 0), wire_diameter=.02,
                            grid_spacing=.1,
                            obstacles=[((.4, -.2, -.2), (.6, .2, .2))],
                            bounds=((0, -.2, -.2), (1, .2, .2)), max_nodes=1000)

        self.assertIn('straight polyline', __doc__)
        self.assertIn('smooth bends', __doc__)


if __name__ == '__main__':
    unittest.main()
