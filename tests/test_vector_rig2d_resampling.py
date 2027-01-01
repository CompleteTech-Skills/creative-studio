"""Unequal-segment shape-key interpolation in SVG user coordinates."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from vector_rig2d_bind import bind_svg
from rig_errors import RigError
from vector_rig2d_morph import _resample, interpolate_shape_key


def vertex(point, incoming=None, outgoing=None, mode='corner'):
    return dict(point=list(point), handle_in=list(incoming or point),
                handle_out=list(outgoing or point), mode=mode)


def circle_outline():
    c = 0.5522847498307936
    points = [(20, 10), (10, 20), (0, 10), (10, 0)]
    ins = [(20, 10-c*10), (10+c*10, 20), (0, 10+c*10), (10-c*10, 0)]
    outs = [(20, 10+c*10), (10-c*10, 20), (0, 10-c*10), (10+c*10, 0)]
    return dict(closed=True, vertices=[vertex(p, i, o, 'smooth') for p, i, o in zip(points, ins, outs)])


def rounded_star_outline():
    vertices = []
    for index in range(8):
        angle = -math.pi / 2 + index * math.pi / 4
        radius = 10 if index % 2 == 0 else 4.7
        point = (10 + radius * math.cos(angle), 10 + radius * math.sin(angle))
        tangent = (math.sin(angle), -math.cos(angle))
        extent = 0.55 if index % 2 == 0 else 0.3
        incoming = (point[0] - tangent[0] * extent, point[1] - tangent[1] * extent)
        outgoing = (point[0] + tangent[0] * extent, point[1] + tangent[1] * extent)
        vertices.append(vertex(point, incoming, outgoing, 'smooth'))
    return dict(closed=True, vertices=vertices)


def rig_for(source, target):
    rig = bind_svg(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">'
                   b'<path id="shape" d="M1 1 C2 1 3 2 4 2 C5 2 6 1 7 1"/></svg>')
    path = rig['paths'][0]
    path['outline'] = [deepcopy(source)]
    rig['shape_keys'] = [dict(id='shape-change', targets=[dict(path=path['id'], outline=[deepcopy(target)])])]
    return rig


def sample_segment(a, b, t):
    return tuple((1-t)**3*a['point'][d] + 3*(1-t)**2*t*a['handle_out'][d]
                 + 3*(1-t)*t*t*b['handle_in'][d] + t**3*b['point'][d] for d in (0, 1))


def segments(outline):
    verts = outline['vertices']
    return list(zip(verts, verts[1:] + (verts[:1] if outline['closed'] else [])))


def sampled(outline, steps=32):
    return [sample_segment(a, b, i / steps) for a, b in segments(outline) for i in range(steps + 1)]


def nearest_curve_distance(point, outline):
    """Find distance to the original cubics, refining the best sampled interval."""
    def at(a, b, t):
        return sample_segment(a, b, t)

    best = float('inf')
    for a, b in segments(outline):
        count = 48
        values = [(math.dist(point, at(a, b, i / count)), i / count) for i in range(count + 1)]
        _, nearest_t = min(values)
        low, high = max(0.0, nearest_t - 1 / count), min(1.0, nearest_t + 1 / count)
        # Golden-section minimization is sufficient here because the coarse grid
        # selects a neighborhood around the nearest point on each cubic.
        ratio = (math.sqrt(5) - 1) / 2
        left = high - ratio * (high - low)
        right = low + ratio * (high - low)
        for _ in range(36):
            if math.dist(point, at(a, b, left)) < math.dist(point, at(a, b, right)):
                high, right = right, left
                left = high - ratio * (high - low)
            else:
                low, left = left, right
                right = low + ratio * (high - low)
        best = min(best, math.dist(point, at(a, b, (low + high) / 2)))
    return best


def has_crossing(points):
    points = points[:-1]
    compact = []
    for point in points:
        if not compact or math.dist(compact[-1], point) > 1e-9:
            compact.append(point)
    if len(compact) > 1 and math.dist(compact[0], compact[-1]) < 1e-9:
        compact.pop()
    def orient(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    n = len(compact)
    for i in range(n):
        a, b = compact[i], compact[(i+1) % n]
        for j in range(i+2, n):
            if (j+1) % n == i:
                continue
            c, d = compact[j], compact[(j+1) % n]
            if orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0:
                return True
    return False


class UnequalSegmentResamplingTests(unittest.TestCase):
    def test_four_segment_circle_to_eight_segment_rounded_star(self):
        source, target = circle_outline(), rounded_star_outline()
        rig = rig_for(source, target)
        path_id = rig['paths'][0]['id']
        at_zero = interpolate_shape_key(rig, 'shape-change', 0)['paths'][0]['outline'][0]
        at_one = interpolate_shape_key(rig, 'shape-change', 1)['paths'][0]['outline'][0]
        self.assertEqual(len(at_zero['vertices']), len(at_one['vertices']))
        self.assertLess(max(nearest_curve_distance(p, source) for p in sampled(at_zero)), 1e-4)
        self.assertLess(max(nearest_curve_distance(p, target) for p in sampled(at_one)), 1e-4)
        self.assertEqual(len(rig['paths'][0]['outline'][0]['vertices']), 4)
        self.assertEqual(path_id, rig['paths'][0]['id'])
        results = []
        for weight in (.25, .5, .75):
            outline = interpolate_shape_key(rig, 'shape-change', weight)['paths'][0]['outline'][0]
            results.append(outline)
            self.assertEqual(len(outline['vertices']), len(at_zero['vertices']))
            self.assertFalse(has_crossing(sampled(outline)))
        self.assertEqual(results, [interpolate_shape_key(rig, 'shape-change', w)['paths'][0]['outline'][0]
                                   for w in (.25, .5, .75)])

    def test_open_curve_preserves_both_endpoints(self):
        source = dict(closed=False, vertices=[vertex((0, 0), outgoing=(1, 3)),
                                               vertex((4, 0), incoming=(3, 3))])
        target = dict(closed=False, vertices=[vertex((0, 0), outgoing=(1, 2)),
                                               vertex((2, 3), incoming=(1, 3), outgoing=(3, 3)),
                                               vertex((4, 0), incoming=(3, 2))])
        result = interpolate_shape_key(rig_for(source, target), 'shape-change', .5)['paths'][0]['outline'][0]
        self.assertFalse(result['closed'])
        self.assertEqual(result['vertices'][0]['point'], [0, 0])
        self.assertEqual(result['vertices'][-1]['point'], [4, 0])

    def test_zero_length_segments_are_handled_and_repeatable(self):
        source = dict(closed=True, vertices=[vertex((2, 2)) for _ in range(4)])
        target = dict(closed=True, vertices=[vertex((2, 2)) for _ in range(6)])
        rig = rig_for(source, target)
        for weight in (0, .5, 1):
            first = interpolate_shape_key(rig, 'shape-change', weight)
            second = interpolate_shape_key(rig, 'shape-change', weight)
            self.assertEqual(first, second)

    def test_zero_length_end_segments_on_non_degenerate_paths(self):
        for closed in (False, True):
            for points in ([(0, 0), (0, 0), (0, 0), (10, 0)],
                           [(0, 0), (10, 0), (10, 0), (10, 0)]):
                source = dict(closed=closed, vertices=[vertex(p) for p in points])
                target_points = [(0, 0), (3, 0), (6, 0), (8, 0), (10, 0)]
                target = dict(closed=closed, vertices=[vertex(p) for p in target_points])
                for a, b in ((source, target), (target, source)):
                    with self.subTest(closed=closed, points=points, swapped=a is target):
                        rig = rig_for(a, b)
                        for weight, original in ((0, a), (1, b)):
                            outline = interpolate_shape_key(rig, 'shape-change', weight)['paths'][0]['outline'][0]
                            self.assertEqual(outline['vertices'][0]['point'], list(original['vertices'][0]['point']))
                            if not closed:
                                self.assertEqual(outline['vertices'][-1]['point'], list(original['vertices'][-1]['point']))
                            self.assertLess(max(nearest_curve_distance(p, original) for p in sampled(outline, 4)), 1e-4)
                        interpolate_shape_key(rig, 'shape-change', .5)

    def test_nearby_boundaries_preserve_both_curves(self):
        source = dict(closed=True, vertices=[vertex((0, 0)), vertex((50, 0))])
        target = dict(closed=True, vertices=[vertex((0, 0)), vertex((50 - 8e-11, 0)),
                                             vertex((50, 0)), vertex((25, 0))])
        rig = rig_for(source, target)
        for weight in (0, 1):
            outline = interpolate_shape_key(rig, 'shape-change', weight)['paths'][0]['outline'][0]
            points = [v['point'] for v in outline['vertices']]
            self.assertTrue(any(abs(p[0] - 25) < 1e-5 for p in points))
            self.assertTrue(any(p[0] == 50 for p in points))
        with self.assertRaises(RigError):
            _resample(source, [0.0, 1.0])


if __name__ == '__main__':
    unittest.main()
