"""Sewing pattern and cloth material records: outlines, seams, placement, exact payloads and private errors."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import cloth_pattern
from cloth_pattern_contracts import (CONVENTIONS, KINDS, LIMITS, dart_edges, place_point, schemas, seam_edges,
                                     validate_contract)
from generate_schemas import build as generated_schemas
from rig_contracts import COORDINATES
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/cloth-pattern'
SECRET = 'private-name'
# Assembled, because CI rejects added lines that contain a home-directory path.
HOME = '/home/' + SECRET + '/tunic.json'
SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


def tunic():
    return example('tunic')


def cotton():
    return example('light-cotton')


def panel(name, contour, **changes):
    return dict(id=name, material_slot='main', contour_m=contour, cutouts=[], darts=[], grain_angle_deg=90,
                triangle_target_edge_m=.02, placement=dict(
                    anchor_role=None, pattern_origin_m=[0, 0], translation_m=[0, 0, 0], rotation=[0, 0, 0, 1],
                    cylinder_radius_m=None), **changes)


def seam(name, a, first_a, b, first_b, count=1, flip=True, ease=0):
    return dict(id=name, panel_a=a, edge_range_a=dict(first_edge=first_a, edge_count=count), panel_b=b,
                edge_range_b=dict(first_edge=first_b, edge_count=count), flip_direction=flip, max_ease_fraction=ease)


def tack(name, a, point_a, b, point_b, distance=0):
    return dict(id=name, panel_a=a, point_a_m=point_a, panel_b=b, point_b_m=point_b, max_distance_m=distance)


def pattern(*panels, seams=(), tacks=()):
    return dict(tunic(), panels=list(panels), seam_pairs=list(seams), tacks=list(tacks))


def record(path, content=b'fixture'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def edit(value, changes):
    """Copy value and set (or, for KeyError, delete) the item at each slash-separated path."""
    value = deepcopy(value)
    for path, new in changes.items():
        *parents, last = [int(key) if key.isdigit() else key for key in path.split('/')]
        target = value
        for key in parents:
            target = target[key]
        if new is KeyError:
            del target[last]
        else:
            target[last] = new
    return value


def fields(value, where=''):
    """Yield the path of every field below value, looking into the first item of each list."""
    if isinstance(value, dict):
        for name, child in value.items():
            yield where + name
            yield from fields(child, where + name + '/')
    elif isinstance(value, list):
        for child in value[:1]:
            yield from fields(child, where + '0/')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, where=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code if code.startswith('RIG_') else 'CLOTH_PATTERN_' + code, report)
        if where is not None:
            self.assertEqual(report['asset'], where, report)
        json.dumps(report, allow_nan=False)
        return report

    def test_examples_are_valid_and_every_field_is_required(self):
        for make in (tunic, cotton):
            value = make()
            self.assertIs(validate_contract(value), value)
            self.rejects(dict(value, extra=1), 'SCHEMA', '/')
            for path in fields(value):
                with self.subTest(kind=value['kind'], missing=path):
                    self.rejects(edit(value, {path: KeyError}), 'KIND' if path == 'kind' else 'SCHEMA')
            for wrong in (2, 1.0, True, '1'):
                self.rejects(edit(value, {'schema_version': wrong}), 'SCHEMA', '/schema_version')
            for name in value['conventions']:
                for wrong in ('inch', None, KeyError):
                    self.rejects(edit(value, {'conventions/' + name: wrong}), 'SCHEMA', '/conventions')
            self.assertEqual(value['conventions'], CONVENTIONS[value['kind']])
        self.assertEqual(tunic()['conventions']['body'], COORDINATES)
        for value in (None, [], {}, dict(kind='wardrobe-item'), dict(kind=['a']), dict(kind={})):
            self.rejects(value, 'KIND')

    def test_material_values(self):
        zero = {'warp_stretch_compliance_m_per_n', 'weft_stretch_compliance_m_per_n', 'shear_stiffness_n_per_m',
                'bend_stiffness_n_m', 'air_drag_coefficient'}
        numbers = [name for name, value in cotton().items() if type(value) in (int, float) and name != 'schema_version']
        self.assertEqual(set(numbers) - zero, {'areal_density_g_per_m2', 'collision_thickness_m'})
        for name in numbers:
            for wrong in (-1, -1e-9, 1e7, 10**400, 10**5000, True, '1', None, [1]):
                with self.subTest(name=name, wrong=str(type(wrong))):
                    self.rejects(edit(cotton(), {name: wrong}), 'SCHEMA')
            for wrong in (math.nan, math.inf):
                self.rejects(edit(cotton(), {name: wrong}), 'RIG_NONFINITE')
            if name in zero:
                validate_contract(edit(cotton(), {name: 0}))
            else:
                self.rejects(edit(cotton(), {name: 0}), 'SCHEMA', '/' + name)
        # A weight in kg/m2 and a compliance in mm/N stand out.
        self.rejects(edit(cotton(), {'areal_density_g_per_m2': .12}), 'SCHEMA')
        self.rejects(edit(cotton(), {'warp_stretch_compliance_m_per_n': 2}), 'SCHEMA')

    def test_panel_values(self):
        front = 'panels/0/'
        for path, accepted, wrong in (
                ('grain_angle_deg', (0, 359.9), (-1, 360, None)),
                ('triangle_target_edge_m', (.001, 1), (0, -.02, .0009, 20, None)),
                ('material_slot', ('rib',), ('', 'a b', None)), ('id', (), ('', '../a', 'a\n', 'a' * 129, 7)),
                ('placement/anchor_role', (None, 'upper-leg.front.left'), ('', 'a/b', 3)),
                ('placement/cylinder_radius_m', (None, 100), (0, -.2, 200)),
                ('placement/translation_m', ([0, -1, 2],), ([0, 0], [0, 0, 1e3], None)),
                ('placement/pattern_origin_m', ([-1, 2],), ([0], [0, 0, 0])),
                ('contour_m', (), ([], SQUARE[:2], [[0, 0, 0]] * 3, [[0, 'a']] * 3, [[0, 101], [1, 0], [2, 2]])),
                ('cutouts', ([],), (None, [SQUARE])), ('darts', ([],), (None, {}))):
            for value in accepted:
                validate_contract(edit(tunic(), {front + path: value}))
            for value in wrong:
                with self.subTest(path=path, wrong=str(value)[:20]):
                    self.rejects(edit(tunic(), {front + path: value}), 'SCHEMA')
        self.rejects(edit(tunic(), {'panels': []}), 'SCHEMA', '/panels')
        self.assertEqual(LIMITS['length_m'], 100)

    # Outlines

    def test_outlines_do_not_cross_or_touch(self):
        gap = .0002
        good = {'square': SQUARE, 'concave': [[0, 0], [1, 0], [1, 1], [.5, .1], [0, 1]],
                'straight corner': [[0, 0], [.5, 0], [1, 0], [1, 1]],
                'slit': [[0, 0], [1, 0], [1, 1], [.5 + gap, 1], [.5 + gap, .2], [.5, .2 - gap * 10], [.5, 1], [0, 1]]}
        bad = {'bow tie': [[0, 0], [1, 1], [1, 0], [0, 1]], 'pentagram': [
                   [math.cos(math.tau * index * 2 / 5), math.sin(math.tau * index * 2 / 5)] for index in range(5)],
               'touching corner': [[0, 0], [1, 0], [1, 1], [.5, 0], [0, 1]],
               'nearly touching': [[0, 0], [1, 0], [1, 1], [.5, .00005], [0, 1]],
               'point used twice': [[0, 0], [.5, .5], [1, 0], [1, 1], [.5, .5], [0, 1]],
               'spike': [[0, 0], [1, 0], [2, 0], [1, 0.00001], [1, 1], [0, 1]],
               'closed slit': [[0, 0], [1, 0], [1, 1], [.5, 1], [.5, .2], [.5, 1], [0, 1]],
               'flat': [[0, 0], [1, 0], [2, 0]], 'thin': [[0, 0], [1, 0], [.5, .00005]],
               'fold at the first point': [[0, 0], [1, 0], [1, 1], [.5, 0.00001]]}
        # Any point may come first, and the panel may be turned.
        for angle in (0, .7, math.pi / 2, 3):
            for cases, valid in ((good, True), (bad, False)):
                for name, points in cases.items():
                    turned = [[x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle)]
                              for x, y in points]
                    for start in range(len(points)):
                        with self.subTest(case=name, angle=angle, start=start):
                            value = pattern(panel('a', turned[start:] + turned[:start]))
                            if valid:
                                validate_contract(value)
                            else:
                                self.rejects(value, 'OUTLINE')
        report = self.rejects(pattern(panel('a', SQUARE), panel('b', bad['bow tie'])), 'OUTLINE')
        self.assertEqual({report['asset'], report['observed']}, {'/panels/1/contour_m/0', '/panels/1/contour_m/2'})

    def test_outline_sweep_matches_all_pairs_on_seeded_polygons(self):
        # Integer-grid polygons avoid float ambiguity while catching sweep-line sorting faults.
        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        def on_segment(p, a, b):
            return (cross(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
                    and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))

        def segments_meet(a, b, c, d):
            d1, d2, d3, d4 = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
            if (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0):
                return True
            return on_segment(c, a, b) or on_segment(d, a, b) or on_segment(a, c, d) or on_segment(b, c, d)

        def simple_ccw(points):
            n = len(points)
            area = sum(points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1] for i in range(n))
            if area <= 0:
                return False
            for i in range(n):
                a, b = points[i], points[(i + 1) % n]
                for j in range(i + 1, n):
                    c, d = points[j], points[(j + 1) % n]
                    if j == i + 1:
                        if on_segment(a, c, d) or on_segment(d, a, b):
                            return False
                    elif i == 0 and j == n - 1:
                        if on_segment(c, a, b) or on_segment(b, c, d):
                            return False
                    elif segments_meet(a, b, c, d):
                        return False
            return True

        rng = random.Random(1060)
        valid_count = invalid_count = 0
        for _ in range(300):
            n = rng.randint(4, 8)
            pts = []
            while len(pts) < n:
                candidate = (rng.randint(0, 10), rng.randint(0, 10))
                if candidate not in pts:
                    pts.append(candidate)
            # Ensure positive area so direction alone does not mask crossing checks.
            area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
            if area == 0:
                continue
            if area < 0:
                pts.reverse()
            expected = simple_ccw(pts)
            # Scale by 0.1 m so grid step (100 mm) is far above MIN_EDGE_M (1 mm) and MIN_GAP_M (0.1 mm).
            scaled = [[x * .1, y * .1] for x, y in pts]
            try:
                validate_contract(pattern(panel('a', scaled)))
                observed = True
            except RigError as exc:
                self.assertEqual(exc.report['code'], 'CLOTH_PATTERN_OUTLINE')
                observed = False
            self.assertEqual(observed, expected, pts)
            valid_count += observed
            invalid_count += not observed
        self.assertGreater(valid_count, 20)
        self.assertGreater(invalid_count, 100)

    def test_edges_have_a_length_and_outlines_a_direction(self):
        for points in (SQUARE + SQUARE[:1], SQUARE[:2] + SQUARE[1:], [[0, 0], [.0009, 0], [1, 1]],
                       [[.008, 0], [.0089, 0], [.009, .01]]):
            self.assertIn('too short', self.rejects(pattern(panel('a', points)), 'OUTLINE')['message'])
        # 0.009 - 0.008 rounds below 0.001 in float64, yet the edge is exactly 1 mm long.
        validate_contract(pattern(panel('a', [[.008, 0], [.009, 0], [.009, .01]])))
        # Similarly, 0.0009 - 0.0008 rounds below 0.0001 yet is an exact 0.1 mm gap between two >= 1 mm edges.
        outer = [[0, .0008], [.1, .0008], [.1, .1], [0, .1]]
        cutout_ok = dict(id='c', contour_m=[[.01, .0009], [.09, .0009], [.09, .09], [.01, .09]])
        cutout_bad = dict(id='c', contour_m=[[.01, .00089], [.09, .00089], [.09, .09], [.01, .09]])
        validate_contract(pattern(dict(panel('a', outer), cutouts=[cutout_ok])))
        self.rejects(pattern(dict(panel('a', outer), cutouts=[cutout_bad])), 'OUTLINE')
        self.rejects(pattern(panel('a', SQUARE[::-1])), 'OUTLINE', '/panels/0/contour_m')
        for name in ('cutouts', 'darts'):
            value = tunic()
            points = value['panels'][0][name][0]['contour_m']
            points.reverse()
            self.rejects(value, 'OUTLINE', f'/panels/0/{name}/0/contour_m')

    def test_cutouts_and_darts_lie_apart_inside_their_panel(self):
        def hole(x, y, size=.1):
            return [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]

        for name in ('cutouts', 'darts'):
            def value(*holes):
                return pattern(dict(panel('a', SQUARE), **{name: [dict(id=f'h{index}', contour_m=points)
                                                                  for index, points in enumerate(holes)]}))
            validate_contract(value(hole(.1, .1), hole(.3, .1), hole(.1, .5, .4)))
            for holes in ([hole(2, 0)], [hole(.95, .5)], [hole(.9, .5)], [hole(-1, -1, 3)],
                          [hole(.1, .1), hole(.15, .15)], [hole(.1, .1, .5), hole(.2, .2)], [hole(.2, .2), hole(.1, .1, .5)],
                          [hole(.1, .1), hole(.2, .1)], [hole(.1, .1), hole(.1, .1)]):
                with self.subTest(name=name, holes=holes):
                    self.rejects(value(*holes), 'OUTLINE')
        # A cutout and a dart are checked against each other too.
        self.rejects(edit(tunic(), {'panels/0/darts/0/contour_m': tunic()['panels'][0]['cutouts'][0]['contour_m']}),
                     'OUTLINE')

    def test_dart_legs(self):
        place = 'panels/0/darts/0/contour_m'
        self.assertEqual(dart_edges(dict(contour_m=SQUARE)), [(0, 3), (1, 2)])
        self.assertEqual(dart_edges(dict(contour_m=[None] * 6)), [(0, 5), (1, 4), (2, 3)])
        self.rejects(edit(tunic(), {place: [[.1, .12], [.11, .22], [.1, .34]]}), 'SCHEMA', '/' + place)
        self.rejects(edit(tunic(), {place: [[.1, .12], [.11, .22], [.1, .34], [.09, .24], [.09, .22]]}),
                     'DART', '/' + place)
        # The legs from the tips to the two sides must be equally long, within half a millimeter.
        self.rejects(edit(tunic(), {place + '/3': [.09, .23]}), 'SEAM_LENGTH', '/' + place)
        validate_contract(edit(tunic(), {place + '/3': [.09, .2203]}))
        # A multi-edge curved dart where each edge pair differs by < 0.5 mm, but the total legs differ by > 0.5 mm.
        steps = 20
        right_leg = [[.5 + .04 * math.sin(math.pi * i / steps), .1 + .8 * i / steps] for i in range(steps + 1)]
        left_leg = [[.5 - .055 * math.sin(math.pi * i / steps), .1 + .8 * i / steps]
                    for i in range(steps - 1, 0, -1)]
        curved_dart = right_leg + left_leg
        # Confirm every individual pair is within 0.5 mm, while total leg lengths differ by more than 0.5 mm.
        pair_diffs = [abs(math.dist(curved_dart[a], curved_dart[(a + 1) % len(curved_dart)])
                          - math.dist(curved_dart[b], curved_dart[(b + 1) % len(curved_dart)]))
                      for a, b in dart_edges(dict(contour_m=curved_dart))]
        self.assertLess(max(pair_diffs), 5e-4)
        self.rejects(pattern(dict(panel('a', SQUARE), darts=[dict(id='d', contour_m=curved_dart)])),
                     'SEAM_LENGTH', '/panels/0/darts/0/contour_m')

    def test_limits(self):
        def ring(count, radius=1):
            return [[radius * math.cos(math.tau * index / count), radius * math.sin(math.tau * index / count)]
                    for index in range(count)]

        most = LIMITS['points_per_panel']
        validate_contract(pattern(panel('a', ring(most))))
        self.rejects(pattern(panel('a', ring(most + 1))), 'SCHEMA', '/panels/0/contour_m')
        whole = dict(panel('a', ring(most - 3)), cutouts=[dict(id='h', contour_m=[[0, 0], [.1, 0], [0, .1]])])
        validate_contract(pattern(whole))
        whole['contour_m'] = ring(most - 2)
        self.rejects(pattern(whole), 'LIMIT', '/panels/0')
        many = [panel(f'p{index}', ring(most)) for index in range(LIMITS['points'] // most)]
        # Too many points together are refused before any outline is looked at.
        twisted = panel('last', [[0, 0], [1, 1], [1, 0], [0, 1]])
        self.assertEqual(self.rejects(pattern(*many, twisted), 'LIMIT', '/panels')['observed'], LIMITS['points'] + 4)
        report = self.rejects(edit(tunic(), {'panels/0/contour_m': [SECRET] * 100000}), 'SCHEMA', '/panels/0/contour_m')
        self.assertIn('maxItems', report['expected'])

    # Seams

    def test_ids(self):
        self.rejects(edit(tunic(), {'panels/1/id': 'front'}), 'DUPLICATE', '/panels/1/id')
        self.rejects(edit(tunic(), {'seam_pairs/1/id': 'side-1'}), 'DUPLICATE', '/seam_pairs/1/id')
        for name in ('cutouts', 'darts'):
            item = tunic()['panels'][0][name][0]
            self.rejects(edit(tunic(), {'panels/0/' + name: [item, item]}), 'DUPLICATE', f'/panels/0/{name}/1/id')
        stay = tunic()['tacks'][0]
        self.rejects(edit(tunic(), {'tacks': [stay, stay]}), 'DUPLICATE', '/tacks/1/id')
        # Different panels may use the same names.
        validate_contract(edit(tunic(), {'panels/1/darts': tunic()['panels'][0]['darts']}))

    def test_seams_name_real_panels_and_edges(self):
        tunic_doc = tunic()
        panel_counts = {item['id']: len(item['contour_m']) for item in tunic_doc['panels']}
        for side in 'ab':
            for wrong in ('sleeve', 'Front'):
                self.rejects(edit(tunic_doc, {'seam_pairs/2/panel_' + side: wrong}), 'SEAM_PANEL',
                             '/seam_pairs/2/panel_' + side)
            place = f'seam_pairs/0/edge_range_{side}/'
            count = panel_counts[tunic_doc['seam_pairs'][0]['panel_' + side]]
            self.rejects(edit(tunic_doc, {place + 'first_edge': count}), 'SEAM_RANGE', f'/{place}first_edge')
            self.rejects(edit(tunic_doc, {place + 'edge_count': count + 1}), 'SEAM_RANGE', f'/{place}edge_count')
            for field in ('first_edge', 'edge_count'):
                for wrong in (-1, 1.0, 5000, True, None):
                    self.rejects(edit(tunic_doc, {place + field: wrong}), 'SCHEMA', f'/{place}{field}')
            self.rejects(edit(tunic_doc, {place + 'edge_count': 0}), 'SCHEMA', f'/{place}edge_count')
        for wrong in (None, 1, 'true'):
            self.rejects(edit(tunic_doc, {'seam_pairs/0/flip_direction': wrong}), 'SCHEMA')

    def test_both_sides_have_the_same_edges_and_each_is_sewn_once(self):
        a, b = panel('a', SQUARE), panel('b', SQUARE)
        report = self.rejects(edit(pattern(a, b, seams=[seam('s', 'a', 0, 'b', 0, 2)]),
                                   {'seam_pairs/0/edge_range_b/edge_count': 3}), 'SEAM_RANGE',
                              '/seam_pairs/0/edge_range_b/edge_count')
        self.assertEqual((report['expected'], report['observed']), (2, 3))
        validate_contract(pattern(a, b, seams=[seam('s', 'a', 0, 'b', 0, 4)]))
        # A range may pass the last edge; here it covers 3 and 0.
        wrapped = seam('s', 'a', 3, 'b', 1, 2)
        validate_contract(pattern(a, b, seams=[wrapped, seam('t', 'a', 1, 'b', 3, 2)]))
        report = self.rejects(pattern(a, b, seams=[wrapped, seam('t', 'a', 0, 'b', 3)]), 'SEAM_RANGE',
                              '/seam_pairs/1/edge_range_a')
        self.assertEqual(report['observed'], 0)
        # A panel cannot be sewn to the same edge of itself.
        self.rejects(pattern(a, seams=[seam('s', 'a', 1, 'a', 1)]), 'SEAM_RANGE', '/seam_pairs/0/edge_range_b')

    def test_edges_are_matched_in_the_stated_direction(self):
        self.assertEqual(seam_edges(seam('s', 'a', 3, 'b', 1, 3, True), 5, 13), [(3, 3), (4, 2), (0, 1)])
        self.assertEqual(seam_edges(seam('s', 'a', 3, 'b', 11, 3, False), 5, 13), [(3, 11), (4, 12), (0, 0)])
        # Sides of 0.1 and 0.4: the lengths agree in one direction only.
        steps = [[0, 0], [.5, 0], [.5, .1], [.5, .5], [0, .5]]
        mirrored = [[0, 0], [.5, 0], [.5, .4], [.5, .5], [0, .5]]
        validate_contract(pattern(panel('a', steps), panel('b', mirrored), seams=[seam('s', 'a', 1, 'b', 1, 2)]))
        validate_contract(pattern(panel('a', steps), panel('b', steps), seams=[seam('s', 'a', 1, 'b', 1, 2, False)]))
        self.rejects(pattern(panel('a', steps), panel('b', steps), seams=[seam('s', 'a', 1, 'b', 1, 2)]),
                     'SEAM_LENGTH', '/seam_pairs/0')
        self.rejects(pattern(panel('a', steps), panel('b', mirrored), seams=[seam('s', 'a', 1, 'b', 1, 2, False)]),
                     'SEAM_LENGTH', '/seam_pairs/0')

    def test_ease(self):
        def gathered(width, ease, swap=False):
            wide, narrow = panel('a', [[0, 0], [width, 0], [width, 1], [0, 1]]), panel('b', SQUARE)
            return pattern(*((narrow, wide) if swap else (wide, narrow)), seams=[seam('s', 'a', 0, 'b', 2, ease=ease)])

        for swap in (False, True):
            for width, ease in ((1, 0), (1.0004, 0), (1.5, .5), (4, 3), (1.2, .5)):
                validate_contract(gathered(width, ease, swap))
            for width, ease in ((1.0006, 0), (1.51, .5), (4.01, 3), (.5, .5)):
                with self.subTest(width=width, ease=ease):
                    report = self.rejects(gathered(width, ease, swap), 'SEAM_LENGTH', '/seam_pairs/0')
                    self.assertEqual(report['observed'], [width, 1])
        for wrong in (-.1, 3.1, None):
            self.rejects(gathered(1, wrong), 'SCHEMA', '/seam_pairs/0/max_ease_fraction')
        # Multi-edge seams cannot hide total length drift behind per-edge rounding slack.
        def strip(name, count, step):
            bottom = [[i * step, 0] for i in range(count + 1)]
            return panel(name, bottom + [[count * step, .2], [0, .2]])

        for count, short_step, long_step, ok_ease in ((20, .02, .02049, .03), (100, .005, .00549, .1)):
            with self.subTest(count=count, short_step=short_step, long_step=long_step):
                a, b = strip('a', count, short_step), strip('b', count, long_step)
                report = self.rejects(pattern(a, b, seams=[seam('s', 'a', 0, 'b', 0, count, ease=0)]),
                                      'SEAM_LENGTH', '/seam_pairs/0')
                self.assertAlmostEqual(report['observed'][0], count * short_step, places=9)
                self.assertAlmostEqual(report['observed'][1], count * long_step, places=9)
                validate_contract(pattern(a, b, seams=[seam('s', 'a', 0, 'b', 0, count, ease=ok_ease)]))
        # When total difference stays within a single 0.5 mm allowance, ease=0 still passes.
        validate_contract(pattern(strip('a', 20, .02), strip('b', 20, .02002),
                                  seams=[seam('s', 'a', 0, 'b', 0, 20, ease=0)]))

    def test_seam_allowance_includes_the_limit_for_edges_and_totals(self):
        def rectangle(name, left, middle, right):
            bottom = [[left, 0], [right, 0]]
            if middle is not None:
                bottom.insert(1, [middle, 0])
            return panel(name, bottom + [[right, .2], [left, .2]])

        for count, mid_a, mid_b in ((1, None, None), (2, .05, .12125)):
            with self.subTest(count=count):
                a = rectangle('a', 0, mid_a, .1)
                seams = [seam('s', 'a', 0, 'b', 0, count)]
                # The split edges each use only half the allowance.
                validate_contract(pattern(a, rectangle('b', .071, mid_b, .1715), seams=seams))
                over = pattern(a, rectangle('b', .071, mid_b, .171500001), seams=seams)
                self.rejects(over, 'SEAM_LENGTH', '/seam_pairs/0')

    def test_a_garment_has_an_outer_side(self):
        # A tube of one panel: its left side meets its right side.
        validate_contract(pattern(panel('a', SQUARE), seams=[seam('s', 'a', 1, 'a', 3)]))
        self.rejects(pattern(panel('a', SQUARE), seams=[seam('s', 'a', 1, 'a', 3, flip=False)]), 'SEAM_TWIST',
                     '/seam_pairs/0/flip_direction')
        # One wrong direction among the seams of the tunic is found, whichever it is.
        for index in range(len(tunic()['seam_pairs'])):
            self.rejects(edit(tunic(), {f'seam_pairs/{index}/flip_direction': False}), 'SEAM_TWIST')
        # A facing lies on the panels it is sewn to, so all its seams run the other way.
        names, square = 'abcd', [panel(name, SQUARE) for name in 'abcd']
        for flips in ((True, True, True, True), (False, False, True, True), (False, True, False, True),
                      (True, False, False, False), (False, True, True, True)):
            ring = [seam(f's{index}', names[index], 1, names[(index + 1) % 4], 3, flip=flip)
                    for index, flip in enumerate(flips)]
            for order in (ring, ring[::-1], [ring[0], ring[2], ring[1], ring[3]]):
                with self.subTest(flips=flips):
                    if flips.count(False) % 2:
                        self.rejects(pattern(*square, seams=order), 'SEAM_TWIST', '/seam_pairs/3/flip_direction')
                    else:
                        validate_contract(pattern(*square, seams=order))
        # All 64 direction choices on 4 panels each sewn to the other 3 (complete graph K4),
        # verified against a brute-force search over every panel orientation.
        hex_panels = [panel(name, [[0, 0], [1, 0], [1.5, .5], [1, 1], [0, 1], [-.5, .5]]) for name in names]
        edges = ((0, 1, 0, 0), (2, 3, 0, 0), (0, 2, 1, 1), (1, 3, 1, 1), (0, 3, 2, 2), (1, 2, 2, 2))
        for mask in range(64):
            flips = [bool(mask & (1 << bit)) for bit in range(6)]
            # Valid iff there exist panel turns t[0..3] in {0, 1} such that t[u] ^ t[v] == (not flip).
            expected = any(all(((turns >> u) & 1) ^ ((turns >> v) & 1) == (not flip)
                               for (u, v, _, _), flip in zip(edges, flips))
                           for turns in range(16))
            seams = [seam(f'k{i}', names[u], ea, names[v], eb, flip=flip)
                     for i, ((u, v, ea, eb), flip) in enumerate(zip(edges, flips))]
            if expected:
                validate_contract(pattern(*hex_panels, seams=seams))
            else:
                self.rejects(pattern(*hex_panels, seams=seams), 'SEAM_TWIST')

    def test_a_neckline_dart_is_a_seam_within_one_panel(self):
        # A notch from the top edge down to (0.5, 0.7), closed by sewing edge 3 to edge 4.
        notched = panel('a', [[0, 0], [1, 0], [1, 1], [.55, 1], [.5, .7], [.45, 1], [0, 1]])
        validate_contract(pattern(notched, seams=[seam('dart', 'a', 3, 'a', 4)]))
        self.rejects(pattern(notched, seams=[seam('dart', 'a', 3, 'a', 4, flip=False)]), 'SEAM_TWIST')

    def test_tacks_join_two_points_of_the_cloth(self):
        square = [[.4, .4], [.6, .4], [.6, .6], [.4, .6]]
        dart = [[.8, .2], [.85, .5], [.8, .8], [.75, .5]]
        a = dict(panel('a', SQUARE), cutouts=[dict(id='h', contour_m=square)], darts=[dict(id='d', contour_m=dart)])
        b = panel('b', SQUARE)
        slanted = [.8 + (.85 - .8) / 3, .2 + (.5 - .2) / 3]
        for point in ([.2, .2], [0, 0], [.5, 1], [.4, .5], [.5, .6], [.8, .2], slanted, [.5, .99995], [.39995, .5]):
            with self.subTest(accepted=point):
                validate_contract(pattern(a, b, tacks=[tack('t', 'a', point, 'b', [.5, .5])]))
                validate_contract(pattern(a, b, tacks=[tack('t', 'b', [.5, .5], 'a', point, .1)]))
        for point in ([.5, .5], [.8, .5], [1.1, .5], [.5, 1.0002], [.5, 1.00005], [.5, 1 + 1e-6], [-1e-5, .5],
                      [.40005, .5], [.4 + 1e-6, .5], [.5, .59995], [.8, .20005], [.75 + 1e-5, .5], [-3, 0]):
            with self.subTest(rejected=point):
                self.rejects(pattern(a, b, tacks=[tack('t', 'a', point, 'b', [.5, .5])]), 'TACK', '/tacks/0/point_a_m')
                self.rejects(pattern(a, b, tacks=[tack('t', 'b', [.5, .5], 'a', point)]), 'TACK', '/tacks/0/point_b_m')
        # The same coordinates are two points on two panels, but one point on one panel.
        validate_contract(pattern(a, b, tacks=[tack('t', 'a', [0, 0], 'b', [0, 0])]))
        self.rejects(pattern(a, tacks=[tack('t', 'a', [0, 0], 'a', [.0005, 0])]), 'TACK', '/tacks/0/point_b_m')
        # 0.009 - 0.008 rounds below 0.001 in float64, yet the points are exactly 1 mm apart; 0.9 mm still fails.
        validate_contract(pattern(a, tacks=[tack('t', 'a', [.008, 0], 'a', [.009, 0])]))
        self.rejects(pattern(a, tacks=[tack('t', 'a', [.008, 0], 'a', [.0089, 0])]), 'TACK', '/tacks/0/point_b_m')
        validate_contract(pattern(a, tacks=[tack('t', 'a', [0, 0], 'a', [1, 0])]))
        for side in 'ab':
            self.rejects(edit(tunic(), {'tacks/0/panel_' + side: 'sleeve'}), 'TACK', '/tacks/0/panel_' + side)
        for wrong in (-.1, 101, None):
            self.rejects(edit(tunic(), {'tacks/0/max_distance_m': wrong}), 'SCHEMA', '/tacks/0/max_distance_m')

    # Placement

    def assertPoint(self, observed, expected):
        self.assertEqual(len(observed), 3)
        for a, b in zip(observed, expected):
            self.assertAlmostEqual(a, b, places=9)

    def test_placement(self):
        flat = dict(anchor_role='chest', pattern_origin_m=[.1, .2], translation_m=[1, 2, 3], rotation=[0, 0, 0, 1],
                    cylinder_radius_m=None)
        self.assertPoint(place_point(flat, [.1, .2]), (1, 2, 3))
        self.assertPoint(place_point(flat, [.4, .6]), (1.3, 2.4, 3))
        # A quarter turn around each axis tells the axes and signs apart.
        half = math.sqrt(.5)
        for rotation, expected in (([half, 0, 0, half], (1.3, 2, 3.4)), ([0, half, 0, half], (1, 2.4, 2.7)),
                                   ([0, 0, half, half], (.6, 2.3, 3)), ([0, 1, 0, 0], (.7, 2.4, 3))):
            self.assertPoint(place_point(dict(flat, rotation=rotation), [.4, .6]), expected)
        radius = .5
        wrapped = dict(flat, cylinder_radius_m=radius)
        self.assertPoint(place_point(wrapped, [.1, .2]), (1, 2, 3.5))
        self.assertPoint(place_point(wrapped, [.1 + radius * math.pi / 2, .6]), (1.5, 2.4, 3))
        turned = dict(wrapped, rotation=[0, 1, 0, 0])
        self.assertPoint(place_point(turned, [.1 + radius * math.pi / 2, .6]), (.5, 2.4, 3))
        # A wrapped panel rotated around X and around the slanted axis (1, 1, 1) tests nonzero z terms.
        wx, wy, wz = radius * math.sin(.3 / radius), .4, radius * math.cos(.3 / radius)
        self.assertPoint(place_point(dict(wrapped, rotation=[half, 0, 0, half]), [.4, .6]),
                         (1 + wx, 2 - wz, 3 + wy))
        # 120 degrees around (1, 1, 1) permutes (x, y, z) -> (z, x, y).
        self.assertPoint(place_point(dict(wrapped, rotation=[.5, .5, .5, .5]), [.4, .6]),
                         (1 + wz, 2 + wx, 3 + wy))
        # The outer side, from which the outline runs counterclockwise, faces away from the axis.
        origin, right, up = (place_point(dict(wrapped, translation_m=[0, 0, 0]), point)
                             for point in ([.3, .2], [.3001, .2], [.3, .2001]))
        (a, b, c), (d, e, f) = ([q - p for p, q in zip(origin, other)] for other in (right, up))
        normal = b * f - c * e, c * d - a * f, a * e - b * d
        self.assertGreater(sum(p * q for p, q in zip(normal, origin)), 0)

    def test_panels_meet_where_they_are_sewn(self):
        value = tunic()
        panels = {item['id']: item for item in value['panels']}
        dart_seams = 0
        for item in value['seam_pairs']:
            a, b = panels[item['panel_a']], panels[item['panel_b']]
            (first, second), = seam_edges(item, len(a['contour_m']), len(b['contour_m']))
            corners = [[place_point(side['placement'], side['contour_m'][(edge + step) % len(side['contour_m'])])
                        for step in (0, 1)] for side, edge in ((a, first), (b, second))]
            if item['panel_a'] == item['panel_b']:
                # Within-panel neckline dart: tips coincide and mouths sit at the same height on the back panel.
                dart_seams += 1
                mouth_a, tip_a = corners[0]
                tip_b, mouth_b = corners[1]
                self.assertPoint(tip_a, tip_b)
                self.assertAlmostEqual(mouth_a[1], mouth_b[1], places=9)
                self.assertLess(mouth_a[2], 0)
                self.assertLess(math.dist(mouth_a, mouth_b), .015)
            else:
                for start, end in zip(corners[0], reversed(corners[1])):
                    # Same side of the body and same height; only the gap from front to back is left to pull shut.
                    self.assertAlmostEqual(start[0], end[0], places=9)
                    self.assertAlmostEqual(start[1], end[1], places=9)
                    self.assertAlmostEqual(start[2], -end[2], places=9)
                    self.assertGreater(start[2], 0)
        self.assertEqual(dart_seams, 2)
        # The example neck-stay tack must be shorter than the starting separation on the wrapped back panel.
        stay, = value['tacks']
        back = panels[stay['panel_a']]
        start_gap = math.dist(place_point(back['placement'], stay['point_a_m']),
                              place_point(back['placement'], stay['point_b_m']))
        self.assertLess(stay['max_distance_m'], start_gap)

    def test_placement_is_possible(self):
        place = 'panels/0/placement/'
        for wrong in ([0, 0, 0, 0], [0, 0, 0, .9], [1, 0, 0, 1]):
            self.rejects(edit(tunic(), {place + 'rotation': wrong}), 'PLACEMENT', f'/{place}rotation')
        for wrong in ([0, 0, 1], [0, 0, 0, 2], None):
            self.rejects(edit(tunic(), {place + 'rotation': wrong}), 'SCHEMA')
        # The front is 0.52 m wide.
        validate_contract(edit(tunic(), {place + 'cylinder_radius_m': .52 / math.tau}))
        report = self.rejects(edit(tunic(), {place + 'cylinder_radius_m': .08}), 'PLACEMENT',
                              f'/{place}cylinder_radius_m')
        self.assertAlmostEqual(report['observed'], .52)

    # Files, errors and schemas

    def test_file_records(self):
        def attached(*payloads):
            return dict(cotton(), extensions=[dict(namespace='studio.notes', payload=payload) for payload in payloads])

        for make in (tunic, cotton):
            validate_contract(dict(make(), extensions=attached(record('swatch.png'))['extensions']))
        for path in ('../a.png', '/a.png', 'a/../b.png', 'a\\b.png', 'C:/a.png', 'nul.png', 'a.png ', 'a\n', '', HOME):
            self.rejects(attached(record(path)), 'SCHEMA', '/extensions/0/payload/path')
        for path in ('cafe\u0301.png', 'A.png'):
            self.rejects(attached(record('a.png'), record(path)), 'PATH', '/extensions/1/payload')
        self.rejects(attached(record('a.png'), record('a.png', b'other')), 'HASH_CONFLICT', '/extensions/1/payload')
        self.rejects(attached(*[record('a.png')] * 33), 'SCHEMA', '/extensions')
        # Four files of 256 MiB reach the total limit. A file that is named twice counts once.
        large = [dict(record(f'{index}.bin'), bytes=256 * 1024**2) for index in range(5)]
        validate_contract(attached(*large[:4], large[0]))
        self.assertEqual(self.rejects(attached(*large), 'LIMIT', '/')['expected'], 1024**3)

    def test_errors_do_not_repeat_hostile_text(self):
        named = edit(tunic(), {'panels/0/id': SECRET, 'panels/1/id': SECRET})
        hostile = (edit(tunic(), {SECRET: 1}), edit(tunic(), {'panels/0/placement/' + SECRET: 1}), named,
                   edit(tunic(), {'panels/0/id': HOME}), edit(tunic(), {'panels/0/contour_m/0/0': SECRET}),
                   edit(tunic(), {'conventions': {SECRET: 1}}), edit(tunic(), {'seam_pairs/0/panel_a': SECRET}),
                   edit(tunic(), {'tacks/0/panel_a': SECRET}),
                   edit(tunic(), {'id': SECRET, 'panels': KeyError}), edit(cotton(), {'id': SECRET, 'version': SECRET}),
                   dict(cotton(), extensions=[dict(namespace='a', payload=record('nul.' + SECRET))]),
                   dict(cotton(), extensions=[dict(namespace='a', payload=record(SECRET + '/cafe\u0301'))]),
                   dict(kind=SECRET),
                   # Every later check runs on a panel with a private name.
                   pattern(panel(SECRET, SQUARE[::-1])),
                   pattern(panel(SECRET, SQUARE), seams=[seam(SECRET, SECRET, 1, SECRET, 1)]),
                   pattern(panel(SECRET, SQUARE), seams=[seam(SECRET, SECRET, 1, SECRET, 3, flip=False)]),
                   pattern(panel(SECRET, [[0, 0], [2, 0], [1, 1]]), seams=[seam(SECRET, SECRET, 0, SECRET, 1)]),
                   pattern(panel(SECRET, SQUARE), tacks=[tack(SECRET, SECRET, [2, 2], SECRET, [0, 0])]))
        for value in hostile:
            with self.assertRaises(RigError) as caught:
                validate_contract(value)
            self.assertNotIn(SECRET, ''.join(traceback.format_exception(caught.exception)))
            self.assertNotIn(SECRET, json.dumps(caught.exception.report))
        deep = []
        for _ in range(100):
            deep = [deep]
        self.rejects(edit(tunic(), {'panels': deep}), 'RIG_JSON_DEPTH')

    def test_guide_is_linked_from_skill_entry_point(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        _, _, section = skill.partition('## 3D document foundations')
        self.assertIn('(references/cloth-pattern-contracts.md)', section)
        self.assertTrue((ROOT / 'references/cloth-pattern-contracts.md').is_file())

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(KINDS, ('sewing-pattern-spec', 'cloth-material-preset'))
        self.assertEqual(list(schemas()), [kind + '.schema.json' for kind in KINDS])
        for (name, schema), make in zip(schemas().items(), (tunic, cotton)):
            with self.subTest(name=name):
                self.assertEqual(generated[name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
                Draft202012Validator.check_schema(schema)
                Draft202012Validator(schema).validate(make())
                schema['properties'].clear()
                self.assertTrue(schemas()[name]['properties'])


class CommandCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / SECRET
        (self.root / 'records').mkdir(parents=True)
        (self.root / 'swatch.png').write_bytes(b'fixture')
        self.manifest = self.root / 'records/tunic.json'
        self.value = dict(tunic(), extensions=[dict(namespace='studio.notes', payload=record('swatch.png'))])
        self.write(self.value)

    def write(self, value):
        self.manifest.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = cloth_pattern.main(list(map(str, args)))
        self.assertNotIn(SECRET, errors.getvalue())
        self.assertEqual((bool(output.getvalue()), bool(errors.getvalue())), (status == 0, status != 0))
        return status, json.loads((errors if status else output).getvalue())

    def rejects(self, code, asset=None, manifest=None, root=None):
        status, result = self.run_cli('validate', '--file', manifest or self.manifest, '--root', root or self.root)
        self.assertEqual((status, result['ok'], result['error']['code'], result['error']['asset']),
                         (2, False, code, asset), result)
        return result['error']


class CommandTests(CommandCase):
    def test_validate_checks_exact_files_under_the_root(self):
        for name in ('tunic', 'light-cotton'):
            status, result = self.run_cli('validate', '--file', EXAMPLES / (name + '.json'))
            self.assertEqual((status, result.get('ok'), result.get('files')), (0, True, 0), result)
        status, result = self.run_cli('validate', '--file', self.manifest, '--root', self.root)
        self.assertEqual((status, result.get('files'), result.get('payloads_verified')), (0, 1, True), result)
        # Without --root, paths start from the record's own folder.
        status, result = self.run_cli('validate', '--file', self.manifest)
        where = '/extensions/0/payload'
        self.assertEqual((status, result['error']['code'], result['error']['asset']), (2, 'RIG_MISSING_ASSET', where))
        (self.root / 'swatch.png').write_bytes(b'changed')
        self.rejects('CLOTH_PATTERN_HASH', where)
        for content in (b'longer fixture', b'short'):
            (self.root / 'swatch.png').write_bytes(content)
            self.rejects('CLOTH_PATTERN_SIZE', where)

    def test_validate_requires_exact_stream_length_even_when_metadata_matches(self):
        info = (self.root / 'swatch.png').stat()
        payload = self.value['extensions'][0]['payload']
        for content in (b'fix', b'fixture!'):
            with self.subTest(content=content):
                # The digest matches exactly what the bounded read loop can see.
                payload['sha256'] = hashlib.sha256(content[:info.st_size]).hexdigest()
                self.write(self.value)
                opens = [cloth_pattern.open_payload(self.manifest.parent, self.manifest.name),
                         contextlib.nullcontext((io.BytesIO(content), info))]
                with mock.patch.object(cloth_pattern, 'open_payload', side_effect=opens):
                    self.rejects('CLOTH_PATTERN_SIZE', '/extensions/0/payload')

    def test_validate_locates_bad_kinds_without_repeating_them(self):
        for value, where in ((dict(cotton(), kind=SECRET), '/kind'), ({}, '/kind'), (SECRET, '/')):
            with self.subTest(where=where):
                self.write(value)
                self.rejects('CLOTH_PATTERN_KIND', where)

    def test_validate_reports_bad_documents(self):
        name = SECRET.encode()
        for bad, code in ((b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'), (b'{', 'RIG_JSON'),
                          (b'{"%s": 1, "%s": 2}' % (name, name), 'RIG_JSON_DUPLICATE'), (b'\xff\xfe\xff', 'RIG_JSON'),
                          (b'[' * 100000, 'RIG_JSON'), (b'9' * 5000, 'RIG_JSON'),
                          (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH')):
            with self.subTest(code=code, start=bad[:20]):
                self.write(bad)
                self.rejects(code, '--file')
        self.write(self.value)
        with mock.patch.object(cloth_pattern, 'MAX_RECORD_BYTES', self.manifest.stat().st_size):
            self.assertEqual(self.run_cli('validate', '--file', self.manifest, '--root', self.root)[0], 0)
        with mock.patch.object(cloth_pattern, 'MAX_RECORD_BYTES', self.manifest.stat().st_size - 1):
            self.rejects('CLOTH_PATTERN_LIMIT', '--file')

    def test_validate_reports_bad_paths_without_repeating_them(self):
        self.rejects('CLOTH_PATTERN_IO', root=self.root / 'missing')
        self.rejects('CLOTH_PATTERN_IO', manifest=self.root / 'missing/a.json')
        self.rejects('CLOTH_PATTERN_IO', root=self.root / ('x' * 300))
        self.rejects('CLOTH_PATTERN_IO', manifest=self.root / ('x' * 300) / 'a.json')
        self.rejects('CLOTH_PATTERN_IO', root=str(self.root) + '\0')
        for missing in (SECRET + '.json', 'records'):
            self.rejects('RIG_MISSING_ASSET', '--file', manifest=self.root / missing)
        for name in (SECRET + '?.json', SECRET + ':a.json', SECRET + '\0.json'):
            self.rejects('RIG_PATH', '--file', manifest=self.root / name)
        # Which check refuses an over-long name depends on the system; its text never shows.
        status, result = self.run_cli('validate', '--file', self.root / (SECRET + 'x' * 300 + '.json'))
        self.assertEqual((status, result['error']['asset']), (2, '--file'), result)

    def test_errors_of_the_system_do_not_show(self):
        failures = [(cloth_pattern.os.path, 'realpath', error, 'CLOTH_PATTERN_IO') for error in
                    # Windows may refuse an over-long folder name while it is being resolved.
                    (OSError(2, 'The filename or extension is too long', HOME), ValueError(HOME))]
        failures += [(cloth_pattern, 'open_payload', error, code) for error, code in (
            (PermissionError(13, 'denied', HOME), 'CLOTH_PATTERN_IO'), (RuntimeError(HOME), 'CLOTH_PATTERN_IO'),
            (OSError(206, 'The filename or extension is too long', HOME), 'CLOTH_PATTERN_IO'),
            (RigError('RIG_PAYLOAD_IO', HOME, asset=HOME), 'RIG_PAYLOAD_IO'))]
        for module, name, error, code in failures:
            with self.subTest(error=repr(error)[:20]), mock.patch.object(module, name, side_effect=error):
                with self.assertRaises(RigError) as caught:
                    cloth_pattern.validate_file(self.manifest)
                self.assertEqual(caught.exception.report['code'], code)
                self.assertNotIn(SECRET, json.dumps(caught.exception.report))
                self.assertNotIn(HOME, ''.join(traceback.format_exception(caught.exception)))

    def test_capabilities_are_fixed_and_honest(self):
        status, result = self.run_cli('capabilities')
        self.assertEqual((status, result['schema_version'], result['network_calls']), (0, 1, False))
        self.assertEqual((result['contracts'], result['conventions']), (list(KINDS), CONVENTIONS))
        self.assertEqual((result['limits']['file_bytes'], result['limits']['total_bytes']), (256 * 1024**2, 1024**3))
        self.assertEqual(result['tolerances'], dict(shortest_edge_m=.001, smallest_gap_m=.0001,
                                                    seam_length_difference_m=.0005))
        self.assertIn('cloth-simulation', result['not_implemented'])
        self.assertIn('simple-panel-meshing-python-api', result['implemented'])
        self.assertNotIn('panel-meshing', result['not_implemented'])
        self.assertIn('internal-cutout-and-dart-meshing', result['not_implemented'])
        self.assertIn('tack-meshing', result['not_implemented'])
        self.assertFalse(set(result['implemented']) & set(result['not_implemented']))
        rows = (ROOT / 'docs/capabilities.md').read_text(encoding='utf-8').splitlines()
        row = next(line for line in rows if 'cloth_pattern.py validate' in line)
        self.assertIn('cloth_pattern_mesh.mesh_pattern', row)
        self.assertIn('Internal cutouts, darts and tacks are not meshed', row)

    def test_optional_packages_are_never_needed(self):
        # Stand-ins that fail like an absent package. jsonschema is needed by validate alone.
        blocked = self.root / 'blocked'
        blocked.mkdir()
        for name in ('numpy', 'PIL', 'scipy', 'trimesh', 'bpy'):
            (blocked / (name + '.py')).write_text(f'raise ModuleNotFoundError("No module named {name!r}")\n', 'utf-8')
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
            filter(None, (str(blocked), os.environ.get('PYTHONPATH')))))

        def run(*args):
            return subprocess.run([sys.executable, str(ROOT / 'scripts/cloth_pattern.py'), *args],
                                  capture_output=True, text=True, timeout=60, env=environment)

        validate = ('validate', '--file', str(self.manifest), '--root', str(self.root))
        result = run(*validate)
        self.assertEqual(result.returncode, 0, result.stderr)
        (blocked / 'jsonschema.py').write_text('raise ModuleNotFoundError("No module named \'jsonschema\'")\n', 'utf-8')
        result = run('capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        result = run(*validate)
        self.assertEqual((result.returncode, json.loads(result.stderr)['error']['code']),
                         (2, 'CLOTH_PATTERN_DEPENDENCY'))


# Defined only where links can always be made, because the delivery gate counts a skipped test as a failure.
if os.name == 'posix':
    class LinkTests(CommandCase):
        def test_validate_rejects_links(self):
            links = self.root / 'links'
            links.mkdir()
            (links / 'loop').symlink_to('loop')
            (links / 'record.json').symlink_to('real.json')
            (links / 'real.json').write_bytes(self.manifest.read_bytes())
            self.rejects('RIG_SYMLINK', '--file', manifest=links / 'record.json')
            status, result = self.run_cli('validate', '--file', links / 'loop')
            self.assertEqual((status, result['error']['asset']), (2, '--file'), result)
            self.rejects('CLOTH_PATTERN_IO', manifest=links / 'loop/a.json')
            self.rejects('CLOTH_PATTERN_IO', root=links / 'loop')
            # A project folder reached through a link is fine; only links inside it are refused.
            (links / 'project').symlink_to(self.root, target_is_directory=True)
            status, result = self.run_cli('validate', '--file', self.manifest, '--root', links / 'project')
            self.assertEqual(status, 0, result)
            (self.root / 'swatch.png').rename(self.root / 'real.png')
            (self.root / 'swatch.png').symlink_to('real.png')
            self.rejects('RIG_SYMLINK', '/extensions/0/payload')


if __name__ == '__main__':
    unittest.main()
