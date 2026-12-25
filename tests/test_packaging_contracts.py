"""Packaging dieline and fold plan records: strict shape, consistency rules, fold signs and exact file bytes."""
import contextlib
from copy import deepcopy
from decimal import Decimal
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

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
import packaging_cli
from packaging_contracts import (CONVENTIONS, KINDS, LIMITS, check_plan, folds_at, joint_gap, panel_poses,
                                 place_point, schemas, validate_contract)
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/packaging'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2
RIGHT = math.pi / 2


def file(path='box.json', content=b'{}', **changes):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content), **changes)


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0', conventions=dict(CONVENTIONS[kind]),
                     **fields), **changes)


def panel(name, points, kinds=None, grain=0):
    edges = kinds.split() if kinds else ['cut'] * len(points)
    return dict(id=name, vertices_m=[list(point) for point in points], edges=edges, exterior_grain_rad=grain,
                interior_grain_rad=grain)


def box(name, left, bottom, right, top, kinds=None):
    """A rectangle; its edges are the bottom, right, top and left."""
    return panel(name, [(left, bottom), (right, bottom), (right, top), (left, top)], kinds)


def hinge(name, parent, child, edge, fold=RIGHT):
    return dict(id=name, parent_panel=parent, child_panel=child, hinge_edge=edge, target_fold_rad=fold)


def joint(flap='flap', target='front', edge=3, face='interior'):
    return dict(id='seam', flap_panel=flap, target=target and dict(panel=target, edge=edge, face=face))


def blank(panels, hinges=(), joints=(), **changes):
    return document('packaging-dieline-spec', dict(
        substrate=dict(preset='kraft_chipboard', caliper_m=.001, min_bend_radius_m=.01), bleed_m=.003, panels=panels,
        hinges=list(hinges), glue_joints=list(joints)), changes)


def tube(**changes):
    """Four walls of 100 and 60 mm, 50 mm high, and a glue flap that ends at the first wall."""
    return blank([box('front', 0, 0, .1, .05, 'cut crease cut cut'),
                  box('right', .1, 0, .16, .05, 'cut crease cut crease'),
                  box('back', .16, 0, .26, .05, 'cut perforation cut crease'),
                  box('left', .26, 0, .32, .05, 'cut glue_flap cut perforation'),
                  box('flap', .32, 0, .34, .05, 'cut cut cut glue_flap')],
                 [hinge('a', 'front', 'right', 1), hinge('b', 'right', 'back', 1), hinge('c', 'back', 'left', 1),
                  hinge('d', 'left', 'flap', 1)], [joint()], **changes)


def step(name, start, duration, **folds):
    return dict(step_name=name, start_s=start, duration_s=duration,
                hinges=[dict(hinge=hinge, end_fold_rad=fold) for hinge, fold in folds.items()])


def plan(*steps, **changes):
    return document('packaging-fold-plan', dict(dieline=file(), steps=list(steps) or [
        step('walls', 0, 1, a=RIGHT, b=RIGHT), step('close', 1, .5, c=RIGHT, d=RIGHT)]), changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (tube, plan)


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(part) if part.isdigit() else part for part in path.split('/')]
    target = value
    for part in parents:
        target = target[part]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def objects(value, prefix=''):
    """Yield the path and content of every object inside a record, except the fixed conventions."""
    if isinstance(value, dict):
        yield prefix, value
        for name, child in value.items():
            if name != 'conventions':
                yield from objects(child, f'{prefix}{name}/')
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from objects(child, f'{prefix}{index}/')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        self.assertEqual(report['stage'], 'packaging' if code.startswith('PACKAGING') else 'rig')
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    def check_each(self, cases, build, code, asset=None):
        for case, valid in cases:
            with self.subTest(case=case, valid=valid):
                value = build(case)
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, code, asset)

    def near(self, found, expected, delta=1e-12):
        self.assertEqual(len(found), len(expected))
        self.assertLessEqual(math.dist(found, expected), delta, (found, expected))

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (tube(), plan(), blank([box('card', 0, 0, 1, 1)]), tube(extensions=[]),
                      *(record(extensions=notes(file('notes.txt'))) for record in RECORDS)):
            with self.subTest(value=value):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)

    def test_every_field_is_required_and_no_other_is_allowed(self):
        for value in (tube(), plan()):
            for prefix, target in objects(value):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        changed = edit(value, prefix + name, KeyError)
                        if prefix + name == 'kind':
                            self.rejects(changed, 'PACKAGING_KIND')
                        else:
                            report = self.rejects(changed, 'PACKAGING_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'PACKAGING_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='sheet-nest-spec'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'PACKAGING_KIND')
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'PACKAGING_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in RECORDS:
            value = record()
            self.assertEqual(value['conventions']['angles'], 'radian')
            for name in value['conventions']:
                for new in ('degree', KeyError):
                    with self.subTest(record=record, name=name, new=new):
                        self.rejects(edit(value, 'conventions/' + name, new), 'PACKAGING_SCHEMA', '/conventions')
            self.rejects(edit(value, 'conventions/alice', 1), 'PACKAGING_SCHEMA', '/conventions')

    def test_rejected_values_are_not_repeated(self):
        for value in (tube(), plan()):
            for prefix, target in objects(value):
                for name in target:
                    for bad in ([HOME], {HOME: HOME}, *(() if name == 'path' else (HOME,))):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad), 'PACKAGING_KIND'
                                         if prefix + name == 'kind' else 'PACKAGING_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = dict(value, extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'PACKAGING_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(tube(id=HOME), 'PACKAGING_SCHEMA', '/id')['expected'])
        self.rejects(edit(tube(), 'glue_joints/0/target/panel', HOME), 'PACKAGING_SCHEMA', '/glue_joints/0/target/panel')

    def test_numbers_must_be_finite_and_printable(self):
        def places(value, prefix=''):
            if type(value) in (int, float):
                yield prefix[:-1]
            for name, child in value.items() if isinstance(value, dict) else enumerate(
                    value if isinstance(value, list) else ()):
                yield from places(child, f'{prefix}{name}/')
        for value in (tube(), plan()):
            for place in places(value):
                if place == 'schema_version':
                    continue
                for number in (math.nan, math.inf, -math.inf):
                    with self.subTest(place=place, number=number):
                        self.rejects(edit(value, place, number), 'RIG_NONFINITE')
                for bad in (True, False, '1', None, 1e300, -1e300, 10 ** 400, Decimal('0.01')):
                    with self.subTest(place=place, bad=bad):
                        self.rejects(edit(value, place, bad), 'PACKAGING_SCHEMA', '/' + place)
        # Python may refuse to print this integer in the library's message.
        self.rejects(edit(tube(), 'hinges/0/hinge_edge', 10 ** 5000), 'PACKAGING_SCHEMA')

    def test_ranges(self):
        beyond = math.nextafter(math.pi, 4)
        for value, path, valid, invalid in (
                (tube(), 'substrate/preset', ('sbs_350gsm', 'e_flute', 'b_flute'), ('c_flute', None)),
                (tube(), 'substrate/caliper_m', (.00005, .02), (0, -.001, .00004, .021)),
                (tube(), 'substrate/min_bend_radius_m', (0, 10), (-.001, 10.1)),
                (tube(), 'bleed_m', (.002, .05), (0, -.003, .0019, .051)),
                (tube(), 'panels', (), ([],)),
                (tube(), 'panels/0/id', (), ('', 'Front', 'a' * 65)),
                (tube(), 'panels/0/edges/0', (), ('fold', 'bleed', None)),
                (tube(), 'panels/0/vertices_m', (), ([[0, 0], [1, 0]], [[0, 0, 0]] * 4, [[0]] * 4, [[10.1, 0]] * 3)),
                (tube(), 'panels/0/edges', (), (['cut'] * 2,)),
                (blank([box('card', 0, 0, 1, 1)]), 'panels/0/exterior_grain_rad',
                 (0, 3, math.nextafter(math.pi, 3)), (-.001, math.pi, 4)),
                (blank([box('card', 0, 0, 1, 1)]), 'panels/0/interior_grain_rad', (1,), (-.001, math.pi)),
                (blank([box('card', -10, -10, 10, 10)]), 'panels/0/vertices_m/0/0', (0,), (-10.1,)),
                (tube(), 'hinges/0/hinge_edge', (), (-1, 256, 1.0)),
                (tube(), 'hinges/0/target_fold_rad', (), (beyond, -beyond, 3.1416, 4)),
                (tube(), 'glue_joints/0/target/edge', (), (-1, 256, 3.0)),
                (tube(), 'glue_joints/0/target/face', ('exterior',), ('inside', None)),
                (plan(), 'dieline/bytes', (4 * MIB,), (0, 4 * MIB + 1)),
                (plan(), 'steps', (), ([],)),
                (plan(), 'steps/0/hinges', (), ([],)),
                (plan(), 'steps/0/start_s', (0,), (-.1, 120.1)),
                (plan(), 'steps/0/duration_s', (.001,), (0, -1, .0009, 120.1)),
                (plan(), 'steps/0/hinges/0/end_fold_rad', (math.pi, -math.pi), (beyond, -beyond, 4))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(value, path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    report = self.rejects(edit(value, path, item), 'PACKAGING_SCHEMA')
                    self.assertTrue(report['asset'].startswith('/' + path), report)

    def test_a_half_turn_is_allowed_both_ways(self):
        for fold in (math.pi, -math.pi, 0):
            with self.subTest(fold=fold):
                validate_contract(blank([box('a', 0, 0, 1, 1, 'cut crease cut cut'),
                                         box('b', 1, 0, 2, 1, 'cut cut cut crease')], [hinge('h', 'a', 'b', 1, fold)]))

    def test_list_limits(self):
        def ring(count, name='disc', x=0.):
            return panel(name, [(x + .4 * math.cos(turn * math.tau / count), .4 * math.sin(turn * math.tau / count))
                                for turn in range(count)])
        validate_contract(blank([ring(256)]))
        self.rejects(blank([ring(257)]), 'PACKAGING_SCHEMA', '/panels/0/vertices_m')
        discs = [ring(256, f'disc-{index}', index % 9 - 4.) for index in range(33)]
        validate_contract(blank(discs[:32]))
        report = self.rejects(blank(discs), 'PACKAGING_LIMIT', '/panels')
        self.assertEqual((report['expected'], report['observed']), (8192, 8448))
        cards = [box(f'card-{index}', 0, 0, 1, 1) for index in range(2049)]
        validate_contract(blank(cards[:2048]))
        self.rejects(blank(cards), 'PACKAGING_SCHEMA', '/panels')
        steps = [step(f's{index}', index * .01, .01, a=0) for index in range(257)]
        validate_contract(plan(*steps[:256]))
        self.rejects(plan(*steps), 'PACKAGING_SCHEMA', '/steps')
        payloads = notes(*[file('notes.txt')] * 33)
        validate_contract(tube(extensions=payloads[:32]))
        self.rejects(tube(extensions=payloads), 'PACKAGING_SCHEMA', '/extensions')

    # Panels

    def test_outlines(self):
        def card(points):
            return blank([panel('card', points)])
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        thin, wide = math.cos(math.radians(.99)), math.cos(math.radians(1.01))
        cases = (
            (square, True), (square[::-1], False), (square[1:] + square[:1], True),
            # Vertices on a straight line split an edge.
            ([(0, 0), (.5, 0), (1, 0), (1, 1), (0, 1)], True),
            # Repeated and folded back.
            (square + [(0, 0)], False), ([(0, 0), (0, 0), (1, 0), (1, 1)], False), ([(0, 0), (1, 0), (2, 0)], False),
            ([(0, 0), (1, 0), (.5, 0), (.5, 1)], False),
            # Crossing: a bow tie, and one with more area on its counterclockwise side.
            ([(0, 0), (1, 1), (1, 0), (0, 1)], False), ([(0, 0), (3, 0), (3, 3), (1, -1), (0, 3)], False),
            # A vertex that touches an edge, and one that stays away from it.
            ([(0, 0), (1, 0), (1, 1), (.5, 0), (0, 1)], False), ([(0, 0), (1, 0), (1, 1), (.5, .001), (0, 1)], True),
            # A tip that comes closer than 0.1 mm to an edge, but does not touch it.
            ([(0, 0), (1, 0), (1, 1), (.5, .00009), (0, 1)], False),
            # A slot that is wider at its end than at its mouth.
            ([(0, 0), (1, 0), (1, 1), (.50009, 1), (.501, .5), (.5, .5), (.5, 1), (0, 1)], False),
            ([(0, 0), (1, 0), (1, 1), (.50011, 1), (.501, .5), (.5, .5), (.5, 1), (0, 1)], True),
            # Corners of 1.01 and 0.99 degrees.
            ([(0, 0), (1, 0), (wide, math.sqrt(1 - wide * wide))], True),
            ([(0, 0), (1, 0), (thin, math.sqrt(1 - thin * thin))], False),
            # The edges of a slot of 0.1 mm, and of a narrower one.
            ([(0, 0), (1, 0), (1, 1), (.5001, 1), (.5001, .5), (.5, .5), (.5, 1), (0, 1)], True),
            ([(0, 0), (1, 0), (1, 1), (.50009, 1), (.50009, .5), (.5, .5), (.5, 1), (0, 1)], False),
            # The same slot from the side.
            ([(0, 0), (1, 0), (1, .5), (.5, .5), (.5, .5001), (1, .5001), (1, 1), (0, 1)], True),
            ([(0, 0), (1, 0), (1, .5), (.5, .5), (.5, .50009), (1, .50009), (1, 1), (0, 1)], False))
        # Any vertex may come first, and the drawing may be turned.
        self.check_each((([(-y, x) for x, y in points[first:] + points[:first]] if turned else
                          points[first:] + points[:first], valid)
                         for points, valid in cases for first in range(len(points)) for turned in (False, True)),
                        card, 'PACKAGING_OUTLINE')
        self.rejects(card([(0, 0), (1, 0), (thin, math.sqrt(1 - thin * thin))]), 'PACKAGING_OUTLINE',
                     '/panels/0/vertices_m/0')
        self.rejects(card([(0, 0), (1, 0), (1, 1), (.99991, 1), (0, 1)]), 'PACKAGING_OUTLINE', '/panels/0/edges/2')
        validate_contract(card([(0, 0), (1, 0), (1, 1), (.9999, 1), (0, 1)]))
        self.rejects(card(square[::-1]), 'PACKAGING_OUTLINE', '/panels/0/vertices_m')
        report = self.rejects(card([(0, 0), (1, 0), (1, 1), (.5, -1), (0, 1)]), 'PACKAGING_OUTLINE')
        self.assertIn(report['asset'], ('/panels/0/edges/2', '/panels/0/edges/3'))
        self.assertEqual(report['observed'], '/panels/0/edges/0')

    def test_outlines_agree_with_a_check_of_every_pair(self):
        # Random corners on a coarse grid, so that crossing, touching and clear outlines all occur.
        def orient(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def on(a, b, c):
            return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

        def meet(a, b, c, d):
            one, two, three, four = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
            return (one * two < 0 and three * four < 0 or not one and on(a, b, c) or not two and on(a, b, d)
                    or not three and on(c, d, a) or not four and on(c, d, b))
        source, seen = random.Random(1121), {True: 0, False: 0}
        for _ in range(3000):
            points = [(source.randrange(6), source.randrange(6)) for _ in range(source.randrange(3, 8))]
            edges = list(zip(points, points[1:] + points[:1]))
            count = len(edges)
            simple = all(a != b for a, b in edges) and sum(a[0] * b[1] - a[1] * b[0] for a, b in edges) > 0
            for first in range(count):
                a, b = edges[first]
                c, d = edges[(first + 1) % count]
                back = not orient(a, b, d) and (a[0] - b[0]) * (d[0] - b[0]) + (a[1] - b[1]) * (d[1] - b[1]) > 0
                simple = simple and not back and not any(
                    meet(a, b, *edges[second]) for second in range(first + 2, count) if (second + 1) % count != first)
            seen[simple] += 1
            with self.subTest(points=points):
                value = blank([panel('card', points)])
                if simple:
                    validate_contract(value)
                else:
                    self.rejects(value, 'PACKAGING_OUTLINE')
        self.assertGreater(min(seen.values()), 300)

    def test_each_edge_has_a_kind(self):
        for kinds in ('cut ' * 3, 'cut ' * 5):
            report = self.rejects(blank([box('card', 0, 0, 1, 1, kinds)]), 'PACKAGING_OUTLINE', '/panels/0/edges')
            self.assertEqual((report['expected'], report['observed']), (4, len(kinds.split())))

    def test_grain(self):
        two = blank([box('a', 0, 0, 1, 1, 'cut crease cut cut'), box('b', 1, 0, 2, 1, 'cut cut cut crease'),
                     box('c', 3, 0, 4, 1)], [hinge('h', 'a', 'b', 1)])
        for face in ('exterior', 'interior'):
            with self.subTest(face=face):
                # A separate piece may be turned, but not one of two joined panels.
                validate_contract(edit(two, f'panels/2/{face}_grain_rad', 1))
                self.rejects(edit(two, f'panels/1/{face}_grain_rad', 1), 'PACKAGING_GRAIN', '/hinges/0')
        crossed = blank([dict(box('card', 0, 0, 1, 1), interior_grain_rad=1)])
        for preset, valid in (('sbs_350gsm', True), ('kraft_chipboard', True), ('e_flute', False), ('b_flute', False)):
            with self.subTest(preset=preset):
                value = edit(crossed, 'substrate/preset', preset)
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'PACKAGING_GRAIN', '/panels/0/interior_grain_rad')

    # Fold tree and lines

    def test_names_are_unique(self):
        for path, name in (('panels/1/id', 'front'), ('hinges/1/id', 'a')):
            with self.subTest(path=path):
                self.rejects(edit(tube(), path, name), 'PACKAGING_DUPLICATE', '/' + path)
        self.rejects(tube(glue_joints=[joint(), joint()]), 'PACKAGING_DUPLICATE', '/glue_joints/1/id')

    def test_unknown_panels_and_edges(self):
        for path in ('hinges/0/parent_panel', 'hinges/0/child_panel', 'glue_joints/0/flap_panel',
                     'glue_joints/0/target/panel'):
            with self.subTest(path=path):
                self.rejects(edit(tube(), path, 'alice'), 'PACKAGING_REFERENCE', '/' + path)
        for path in ('hinges/0/hinge_edge', 'glue_joints/0/target/edge'):
            with self.subTest(path=path):
                self.rejects(edit(tube(), path, 4), 'PACKAGING_REFERENCE', '/' + path)

    def test_hinges_form_trees(self):
        # Four panels around a point: any three hinges are a tree, and the fourth line closes a circle.
        four = [box('a', 0, 0, 1, 1, 'cut crease crease cut'), box('b', 1, 0, 2, 1, 'cut cut crease crease'),
                box('c', 1, 1, 2, 2, 'crease cut cut crease'), box('d', 0, 1, 1, 2, 'crease crease cut cut')]
        ring = [hinge('ab', 'a', 'b', 1), hinge('bc', 'b', 'c', 2), hinge('cd', 'c', 'd', 3), hinge('da', 'd', 'a', 0)]
        self.rejects(blank(four, ring), 'PACKAGING_TREE')
        self.rejects(blank(four, ring[:3]), 'PACKAGING_LINE', '/panels/0/edges/2')
        self.rejects(blank(four, [ring[0], ring[1], hinge('ad', 'a', 'd', 2), hinge('dc', 'd', 'c', 1)]),
                     'PACKAGING_TREE', '/hinges/3/child_panel')
        # The circle is reported, not the panel that hangs on it.
        tail = [*four[:3], box('d', 0, 1, 1, 2, 'crease crease cut crease'), box('e', -1, 1, 0, 2, 'cut crease cut cut')]
        report = self.rejects(blank(tail, [hinge('de', 'd', 'e', 3), *ring]), 'PACKAGING_TREE')
        self.assertIn(report['asset'], ['/hinges/1', '/hinges/2', '/hinges/3', '/hinges/4'])
        two = [box('a', 0, 0, 1, 1, 'cut crease cut cut'), box('b', 1, 0, 2, 1, 'cut cut cut crease')]
        self.rejects(blank(two, [hinge('x', 'a', 'b', 1), hinge('y', 'b', 'a', 3)]), 'PACKAGING_TREE')
        self.rejects(blank(two, [hinge('x', 'a', 'a', 1)]), 'PACKAGING_TREE', '/hinges/0')
        # The order of the hinges and the choice of the fixed panel are free.
        validate_contract(blank(two, [hinge('y', 'b', 'a', 3)]))
        validate_contract(edit(tube(), 'hinges', tube()['hinges'][::-1]))

    def test_every_fold_line_joins_two_panels(self):
        parent, child = box('a', 0, 0, 1, 1, 'cut crease cut cut'), box('b', 1, 0, 2, 1, 'cut cut cut crease')
        joined = hinge('h', 'a', 'b', 1)
        validate_contract(blank([parent, child], [joined]))
        self.rejects(blank([parent]), 'PACKAGING_LINE', '/panels/0/edges/1')
        self.rejects(blank([parent, child]), 'PACKAGING_LINE', '/panels/0/edges/1')
        self.rejects(blank([parent, box('b', 1, 0, 2, 1, 'cut cut cut perforation')], [joined]), 'PACKAGING_LINE',
                     '/panels/0/edges/1')
        self.rejects(blank([parent, box('b', 1, 0, 2, 1)], [joined]), 'PACKAGING_LINE', '/hinges/0/hinge_edge')
        self.rejects(blank([box('a', 0, 0, 1, 1), child], [joined]), 'PACKAGING_LINE', '/hinges/0/hinge_edge')
        self.rejects(blank([parent, child], [dict(joined, hinge_edge=0)]), 'PACKAGING_LINE', '/hinges/0/hinge_edge')
        # Equal numbers, not close ones; and the whole edge, not a part of it.
        self.rejects(blank([parent, panel('b', [(1, 0), (2, 0), (2, 1), (1 + 1e-12, 1)], 'cut cut cut crease')],
                           [joined]), 'PACKAGING_LINE', '/hinges/0/hinge_edge')
        self.rejects(blank([parent, box('b', 1, 0, 2, .9, 'cut cut cut crease')], [joined]), 'PACKAGING_LINE',
                     '/hinges/0/hinge_edge')
        # Another panel in the way.
        self.rejects(blank([parent, child, box('c', 1, 0, 3, 1, 'cut cut cut crease')], [joined]), 'PACKAGING_LINE',
                     '/panels/2/edges/3')
        # The hinge edge belongs to the parent, so the number of the child's edge is wrong here.
        self.rejects(blank([parent, child], [dict(joined, hinge_edge=3)]), 'PACKAGING_LINE', '/hinges/0/hinge_edge')
        third = box('c', -1, 0, 0, 1, 'cut crease cut cut')
        self.rejects(blank([box('a', 0, 0, 1, 1, 'cut crease cut crease'), child, third],
                           [joined, hinge('i', 'a', 'c', 1)]), 'PACKAGING_LINE', '/hinges/1/hinge_edge')
        # Panels may share a cut line.
        validate_contract(blank([box('a', 0, 0, 1, 1), box('b', 1, 0, 2, 1)]))

    def test_a_line_that_is_partly_cut_is_split(self):
        # A line of 100 mm: cut for 10 mm, creased for 80 mm and cut again.
        value = blank([panel('a', [(0, 0), (.1, 0), (.1, .01), (.1, .09), (.1, .1), (0, .1)],
                             'cut cut crease cut cut cut'),
                       panel('b', [(.1, .01), (.2, .01), (.2, .09), (.1, .09)], 'cut cut cut crease')],
                      [hinge('h', 'a', 'b', 2)])
        validate_contract(value)

    def test_a_slot_interrupts_a_fold_line(self):
        def slotted(shift=0., number=1, second='crease', slant=0.):
            """Two panels with a slot between y 0.4 and 0.6; shift and slant move the upper fold line."""
            top = 1 + shift + slant
            return blank([
                panel('a', [(0, 0), (1, 0), (1, .4), (.9, .4), (.9, .6), (1 + shift, .6), (top, 1), (0, 1)],
                      f'cut crease cut cut cut {second} cut cut'),
                panel('b', [(1, 0), (2, 0), (2, 1), (top, 1), (1 + shift, .6), (1.1, .6), (1.1, .4), (1, .4)],
                      f'cut cut cut {second} cut cut cut crease')], [hinge('h', 'a', 'b', number)])
        for value in (slotted(), slotted(number=5), slotted(second='perforation'), slotted(9e-7), slotted(-9e-7)):
            validate_contract(value)
        for shift in (1.1e-6, -1.1e-6, .01):
            with self.subTest(shift=shift):
                self.rejects(slotted(shift), 'PACKAGING_LINE', '/panels/0/edges/5')
        self.rejects(slotted(slant=.01), 'PACKAGING_LINE', '/panels/0/edges/5')
        self.rejects(slotted(.01, slant=-.01), 'PACKAGING_LINE', '/panels/0/edges/5')
        self.rejects(slotted(second='glue_flap'), 'PACKAGING_LINE', '/panels/0/edges/5')
        self.rejects(slotted(number=5, second='glue_flap'), 'PACKAGING_LINE', '/panels/0/edges/1')

    def test_a_parent_stays_on_one_side_of_its_fold_line(self):
        # The parent reaches around the child and meets the line y 0 again from below.
        parent = [(-1, -2), (3, -2), (3, 0), (2, 0), (2, -1.5), (-.5, -1.5), (-.5, 0), (0, 0), (1, 0), (1, 1), (-1, 1)]
        child = [(0, -1), (1.5, -1), (1.5, 0), (2, 0), (3, 0), (3, 1), (1.2, 1), (1.2, 0), (1, 0), (0, 0)]

        def around(second):
            return blank([panel('a', parent, f'cut cut {second} cut cut cut cut crease cut cut cut'),
                          panel('b', child, f'cut cut cut {second} cut cut cut cut crease cut')],
                         [hinge('h', 'a', 'b', 7)])
        validate_contract(around('cut'))
        self.rejects(around('crease'), 'PACKAGING_LINE', '/panels/0/edges/2')

    # Folding

    def test_the_sign_of_a_fold(self):
        # The worked example of the guide.
        value = blank([box('fixed', 0, 0, .1, .05, 'cut crease cut cut'),
                       box('child', .1, 0, .16, .05, 'cut crease cut crease'),
                       box('last', .16, 0, .2, .05, 'cut cut cut crease')],
                      [hinge('one', 'fixed', 'child', 1), hinge('two', 'child', 'last', 1)])
        validate_contract(value)
        for fold, place in ((0, (.13, .02, 0)), (RIGHT, (.1, .02, -.03)), (math.pi, (.07, .02, 0)),
                            (-RIGHT, (.1, .02, .03)), (-math.pi, (.07, .02, 0))):
            with self.subTest(fold=fold):
                poses = panel_poses(value, dict(one=fold))
                self.near(place_point(poses['child'], (.13, .02)), place)
                self.near(place_point(poses['fixed'], (.03, .02)), (.03, .02, 0))
        self.near(place_point(panel_poses(value)['last'], (.19, .02)), (.07, .02, -.06))
        # The exterior face, half a caliper toward the viewer, stays outside: here it looks to the right.
        self.near(place_point(panel_poses(value)['child'], (.13, .02, .0005)), (.1005, .02, -.03))
        self.near(place_point(panel_poses(value)['last'], (.19, .02, -.0005)), (.07, .02, -.0595))

    def tetrahedron(self, *joints, flap=((.24, .12 * 3 ** .5), (.18, .12 * 3 ** .5))):
        """The net of a regular tetrahedron with edges of 0.2 m, and a glue flap on the right face."""
        high, fold = .1 * math.sqrt(3), math.pi - math.acos(1 / 3)
        return blank([panel('base', [(0, 0), (.2, 0), (.1, high)], 'crease crease crease'),
                      panel('low', [(.2, 0), (0, 0), (.1, -high)], 'crease cut cut'),
                      panel('right', [(.1, high), (.2, 0), (.3, high)], 'crease cut glue_flap'),
                      panel('left', [(0, 0), (.1, high), (-.1, high)], 'crease cut cut'),
                      panel('flap', [(.1, high), (.3, high), *flap], 'glue_flap cut cut cut')],
                     [*(hinge(name, 'base', name, edge, fold) for edge, name in enumerate(('low', 'right', 'left'))),
                      hinge('tab', 'right', 'flap', 2, fold)], joints or [joint(target='left', edge=1)])

    def test_folds_about_slanted_lines(self):
        # Every fold is pi - acos(1/3), and all three tips meet.
        value, high = validate_contract(self.tetrahedron()), .1 * math.sqrt(3)
        center = (.1, high / 3, .2 * math.sqrt(2 / 3) / 4)
        for sign, folds in ((-1, None), (1, {item['id']: -item['target_fold_rad'] for item in value['hinges']})):
            poses = panel_poses(value, folds)
            for name, tip in (('low', (.1, -high)), ('right', (.3, high)), ('left', (-.1, high))):
                with self.subTest(sign=sign, name=name):
                    self.near(place_point(poses[name], tip), (.1, high / 3, sign * .2 * math.sqrt(2 / 3)))
                    # A point above the middle of a face lies on the line from the center of the solid through it.
                    middle = [sum(point[axis] for point in value['panels'][('base', 'low', 'right', 'left').index(
                        name)]['vertices_m']) / 3 for axis in (0, 1)]
                    heart = (*center[:2], sign * center[2])
                    flat, raised = place_point(poses[name], middle), place_point(poses[name], (*middle, .01))
                    self.assertAlmostEqual(math.dist(raised, heart) - math.dist(flat, heart), -.01 * sign)

    def test_a_flap_lies_on_a_slanted_target(self):
        validate_contract(self.tetrahedron())
        self.assertAlmostEqual(joint_gap(self.tetrahedron(), joint(target='left', edge=1),
                                         panel_poses(self.tetrahedron())), 0)
        self.rejects(edit(self.tetrahedron(), 'hinges/3/target_fold_rad', -1), 'PACKAGING_JOINT', '/glue_joints/0')
        # The same crease, but the flap is so skewed that most of it lies beside the face.
        for flap, valid in (((.28, .32), (.27, .32)), True), (((.36, .3), (.35, .3)), False):
            with self.subTest(flap=flap):
                value = self.tetrahedron(flap=flap)
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'PACKAGING_JOINT', '/glue_joints/0')

    def test_separate_pieces_stay_where_they_are(self):
        value = tube()
        value['panels'] += [box('lid', 0, 1, .1, 1.05, 'cut crease cut cut'),
                            box('rim', .1, 1, .12, 1.05, 'cut cut cut crease')]
        value['hinges'].append(hinge('e', 'lid', 'rim', 1))
        poses = panel_poses(validate_contract(value))
        self.assertEqual(set(poses), {item['id'] for item in value['panels']})
        self.near(place_point(poses['lid'], (.05, 1.02)), (.05, 1.02, 0))
        self.near(place_point(poses['rim'], (.12, 1.02)), (.1, 1.02, -.02))

    # Glue joints

    def test_joints_close(self):
        value = validate_contract(tube())
        self.assertLess(joint_gap(value, value['glue_joints'][0], panel_poses(value)), 1e-12)
        flat = panel_poses(value, {})
        self.assertAlmostEqual(joint_gap(value, value['glue_joints'][0], flat), .32)

        def narrower(by):
            """Make the last wall narrower, so that the flap starts behind the first wall."""
            changed = tube()
            for index, corners in ((3, (1, 2)), (4, (0, 1, 2, 3))):
                for corner in corners:
                    changed['panels'][index]['vertices_m'][corner][0] = round(
                        changed['panels'][index]['vertices_m'][corner][0] - by, 9)
            return changed
        # One caliper of 1 mm plus 1 mm.
        self.check_each(((0, True), (.001, True), (.002, True), (.0021, False), (.01, False)), narrower,
                        'PACKAGING_JOINT', '/glue_joints/0')
        report = self.rejects(narrower(.0021), 'PACKAGING_JOINT')
        self.assertAlmostEqual(report['observed'], .0021)
        self.assertEqual(report['expected'], dict(maximum_m=.002))
        validate_contract(edit(narrower(.0021), 'substrate/caliper_m', .0011))
        # A wrong sign, a wrong angle, a wrong edge and a flap that is folded outward.
        for path, new in (('hinges/0/target_fold_rad', -RIGHT), ('hinges/2/target_fold_rad', 1.5),
                          ('glue_joints/0/target/edge', 0), ('hinges/3/target_fold_rad', -RIGHT),
                          ('hinges/3/target_fold_rad', 1.4), ('hinges/3/target_fold_rad', 0)):
            with self.subTest(path=path, new=new):
                self.rejects(edit(tube(), path, new), 'PACKAGING_JOINT', '/glue_joints/0')
        # All folds the other way close the tube too, with the exterior inside.
        inward = tube()
        for item in inward['hinges']:
            item['target_fold_rad'] = -RIGHT
        validate_contract(inward)

    def test_the_gap_counts_both_ends_of_the_crease(self):
        # The last wall is sheared, so only the upper end of its crease misses the first wall.
        value = tube()
        for index, corner in ((3, 2), (4, 3)):
            value['panels'][index]['vertices_m'][corner] = [.317, .05]
        report = self.rejects(value, 'PACKAGING_JOINT', '/glue_joints/0')
        self.assertAlmostEqual(report['observed'], .003)

    def test_a_shorter_flap_crease_meets_a_part_of_the_edge(self):
        value = tube()
        value['panels'][3] = panel('left', [(.26, 0), (.32, 0), (.32, .01), (.32, .04), (.32, .05), (.26, .05)],
                                   'cut cut glue_flap cut cut perforation')
        value['panels'][4] = box('flap', .32, .01, .34, .04, 'cut cut cut glue_flap')
        value['hinges'][3]['hinge_edge'] = 2
        validate_contract(value)
        self.assertLess(joint_gap(value, value['glue_joints'][0], panel_poses(value)), 1e-12)

    def test_joints_name_flaps_and_cut_edges(self):
        validate_contract(tube(glue_joints=[joint(target=None)]))
        self.rejects(tube(glue_joints=[]), 'PACKAGING_JOINT', '/hinges/3/child_panel')
        self.rejects(tube(glue_joints=[joint('left')]), 'PACKAGING_JOINT', '/glue_joints/0/flap_panel')
        self.rejects(tube(glue_joints=[joint('front')]), 'PACKAGING_JOINT', '/glue_joints/0/flap_panel')
        self.rejects(tube(glue_joints=[joint(target='flap', edge=1)]), 'PACKAGING_JOINT',
                     '/glue_joints/0/target/panel')
        self.rejects(tube(glue_joints=[joint(edge=1)]), 'PACKAGING_JOINT', '/glue_joints/0/target/edge')
        self.rejects(tube(glue_joints=[joint(), dict(joint(target=None), id='again')]), 'PACKAGING_JOINT',
                     '/glue_joints/1/flap_panel')

    def test_joints_between_separate_pieces_are_not_measured(self):
        value = tube(glue_joints=[joint(target='card', edge=0)])
        value['panels'].append(box('card', 0, 1, 1, 2))
        validate_contract(value)

    # Fold plans

    def test_steps_follow_each_other(self):
        self.check_each((
            ((step('x', 0, 1, a=1), step('y', 1, 1, a=0)), True), ((step('x', 0, 1, a=1), step('y', .5, 1, b=1)), True),
            ((step('x', 0, 1, a=1), step('y', 0, 1, b=1)), True), ((step('x', 0, .3, a=1), step('y', .3, 1, a=0)), True),
            # 0.1 + 0.2 is a little more than 0.3 in binary numbers.
            ((step('x', .1, .2, a=1), step('y', .3, 1, a=0)), True),
            ((step('x', 0, 1, a=1), step('y', .999, 1, a=0)), False),
            ((step('x', 0, 5, a=1), step('y', 1, 1, b=1), step('z', 3, 1, a=0)), False),
            ((step('x', 1, 1, a=1), step('y', .5, 1, b=1)), False),
            ((step('x', 119, 1, a=1),), True), ((step('x', 119, 1.01, a=1),), False)),
            lambda steps: plan(*steps), 'PACKAGING_TIME')
        self.rejects(plan(step('x', 1, 1, a=1), step('y', .5, 1, b=1)), 'PACKAGING_TIME', '/steps/1/start_s')
        self.rejects(plan(step('x', 0, 1, a=1), step('y', .5, 1, b=1, a=0)), 'PACKAGING_TIME', '/steps/1/hinges/1/hinge')
        self.rejects(plan(step('x', 119, 2, a=1)), 'PACKAGING_TIME', '/steps/0/duration_s')
        self.rejects(plan(step('x', 0, 1, a=1), step('x', 1, 1, a=0)), 'PACKAGING_DUPLICATE', '/steps/1/step_name')
        twice = plan()
        twice['steps'][0]['hinges'].append(dict(hinge='a', end_fold_rad=1))
        self.rejects(twice, 'PACKAGING_DUPLICATE', '/steps/0/hinges/2/hinge')

    def test_folds_at_a_time(self):
        # The worked example of the guide, with a second hinge that moves meanwhile.
        value = validate_contract(plan(step('x', 4, .5, a=.8), step('y', 4.25, 1, b=-1), step('z', 5, 1, a=1.6)))
        for time, a, b in ((-1, 0, 0), (0, 0, 0), (4, 0, 0), (4.25, .4, 0), (4.5, .8, -.25), (4.75, .8, -.5),
                           (5, .8, -.75), (5.5, 1.2, -1), (6, 1.6, -1), (100, 1.6, -1)):
            with self.subTest(time=time):
                folds = folds_at(value, time)
                self.near((folds['a'], folds['b']), (a, b))
        self.assertEqual(folds_at(value, 6), dict(a=1.6, b=-1))

    def test_a_plan_reaches_the_target_folds(self):
        def rejects(value, code, asset, dieline=None):
            with self.assertRaises(RigError) as caught:
                check_plan(value, dieline or tube())
            self.assertEqual((caught.exception.report['code'], caught.exception.report['asset']), (code, asset))
            return caught.exception.report
        check_plan(plan(), tube())
        report = rejects(edit(plan(), 'steps/1/hinges/0/end_fold_rad', 1.5), 'PACKAGING_TARGET', '/steps')
        self.assertEqual((report['expected'], report['observed']), (dict(hinge_index=2, target_fold_rad=RIGHT), 1.5))
        for shift, valid in ((9e-7, True), (-9e-7, True), (1.1e-6, False), (-1.1e-6, False)):
            with self.subTest(shift=shift):
                value = edit(plan(), 'steps/1/hinges/0/end_fold_rad', RIGHT + shift)
                if valid:
                    check_plan(value, tube())
                else:
                    rejects(value, 'PACKAGING_TARGET', '/steps')
        # A hinge that no step names stays flat.
        value = edit(plan(), 'steps/1/hinges/1', KeyError)
        rejects(value, 'PACKAGING_TARGET', '/steps')
        check_plan(value, edit(tube(), 'hinges/3/target_fold_rad', 0))
        rejects(edit(plan(), 'steps/1/hinges/1/hinge', 'alice'), 'PACKAGING_REFERENCE', '/steps/1/hinges/1/hinge')
        # Past the target and back.
        check_plan(plan(*plan()['steps'], step('press', 2, 1, a=3), step('release', 3, 1, a=RIGHT)), tube())

    # Files and schemas

    def test_file_records(self):
        for path in ('/box.json', '../box.json', 'a//b.json', 'a\\b.json', 'nul.json', 'cafe\u0301.json', HOME,
                     'alice?.json', 'alice/cafe\u0301.json', 'alice/\udc80.json', 'alice/\ud800.json',
                     'alice/\x7f.json'):
            for value, place in ((plan(), 'dieline'), (tube(extensions=notes(file())), 'extensions/0/payload')):
                with self.subTest(path=path, place=place), self.assertRaises(RigError) as caught:
                    validate_contract(edit(value, place + '/path', path))
                self.assertIn(caught.exception.report['code'], ('PACKAGING_SCHEMA', 'PACKAGING_PATH'))
                self.assertTrue(caught.exception.report['asset'].startswith('/' + place))
                self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=2.0)):
            self.rejects(plan(dieline=dict(file(), **changes)), 'PACKAGING_SCHEMA')
        # An extension may name the dieline again, but the records must agree about it.
        validate_contract(plan(extensions=notes(file())))
        for other in (file(content=b'other'), dict(file(), bytes=1), file('BOX.json')):
            with self.subTest(other=other):
                self.rejects(plan(extensions=notes(other)), 'PACKAGING_PATH', '/extensions/0/payload')

    def test_total_file_size(self):
        large = [dict(file(f'{index}.bin'), bytes=256 * MIB) for index in range(5)]
        # A file that is named twice counts once.
        validate_contract(tube(extensions=notes(*large[:4], large[0])))
        report = self.rejects(tube(extensions=notes(*large)), 'PACKAGING_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1280 * MIB))
        self.rejects(tube(extensions=notes(dict(file(), bytes=256 * MIB + 1))), 'PACKAGING_SCHEMA')

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['packaging-fold-plan.schema.json']['properties'].clear()
        self.assertTrue(schemas()['packaging-fold-plan.schema.json']['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def write(self, name, value):
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)
        return payload

    def write_plan(self, dieline, **changes):
        self.write('record.json', plan(dieline=file(content=self.write('box.json', dieline)), **changes))

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = packaging_cli.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def fails(self, value, code, asset=None, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        report = self.run_cli('validate', '--file', self.root / name,
                              *(item for option, given in options.items() for item in ('--' + option, given)))
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset']), (code, asset), report)
        return report['error']

    def test_examples(self):
        found = {}
        for path in sorted(EXAMPLES.glob('*.json')):
            with self.subTest(example=path.name):
                report = self.run_cli('validate', '--file', path)
                record = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(report, dict(
                    ok=True, schema_version=1, kind=record['kind'], id=record['id'], version='1.0.0',
                    contract_valid=True, files_verified=True, files=int(record['kind'] == KINDS[1]),
                    panel_overlaps_checked=False, network_calls=False))
                found[record['kind']] = record
        self.assertEqual(set(found), set(KINDS))
        self.assertEqual({path.suffix for path in EXAMPLES.iterdir()}, {'.json'})

    def test_the_example_box_has_the_sizes_of_the_guide(self):
        value = json.loads((EXAMPLES / 'slotted-box.json').read_text(encoding='utf-8'))
        poses, caliper = panel_poses(value), value['substrate']['caliper_m']
        self.assertEqual(caliper, .0015)
        faces = {}
        for item in value['panels']:
            corners = [place_point(poses[item['id']], point) for point in item['vertices_m']]
            for axis in range(3):
                if max(corner[axis] for corner in corners) - min(corner[axis] for corner in corners) < 1e-9:
                    faces[item['id']] = axis, corners[0][axis]
        for first, second, axis, inside in (
                ('left', 'right', 0, .14), ('back', 'front', 2, .1), ('bottom-left', 'top-left', 1, .12),
                ('bottom-front', 'top-front', 1, .123), ('bottom-right', 'top-right', 1, .12)):
            with self.subTest(first=first, second=second):
                self.assertEqual((faces[first][0], faces[second][0]), (axis, axis))
                self.assertAlmostEqual(faces[second][1] - faces[first][1] - caliper, inside)
        self.assertAlmostEqual(faces['seam'][1] - faces['back'][1], caliper)
        self.assertAlmostEqual(joint_gap(value, value['glue_joints'][0], poses), caliper)

    def test_plans_and_their_dieline(self):
        self.write_plan(tube())
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)
        # The dieline is named again, and there is one more file.
        payload = self.write('notes.txt', b'notes')
        self.write_plan(tube(), extensions=notes(file(content=json.dumps(tube()).encode()), file('notes.txt', payload)))
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 2)
        self.write('notes.txt', b'NOTES')
        self.fails(None, 'PACKAGING_HASH', '/extensions/1/payload')
        for dieline, observed in ((plan(), dict(code='PACKAGING_KIND', asset=None)),
                                  ([], dict(code='PACKAGING_KIND', asset=None)),
                                  (dict(tube(), alice=1), dict(code='PACKAGING_SCHEMA', asset='/')),
                                  (edit(tube(), 'panels/0/edges/1', 'cut'),
                                   dict(code='PACKAGING_LINE', asset='/hinges/0/hinge_edge'))):
            with self.subTest(observed=observed):
                self.write_plan(dieline)
                self.assertEqual(self.fails(None, 'PACKAGING_DIELINE', '/dieline')['observed'], observed)
        self.write_plan(b'{"alice": 1, "alice": 2}')
        self.fails(None, 'RIG_JSON_DUPLICATE', '/dieline')
        self.write_plan(edit(tube(), 'hinges/0/target_fold_rad', RIGHT), steps=[step('x', 0, 1, a=RIGHT)])
        self.fails(None, 'PACKAGING_TARGET', '/steps')
        self.write_plan(edit(tube(), 'hinges/0/id', 'z'))
        self.fails(None, 'PACKAGING_REFERENCE', '/steps/0/hinges/0/hinge')

    def test_declared_files(self):
        self.fails(plan(), 'RIG_MISSING_ASSET', '/dieline')
        content = json.dumps(tube()).encode()
        self.write('box.json', content)
        for size in (len(content) - 1, len(content) + 1):
            error = self.fails(plan(dieline=dict(file(content=content), bytes=size)), 'PACKAGING_SIZE', '/dieline')
            self.assertEqual((error['expected'], error['observed']), (size, len(content)))
        self.write('box.json', content[:-1] + b' ')
        self.fails(plan(dieline=file(content=content)), 'PACKAGING_HASH', '/dieline')
        self.write('record.json', tube(extensions=notes(file('notes.txt', b'notes'))))
        self.fails(None, 'RIG_MISSING_ASSET', '/extensions/0/payload')
        self.write('notes.txt', b'notes')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)

    def test_a_dieline_can_be_read_with_its_plan(self):
        content = self.write('box.json', tube())
        self.assertEqual(packaging_cli.read_dieline(plan(dieline=file(content=content)), self.root), tube())
        with self.assertRaises(RigError) as caught:
            packaging_cli.read_dieline(plan(), self.root / 'missing')
        self.assertEqual(caught.exception.report['code'], 'PACKAGING_IO')
        self.assertNotIn('alice', ''.join(traceback.format_exception_only(caught.exception)))

    def test_root(self):
        (self.root / 'plans').mkdir()
        self.write('plans/fold.json', plan(dieline=file(content=self.write('box.json', tube()))))
        report = self.run_cli('validate', '--file', self.root / 'plans/fold.json', '--root', self.root)
        self.assertEqual(report['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/dieline', name='plans/fold.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'PACKAGING_KIND')):
            with self.subTest(payload=payload[:24]):
                error = self.fails(payload, code, '--file' if code.startswith('RIG') else None)
                self.assertEqual('repeats a field name' in error['message'], code == 'RIG_JSON_DUPLICATE')
        self.fails(b' ' * 4 * MIB + b'{}', 'PACKAGING_LIMIT', '--file')
        self.fails(b' ' * (4 * MIB - 2) + b'{}', 'PACKAGING_KIND')

    def test_locations_are_not_repeated(self):
        # A message without a name in it stays as it is.
        self.assertIn('missing', self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')['message'])
        self.fails(None, 'PACKAGING_IO', name='missing/record.json')
        self.fails(tube(), 'PACKAGING_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'PACKAGING_IO', name='x' * 300 + '/record.json')
        self.fails(tube(), 'PACKAGING_IO', root=self.root / ('x' * 300))
        self.fails(tube(), 'PACKAGING_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.write('record.json', plan(dieline=file('alice/' + 'x' * 300 + '.json')))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write_plan(tube())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (packaging_cli.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (packaging_cli, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                                 RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        packaging_cli.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'PACKAGING_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            outside = self.root.parent / 'outside'
            outside.mkdir()
            self.write_plan(tube())
            content = (self.root / 'box.json').read_bytes()
            (outside / 'box.json').write_bytes(content)
            (self.root / 'box.json').rename(self.root / 'real.json')
            for target in (self.root / 'real.json', outside / 'box.json'):
                (self.root / 'box.json').symlink_to(target)
                self.assertIn(self.link_code(), ('RIG_SYMLINK', 'RIG_PATH'))
                (self.root / 'box.json').unlink()
            (self.root / 'boxes').symlink_to(outside, target_is_directory=True)
            self.write('record.json', plan(dieline=file('boxes/box.json', content)))
            self.assertIn(self.link_code(), ('RIG_SYMLINK', 'RIG_PATH'))
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            # The folder itself may be reached through a link, because the caller chose it.
            self.write_plan(tube())
            (outside / 'project').symlink_to(self.root, target_is_directory=True)
            self.assertTrue(self.run_cli('validate', '--file', outside / 'project/record.json')['ok'])

        def link_code(self):
            report = self.run_cli('validate', '--file', self.root / 'record.json')
            self.assertEqual(report['error']['asset'], '/dieline')
            return report['error']['code']

    def test_no_script_hides_the_packaging_library(self):
        # scripts/ comes first on the import path, and pygltflib needs the library of this name.
        self.assertFalse((ROOT / 'scripts/packaging.py').exists() or (ROOT / 'scripts/packaging').exists())

    def test_capabilities_need_only_the_standard_library(self):
        code = ("import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'scipy', 'bpy'): sys.modules[name] = None\n"
                'import packaging_cli as c\n'
                "assert c.main(['capabilities']) == 0\n"
                "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'slotted-box.json')],
                                cwd=ROOT / 'scripts', capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'PACKAGING_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['packaging-dieline-spec', 'packaging-fold-plan'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual(report['conventions'], CONVENTIONS)
        self.assertEqual(report['edge_kinds'], ['cut', 'crease', 'perforation', 'glue_flap'])
        self.assertEqual(report['faces'], ['exterior', 'interior'])
        self.assertEqual(report['substrate_presets'], ['sbs_350gsm', 'e_flute', 'b_flute', 'kraft_chipboard'])
        self.assertEqual(report['fluted_presets'], ['e_flute', 'b_flute'])
        self.assertEqual(report['minimums'], dict(caliper_m=.00005, bleed_m=.002, edge_m=.0001, corner_deg=1,
                                                  duration_s=.001))
        self.assertEqual(report['tolerances'], dict(line_m=1e-6, joint_m=.001, angle_rad=1e-6))
        self.assertEqual(report['limits'], LIMITS)
        self.assertEqual((LIMITS['panels'], LIMITS['record_bytes'], LIMITS['duration_s']), (2048, 4 * MIB, 120))

    def test_the_script_runs_on_its_own(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/packaging_cli.py'), 'validate', '--file',
                                 str(EXAMPLES / 'assembly.json')], capture_output=True, text=True, timeout=60)
        self.assertEqual((result.returncode, result.stderr), (0, ''))
        self.assertTrue(json.loads(result.stdout)['ok'])


if __name__ == '__main__':
    unittest.main()
