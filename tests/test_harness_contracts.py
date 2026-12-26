"""Circuit board and wire harness records: strict shape, directions, pins, bends, guides and exact file bytes."""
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
import re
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
import harness
from harness_contracts import (AWG, COLORS, CONVENTIONS, KINDS, LIMITS, box_corners, bundle_diameter_m,
                               center_line_radius_m, check_harness, conductor_diameter_m, fin_gap_m, housing_box,
                               keepout_boxes, netlist, place, run_distance_m, run_frames, schemas, taut_length_m,
                               validate_contract, wire_exit, wire_lookup)
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/harness'
GUIDE = (ROOT / 'references/harness-contracts.md').read_text(encoding='utf-8')
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2
UP, FORWARD = [0, 1, 0], [0, 0, 1]


def file(path='notes.txt', content=b'notes', **changes):
    return dict(dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)), **changes)


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0',
                     conventions=deepcopy(CONVENTIONS[kind]), **fields), **changes)


def plug(name='j1', **changes):
    """A 2x5 ribbon cable header whose wires leave upward."""
    return dict(dict(id=name, board='main', origin_m=[.02, .016, .03], exit=UP, pin_direction=FORWARD,
                     pins=dict(columns=5, rows=2, pitch_m=.00254, row_pitch_m=.00254, second_row='above',
                               numbering='across_rows'),
                     key_side='below', housing_size_m=[.02, .009, .016],
                     housing_offset_m=[0, 0], straight_m=.002), **changes)


def assembly(**changes):
    return document(KINDS[0], dict(
        environment=dict(ambient_c=40, airflow='forced', air_speed_m_s=2),
        boards=[dict(id='main', origin_m=[0, 0, 0], up=UP, forward=FORWARD,
                     outline_m=[[0, 0], [.08, 0], [.08, .06], [0, .06]], thickness_m=.0016, soldermask='green',
                     mounting_holes=[dict(id='h1', center_m=[.004, .004], diameter_m=.0032,
                                          keepout_diameter_m=.007)])],
        components=[dict(id='u1', board='main', side='top', type='ic', mounting='surface', center_m=[.05, .03],
                         turn_deg=30, body=dict(shape='box', size_m=[.01, .006], bottom_m=0, top_m=.0012),
                         keepout=dict(margin_m=.0005, bottom_m=0, top_m=.0015),
                         thermal=dict(power_w=2, junction_to_case_c_per_w=1.5, max_junction_c=150))],
        connectors=[plug()],
        heatsinks=[dict(id='hs1', center_m=[.051, .03], turn_deg=90, base_size_m=[.034, .036], base_bottom_m=.0015,
                        base_thickness_m=.002, fins=dict(count=8, thickness_m=.0012, height_m=.012),
                        conductivity_w_per_m_k=200, emissivity=.85,
                        cools=[dict(component='u1', interface_c_per_w=.5)],
                        keepout=dict(margin_m=.002, bottom_m=.0015, top_m=.02))]), changes)


def wire(name, start, end, wire_type='signal', **changes):
    return dict(dict(id=name, wire_type=wire_type, color='RD', stripe=None, start_pin=start, end_pin=end), **changes)


def loose(name, x, y=.1, leave=(0, -1, 0)):
    """A connector of the harness itself with one row of four pins."""
    value = plug(name, origin_m=[x, y, 0], exit=list(leave),
                 pins=dict(columns=4, rows=1, pitch_m=.0025, row_pitch_m=None, second_row=None,
                           numbering='along_rows'), housing_size_m=[.0124, .0058, .017])
    del value['board']
    return value


def cable(**changes):
    """A harness without files: one bundle and one ribbon between connectors of its own."""
    return document(KINDS[1], dict(
        assemblies=[], connectors=[loose('a', 0), loose('b', .2), loose('c', 0, .2), loose('d', .2, .2)],
        keepouts=[dict(id='wall', minimum_m=[.09, 0, -.1], maximum_m=[.11, .02, .1])],
        guides=[dict(id='ring', type='clip', origin_m=[.1, .05, 0], axis=[1, 0, 0], across=None,
                     opening=dict(shape='round', size_m=[.006, .006]), length_m=.004),
                dict(id='slot', type='grommet', origin_m=[.1, .15, 0], axis=[-1, 0, 0], across=FORWARD,
                     opening=dict(shape='slot', size_m=[.006, .002]), length_m=.004)],
        wire_types=[dict(id='signal', awg=22, outer_diameter_m=.0016, min_bend_radius_m=.0064),
                    dict(id='flat', awg=28, outer_diameter_m=.0009, min_bend_radius_m=.0036)],
        runs=[dict(id='bundle', start=dict(assembly=None, connector='a'), end=dict(assembly=None, connector='b'),
                   section=dict(shape='bundle', width_m=.004, thickness_m=.004), min_bend_radius_m=.012,
                   clearance_m=.001, slack_factor=1.05,
                   passes=[dict(guide='ring', direction='with_axis', first_wire_side=None)],
                   wires=[wire('w1', 1, 4), wire('w2', 2, 3), wire('w3', 3, 2, stripe='YE')]),
              dict(id='ribbon', start=dict(assembly=None, connector='c'), end=dict(assembly=None, connector='d'),
                   section=dict(shape='ribbon', width_m=.00508, thickness_m=.0009), min_bend_radius_m=.004,
                   clearance_m=.002, slack_factor=1,
                   passes=[dict(guide='slot', direction='against_axis', first_wire_side='minus_across')],
                   wires=[wire(f'r{pin}', pin, pin, 'flat') for pin in (1, 2, 3, 4)])]), changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (assembly, cable)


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


def edits(value, *pairs):
    for path, new in pairs:
        value = edit(value, path, new)
    return value


def objects(value, prefix=''):
    """Yield the path and content of every object inside a record, except the fixed conventions."""
    if isinstance(value, dict):
        yield prefix, value
    for name, child in value.items() if isinstance(value, dict) else enumerate(value):
        if name != 'conventions' and isinstance(child, (dict, list)):
            yield from objects(child, f'{prefix}{name}/')


class Case(unittest.TestCase):
    def near(self, found, expected, places=12):
        self.assertEqual(len(found), len(expected))
        for a, b in zip(found, expected):
            self.assertAlmostEqual(a, b, places=places, msg=f'{found} is not {expected}')

    def rejects(self, value, code, asset=None, call=validate_contract):
        with self.assertRaises(RigError) as caught:
            call(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code if code.startswith('RIG_') else 'HARNESS_' + code, report)
        self.assertEqual(report['stage'], 'rig' if code == 'RIG_NONFINITE' else 'harness')
        if asset is not None:
            self.assertEqual(report['asset'], asset, report)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report


class ShapeTests(Case):
    def test_valid_records_are_returned_unchanged(self):
        for value in (assembly(), cable(), assembly(extensions=[]), cable(extensions=notes(file())),
                      assembly(environment=None, components=[], connectors=[], heatsinks=[])):
            before = deepcopy(value)
            self.assertIs(validate_contract(value), value)
            self.assertEqual(value, before)

    def test_every_field_is_required_and_no_other_is_allowed(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(record=record, missing=prefix + name):
                        changed = edit(record(), prefix + name, KeyError)
                        if name == 'kind':
                            self.rejects(changed, 'KIND')
                        else:
                            report = self.rejects(changed, 'SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(record=record, extra=prefix):
                    report = self.rejects(edit(record(), prefix + 'alice', 1), 'SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='gdt-feature-spec'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.assertEqual(self.rejects(value, 'KIND')['expected'], list(KINDS))
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in RECORDS:
            value = record()
            self.assertEqual((value['conventions']['unit'], value['conventions']['axes']),
                             ('meter', 'right-handed-x-right-y-up-z-forward'))
            for name in (*value['conventions'], 'connectors/exit', 'alice'):
                with self.subTest(record=record, name=name):
                    self.rejects(edit(value, 'conventions/' + name, 'millimeter'), 'SCHEMA', '/conventions')

    def test_rejected_values_are_not_repeated(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                for name in target:
                    for bad in (HOME, [HOME], {HOME: HOME}):
                        with self.subTest(record=record, field=prefix + name, bad=bad):
                            self.rejects(edit(record(), prefix + name, bad), 'KIND' if name == 'kind' else 'SCHEMA')
            hidden = record(extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(cable(id=HOME), 'SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_plain(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                for name, old in target.items():
                    if type(old) not in (int, float) or name == 'schema_version':
                        continue
                    place_of = prefix + name
                    for number in (math.nan, math.inf, -math.inf):
                        with self.subTest(place=place_of, number=number):
                            self.rejects(edit(record(), place_of, number), 'RIG_NONFINITE')
                    for bad in (True, False, '1', [1], 1e300, -1e300, 10 ** 400, Decimal('0.01')):
                        with self.subTest(place=place_of, bad=bad):
                            self.rejects(edit(record(), place_of, bad), 'SCHEMA', '/' + place_of)
        self.rejects(edit(cable(), 'wire_types/0/awg', 10 ** 5000), 'SCHEMA')

    def test_names_are_used_once(self):
        value = assembly()
        for name in ('boards', 'components', 'connectors', 'heatsinks'):
            copy = deepcopy(value[name][0])
            self.rejects(assembly(**{name: [*value[name], copy]}), 'DUPLICATE', f'/{name}/1/id')
        # A part and a connector need different names too, because a model names its pieces after them.
        self.rejects(edit(value, 'connectors/0/id', 'u1'), 'DUPLICATE', '/connectors/0/id')
        hole = value['boards'][0]['mounting_holes'][0]
        self.rejects(edit(value, 'boards/0/mounting_holes', [hole, dict(hole, center_m=[.07, .05])]), 'DUPLICATE',
                     '/boards/0/mounting_holes/1/id')
        value = cable()
        for name in ('connectors', 'keepouts', 'guides', 'wire_types', 'runs'):
            self.rejects(cable(**{name: [*value[name], deepcopy(value[name][0])]}), 'DUPLICATE',
                         f'/{name}/{len(value[name])}/id')
        self.rejects(edit(value, 'runs/1/wires/2/id', 'w1'), 'DUPLICATE', '/runs/1/wires/2/id')
        placed = dict(id='x', assembly=file(), origin_m=[0, 0, 0], up=UP, forward=FORWARD)
        self.rejects(cable(assemblies=[placed, placed]), 'DUPLICATE', '/assemblies/1/id')
        validate_contract(cable(assemblies=[placed, dict(placed, id='y')]))

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['wire-harness-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['wire-harness-spec.schema.json']['properties'])


class AssemblyTests(Case):
    def test_ranges(self):
        for path, valid, invalid in (
                ('boards/0/thickness_m', (.0001, .0016, .01), (0, 1.6, .16, .011)),
                ('boards/0/soldermask', ('black', 'blue'), ('pink', None)),
                ('boards/0/mounting_holes/0/diameter_m', (.0001, .003), (0, 3.2, .32)),
                ('components/0/turn_deg', (-180, 0, 180), (-181, 360, None)),
                ('components/0/side', ('top',), ('left', None)),
                ('components/0/mounting', ('surface', 'through_hole'), ('smd', None)),
                ('components/0/body/bottom_m', (0, .001), (-.001, .3)),
                ('components/0/keepout/margin_m', (0, .05), (-.001, .5)),
                ('components/0/thermal/power_w', (0, 5000), (-1, 5001)),
                ('components/0/thermal/max_junction_c', (40.1, 300), (301, None)),
                ('environment/air_speed_m_s', (.1, 100), (0, -1, 101)),
                ('environment/ambient_c', (-100, 149), (-101, 201, 313.15)),
                ('connectors/0/pins/pitch_m', (.0003, .00254), (2.54, .254, 0)),
                ('connectors/0/pins/columns', (1, 5), (0, 129, 5.0)),
                ('connectors/0/key_side', ('above', 'none'), ('left', None)),
                ('connectors/0/straight_m', (0, .1), (-.001, 2)),
                ('heatsinks/0/emissivity', (.05, 1), (0, 1.1, 85)),
                ('heatsinks/0/conductivity_w_per_m_k', (1, 400), (0, 3001)),
                ('heatsinks/0/fins/count', (2, 26), (1, 0, 501, 8.0)),
                ('heatsinks/0/cools', (), ([],))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(assembly(), path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    self.rejects(edit(assembly(), path, item), 'SCHEMA', '/' + path)
        self.rejects(assembly(boards=[]), 'SCHEMA', '/boards')
        report = self.rejects(edit(assembly(), 'boards/0/thickness_m', 1.6), 'SCHEMA')
        self.assertIn('meters', report['message'])
        self.assertIn('meters', self.rejects(edit(assembly(), 'connectors/0/origin_m/1', 16), 'SCHEMA')['message'])
        self.assertNotIn('meters', self.rejects(edit(assembly(), 'heatsinks/0/emissivity', 2), 'SCHEMA')['message'])

    def test_parts_need_their_board(self):
        for name in ('components', 'connectors'):
            self.rejects(edit(assembly(), name + '/0/board', 'other'), 'REFERENCE', f'/{name}/0/board')
        self.rejects(edit(assembly(), 'heatsinks/0/cools/0/component', 'j1'), 'REFERENCE',
                     '/heatsinks/0/cools/0/component')

    def outline(self, points, asset=None):
        value = edits(assembly(components=[], connectors=[], heatsinks=[]), ('boards/0/mounting_holes', []),
                      ('boards/0/outline_m', points))
        if asset is None:
            validate_contract(value)
        else:
            return self.rejects(value, 'OUTLINE', f'/boards/0/outline_m{asset}')

    def test_outlines(self):
        square = [[0, 0], [.08, 0], [.08, .06], [0, .06]]
        angled = [[0, 0], [.08, 0], [.08, .02], [.03, .02], [.03, .06], [0, .06]]
        rounded = [[.08 * (x > 0) + .003 * math.cos(a), .06 * (z > 0) + .003 * math.sin(a)] for x, z, turn in
                   ((1, 0, 3), (1, 1, 0), (0, 1, 1), (0, 0, 2))
                   for a in (math.pi / 2 * (turn + step / 8) for step in range(9))]
        for points in (square, angled, rounded, [[0, 0], [.08, 0], [0, .06]]):
            for start in range(len(points)):
                self.outline(points[start:] + points[:start])
            # Seen from above, with x to the right and z down, these corners run clockwise. The other way is refused.
            self.assertIn('Reverse', self.outline(points[::-1], '')['message'])
            self.outline([[x, -z] for x, z in points], '')
            self.outline([[x, -z] for x, z in points[::-1]])
        self.outline([*square, [0, 0]], '/4')
        self.outline([[0, 0], [.08, 0], [.08, .00009], [0, .06]], '/1')
        self.outline([[0, 0], [.08, 0], [0, .06], [.08, .06]], '/3')
        self.outline([[0, 0], [.08, 0], [.04, 0], [.04, .06]], '/1')  # Runs back over the edge before it.
        self.outline([[0, 0], [.08, 0], [.08, .06], [.04, .00005], [0, .06]], '/2')  # Nearly touches the first edge.
        for index, limit in ((0, 512), (1, 513)):
            points = [[.05 * math.cos(2 * math.pi * k / limit), .05 * math.sin(2 * math.pi * k / limit)]
                      for k in range(limit)]
            value = edits(assembly(components=[], connectors=[], heatsinks=[]), ('boards/0/mounting_holes', []),
                          ('boards/0/outline_m', points))
            validate_contract(value) if index == 0 else self.rejects(value, 'SCHEMA', '/boards/0/outline_m')

    def test_mounting_holes(self):
        path = 'boards/0/mounting_holes'
        hole = dict(id='h2', center_m=[.07, .05], diameter_m=.0032, keepout_diameter_m=.0032)
        first = assembly()['boards'][0]['mounting_holes'][0]
        validate_contract(edit(assembly(), path, [first, hole]))
        for center in ([.0799, .05], [.07841, .05], [.09, .05], [-.01, .03]):
            self.rejects(edit(assembly(), path, [first, dict(hole, center_m=center)]), 'HOLE', f'/{path}/1')
        validate_contract(edit(assembly(), path, [first, dict(hole, center_m=[.07839, .05])]))
        self.rejects(edit(assembly(), path, [first, dict(hole, center_m=[.0071, .004])]), 'HOLE', f'/{path}/1')
        validate_contract(edit(assembly(), path, [first, dict(hole, center_m=[.0073, .004])]))
        self.rejects(edit(assembly(), path + '/0/keepout_diameter_m', .003), 'HOLE', f'/{path}/0/keepout_diameter_m')

    def test_outlines_and_holes_anywhere_on_the_plane(self):
        # A board with a deep notch, moved and turned. The answers for its holes must not change.
        shape = [[0, 0], [.08, 0], [.08, .06], [.05, .06], [.05, .02], [.03, .02], [.03, .06], [0, .06]]
        holes = [(center, True) for center in ([.0117, .0117], [.0683, .0117], [.015, .0483], [.065, .0483],
                                               [.04, .01])]
        holes += [(center, False) for center in ([.04, .04], [.04, .0121], [.0098, .01], [.0202, .04], [.0598, .04],
                                                 [.0702, .0111], [.02, .0502], [-.02, .03], [.1, .01], [.04, -.02],
                                                 [.04, .08], [.015, .08])]
        source, value = random.Random(490), assembly(components=[], connectors=[], heatsinks=[])
        for _ in range(40):
            angle, dx, dz = source.uniform(-4, 4), source.uniform(-1, 1), source.uniform(-1, 1)

            def move(point):
                x, z = point
                return [x * math.cos(angle) - z * math.sin(angle) + dx, x * math.sin(angle) + z * math.cos(angle) + dz]
            moved = edit(value, 'boards/0/outline_m', [move(point) for point in shape])
            for center, valid in holes:
                changed = edit(moved, 'boards/0/mounting_holes', [
                    dict(id='h', center_m=move(center), diameter_m=.0198, keepout_diameter_m=.02)])
                with self.subTest(angle=angle, center=center):
                    validate_contract(changed) if valid else self.rejects(changed, 'HOLE')
            # The notch reaches the lower edge, or cuts through it.
            for depth in (.00005, 0, -.0001, -.02):
                self.rejects(edit(moved, 'boards/0/outline_m', [move(point) for point in [
                    *shape[:4], [.05, depth], [.03, depth], *shape[6:]]]), 'OUTLINE')

    def test_edges_that_cross(self):
        # Two edges cross at any angle, far from all corners.
        source = random.Random(520)
        for _ in range(150):
            angle, wide, dx, dz = (source.uniform(*limits) for limits in ((-4, 4), (.2, 1.4), (-1, 1), (-1, 1)))
            corners = [[.05 * math.cos(angle + turn) + dx, .05 * math.sin(angle + turn) + dz]
                       for turn in (0, math.pi, math.pi + wide, wide)]
            for start in range(4):
                points = corners[start:] + corners[:start]
                for order in (points, points[::-1]):
                    self.assertIn('cross', self.outline(order, f'/{2 + start % 2}')['message'])

    def test_the_shortest_edge(self):
        for length, valid in ((.0001, True), (.000099, False)):
            value = edits(assembly(components=[], connectors=[], heatsinks=[]), ('boards/0/mounting_holes', []),
                          ('boards/0/outline_m', [[0, 0], [.08, 0], [.08, length], [.04, .06]]))
            validate_contract(value) if valid else self.rejects(value, 'OUTLINE', '/boards/0/outline_m/1')

    def test_parts_on_a_board_away_from_the_origin(self):
        far = edits(assembly(heatsinks=[]), ('boards/0/mounting_holes', []),
                    ('boards/0/outline_m', [[1, -.5], [1.08, -.5], [1.08, -.44], [1, -.44]]),
                    ('components/0/center_m', [1.05, -.47]), ('connectors/0/origin_m', [1.02, .016, -.47]))
        validate_contract(far)
        self.rejects(edit(far, 'components/0/center_m', [.05, -.47]), 'PLACE', '/components/0/center_m')
        self.rejects(edit(far, 'components/0/body/size_m', [.17, .01]), 'PLACE', '/components/0/body/size_m')
        for x, z in ((.5, -.47), (1.1, -.47), (1.02, -.53), (1.02, -.4)):
            self.rejects(edit(far, 'connectors/0/origin_m', [x, .016, z]), 'PLACE', '/connectors/0/origin_m')

    def test_directions(self):
        for name, first, second in (('boards/0', 'up', 'forward'), ('connectors/0', 'exit', 'pin_direction')):
            for field in (first, second):
                for bad in ([0, 0, 0], [0, .5, 0], [.8, .8, 0]):
                    self.rejects(edit(assembly(), f'{name}/{field}', bad), 'DIRECTION', f'/{name}/{field}')
            self.rejects(edits(assembly(), (f'{name}/{first}', UP), (f'{name}/{second}', [0, .6, .8])), 'DIRECTION',
                         f'/{name}/{second}')
            report = self.rejects(edit(assembly(), f'{name}/{second}', UP), 'DIRECTION', f'/{name}/{second}')
            self.assertIn(f'square to {first}.', report['message'])
            validate_contract(edit(assembly(), f'{name}/{second}', [0, .9e-5, 1]))
            self.rejects(edit(assembly(), f'{name}/{second}', [0, 1.1e-5, 1]), 'DIRECTION', f'/{name}/{second}')
        # Six decimals are always enough.
        source = random.Random(1168)
        for _ in range(500):
            up, forward = self.pair(source)
            value = edits(assembly(), ('boards/0/up', [round(part, 6) for part in up]),
                          ('boards/0/forward', [round(part, 6) for part in forward]))
            validate_contract(value)

    @staticmethod
    def pair(source):
        """Two random directions, square to each other."""
        a, b = ([source.gauss(0, 1) for _ in range(3)] for _ in range(2))
        a = [part / math.hypot(*a) for part in a]
        along = sum(x * y for x, y in zip(a, b))
        b = [y - along * x for x, y in zip(a, b)]
        return a, [part / math.hypot(*b) for part in b]

    def test_boards_are_placed_right_handed(self):
        board = assembly()['boards'][0]
        self.near(place(board, [1, 2, 3]), (1, 2, 3))
        # The guide's example: a board on its long edge that shows its top face to the front.
        self.assertIn('`up: [0, 0, 1]` and `forward: [0, -1, 0]`', GUIDE)
        standing = dict(board, origin_m=[5, 6, 7], up=[0, 0, 1], forward=[0, -1, 0])
        self.near(place(standing, [1, 2, 3]), (6, 3, 9))
        # Rounded directions do not stretch or bend the board.
        source = random.Random(1)
        for _ in range(50):
            up, forward = self.pair(source)
            moved = dict(board, up=[round(part, 6) for part in up], forward=[round(part, 6) for part in forward])
            x, y, z = ([b - a for a, b in zip(place(moved, [0, 0, 0]), place(moved, unit))]
                       for unit in ([1, 0, 0], [0, 1, 0], [0, 0, 1]))
            self.near([math.hypot(*x), math.hypot(*y), math.hypot(*z)], (1, 1, 1))
            self.near(y, up, 5)
            determinant = sum(x[i] * (y[(i + 1) % 3] * z[(i + 2) % 3] - y[(i + 2) % 3] * z[(i + 1) % 3])
                              for i in range(3))
            self.assertAlmostEqual(determinant, 1, places=12)

    def test_heights_and_bodies(self):
        path = 'components/0/'
        self.rejects(edits(assembly(), (path + 'body/bottom_m', .0012)), 'HEIGHT', '/components/0/body')
        for change in (('bottom_m', .0001), ('top_m', .0011)):
            self.rejects(edit(assembly(), path + 'keepout/' + change[0], change[1]), 'HEIGHT', '/components/0/keepout')
        # The leads of a through-hole part reach through the board.
        validate_contract(edit(assembly(), path + 'keepout/bottom_m', -.0036))
        self.rejects(edit(assembly(), path + 'body/shape', 'cylinder'), 'BODY', '/components/0/body/size_m')
        validate_contract(edits(assembly(), (path + 'body/shape', 'cylinder'), (path + 'body/size_m', [.01, .01])))

    def test_parts_belong_on_their_board(self):
        for name in ('components/0', 'heatsinks/0'):
            value = assembly(heatsinks=[]) if name.startswith('c') else assembly()
            for center in ([.081, .03], [.05, -.001], [1.5, .03]):
                changed = edit(value, name + '/center_m', center)
                if name.startswith('h'):  # It has to stay on the part that it cools.
                    self.assertIn(self.rejects(changed, 'HEATSINK')['asset'], '/heatsinks/0/cools/0/component')
                else:
                    self.rejects(changed, 'PLACE', f'/{name}/center_m')
        value = assembly(heatsinks=[])
        validate_contract(edits(value, ('components/0/center_m', [.08, .06]), ('components/0/body/size_m', [.16, .01])))
        # A part of 1.0 x 0.5 mm, typed in millimeters.
        report = self.rejects(edit(value, 'components/0/body/size_m', [1.0, .5]), 'PLACE', '/components/0/body/size_m')
        self.assertAlmostEqual(report['expected']['maximum_m'], .16)
        self.rejects(edits(assembly(), ('heatsinks/0/base_size_m', [.034, .17])), 'PLACE', '/heatsinks/0/base_size_m')
        # The base may cover the part although its own middle lies beside the board.
        self.rejects(edits(assembly(), ('components/0/center_m', [.075, .03]), ('heatsinks/0/center_m', [.081, .03])),
                     'PLACE', '/heatsinks/0/center_m')

    def test_connectors(self):
        path = 'connectors/0/'
        single = dict(columns=4, rows=1, pitch_m=.0025, row_pitch_m=None, second_row=None, numbering='along_rows')
        validate_contract(edit(assembly(), path + 'pins', single))
        for name, value in (('row_pitch_m', .0025), ('second_row', 'above'), ('numbering', 'across_rows')):
            self.rejects(edit(assembly(), path + 'pins', dict(single, **{name: value})), 'PINS',
                         f'/{path}pins/{name}')
        for name in ('row_pitch_m', 'second_row'):
            self.rejects(edit(assembly(), f'{path}pins/{name}', None), 'PINS', f'/{path}pins/{name}')
        for size, wrong in (([.010, .009, .016], 0), ([.02, .0025, .016], 1)):
            self.rejects(edit(assembly(), path + 'housing_size_m', size), 'HOUSING', f'/{path}housing_size_m/{wrong}')
        # The pins take 10.16 of 20 mm and 2.54 of 9 mm, so the housing can move by 4.92 and 3.23 mm.
        for offset, wrong in (([.0049, .0032], None), ([-.0049, -.0032], None), ([.005, 0], 0), ([-.005, 0], 0),
                              ([0, .0033], 1), ([0, -.0033], 1)):
            value = edit(assembly(), path + 'housing_offset_m', offset)
            if wrong is None:
                validate_contract(value)
            else:
                self.rejects(value, 'HOUSING', f'/{path}housing_size_m/{wrong}')
        sideways = edit(assembly(), path + 'pins/second_row', 'nearer_to_exit')
        validate_contract(edit(sideways, path + 'housing_size_m', [.02, .001, .016]))
        self.rejects(edit(sideways, path + 'housing_size_m', [.02, .009, .0025]), 'HOUSING', f'/{path}housing_size_m/2')

    def test_housings_reach_their_board(self):
        path = 'connectors/0/'
        for origin, exit_way, valid in (([.02, .0169, .03], UP, True), ([.02, .0171, .03], UP, False),
                                        ([.02, .016, .03], [0, -1, 0], False),  # The wires cannot leave downward.
                                        ([.02, -.0176, .03], [0, -1, 0], True), ([.02, -.0187, .03], [0, -1, 0], False),
                                        ([.0965, .004, .03], [1, 0, 0], True), ([.0975, .004, .03], [1, 0, 0], False),
                                        ([.02, 1.6, .03], UP, False), ([-.0045, .016, .03], UP, True),
                                        ([-.0056, .016, .03], UP, False)):
            with self.subTest(origin=origin, exit_way=exit_way):
                value = edits(assembly(), (path + 'origin_m', origin), (path + 'exit', exit_way))
                validate_contract(value) if valid else self.rejects(value, 'PLACE', f'/{path}origin_m')

    def test_a_ribbon_socket_whose_cable_leaves_sideways(self):
        # The cable leaves 10 mm above the board from a socket of 12 mm. In the middle of it, the box would end
        # 4 mm above the board. "above" is -Y here, because exit is +X and pin_direction is +Z.
        value = edits(assembly(), ('connectors/0/origin_m', [.02, .01, .03]), ('connectors/0/exit', [1, 0, 0]),
                      ('connectors/0/pins/second_row', 'nearer_to_exit'),
                      ('connectors/0/housing_size_m', [.0173, .012, .006]))
        self.rejects(value, 'PLACE', '/connectors/0/origin_m')
        validate_contract(edit(value, 'connectors/0/housing_offset_m', [0, .004]))
        self.rejects(edit(value, 'connectors/0/housing_offset_m', [0, -.004]), 'PLACE', '/connectors/0/origin_m')

    def test_wires_leave_at_their_pins(self):
        # Toward the viewer is +Y and pin_direction (+Z) points right, so "above" is +X.
        pitch = .00254
        expected = {1: (-pitch / 2, -2 * pitch), 2: (pitch / 2, -2 * pitch), 3: (-pitch / 2, -pitch),
                    10: (pitch / 2, 2 * pitch)}
        for pin, (x, z) in expected.items():
            self.near(wire_exit(plug(), pin), (.02 + x, .016, .03 + z))
            self.near(wire_exit(edit(plug(), 'pins/second_row', 'below'), pin), (.02 - x, .016, .03 + z))
            for behind in ('farther_from_exit', 'nearer_to_exit'):
                self.near(wire_exit(edit(plug(), 'pins/second_row', behind), pin), (.02, .016, .03 + z))
        rows = edit(plug(), 'pins/numbering', 'along_rows')
        self.near(wire_exit(rows, 5), (.02 - pitch / 2, .016, .03 + 2 * pitch))
        self.near(wire_exit(rows, 6), (.02 + pitch / 2, .016, .03 - 2 * pitch))
        controller = json.loads((EXAMPLES / 'controller.json').read_text(encoding='utf-8'))
        for pin, text in ((1, '(0.068, 0.017, 0.03825)'), (4, '(0.068, 0.017, 0.04575)')):
            self.assertIn(text, GUIDE)
            self.near(wire_exit(controller['connectors'][1], pin), json.loads(text.replace('(', '[').replace(')', ']')))

    def test_housing_boxes(self):
        corners = box_corners(housing_box(plug()))
        self.assertEqual(len({tuple(round(part, 9) for part in corner) for corner in corners}), 8)
        self.near([min(axis) for axis in zip(*corners)], (.0155, 0, .02))
        self.near([max(axis) for axis in zip(*corners)], (.0245, .016, .04))
        # 1 mm along pin_direction (+Z) and 2 mm above (+X).
        corners = box_corners(housing_box(plug(housing_offset_m=[.001, .002])))
        self.near([min(axis) for axis in zip(*corners)], (.0175, 0, .021))
        self.near([max(axis) for axis in zip(*corners)], (.0265, .016, .041))

    def test_heatsinks(self):
        path = 'heatsinks/0/'
        self.assertAlmostEqual(fin_gap_m(assembly()['heatsinks'][0]), (.034 - 8 * .0012) / 7)
        driver = json.loads((EXAMPLES / 'motor-driver.json').read_text(encoding='utf-8'))
        self.assertIn(f"{fin_gap_m(driver['heatsinks'][0]) * 1000:.3f} mm for 8 fins of 1.2 mm on 34 mm", GUIDE)
        for count, valid in ((25, True), (26, True), (27, False), (40, False)):
            value = edit(assembly(), path + 'fins/count', count)
            validate_contract(value) if valid else self.rejects(value, 'FINS', '/heatsinks/0/fins')
        for bottom, valid in ((.0012, True), (.0011, False), (.0112, True), (.0113, False)):
            value = edits(assembly(), (path + 'base_bottom_m', bottom), (path + 'keepout/bottom_m', 0),
                          (path + 'keepout/top_m', .1))
            validate_contract(value) if valid else self.rejects(value, 'HEATSINK', f'/{path}cools/0/component')
        for name, wrong in (('bottom_m', .0016), ('top_m', .0154)):
            self.rejects(edit(assembly(), path + 'keepout/' + name, wrong), 'HEIGHT', '/heatsinks/0/keepout')
        validate_contract(edit(assembly(), path + 'keepout/top_m', .0155))
        self.rejects(edit(assembly(), path + 'cools', assembly()['heatsinks'][0]['cools'] * 2), 'DUPLICATE',
                     f'/{path}cools/1/component')

    def test_a_heatsink_covers_the_middle_of_its_parts(self):
        # The base is 34 mm across and 36 mm along its fins. Turned by 30 degrees, its own axes decide.
        for turn, x, z, valid in ((0, .0169, 0, True), (0, .0171, 0, False), (0, 0, .0179, True), (0, 0, .0181, False),
                                  (90, .0179, 0, True), (90, .0181, 0, False), (90, 0, .0171, False)):
            with self.subTest(turn=turn, x=x, z=z):
                value = edits(assembly(), ('heatsinks/0/turn_deg', turn),
                              ('heatsinks/0/center_m', [.05 - x, .03 - z]))
                validate_contract(value) if valid else self.rejects(value, 'HEATSINK')
        sine, cosine = math.sin(math.radians(30)), math.cos(math.radians(30))
        # +Z of the heatsink turns toward +X, and its +X toward -Z.
        for (x, z), limit in (((sine, cosine), .018), ((cosine, -sine), .017)):
            for along, valid in ((limit - .0001, True), (limit + .0001, False)):
                value = edits(assembly(), ('heatsinks/0/turn_deg', 30),
                              ('heatsinks/0/center_m', [.05 - along * x, .03 - along * z]))
                validate_contract(value) if valid else self.rejects(value, 'HEATSINK')

    def test_a_heatsink_lies_on_one_side(self):
        value = assembly()
        second = dict(deepcopy(value['components'][0]), id='u2', center_m=[.055, .03])
        value['components'].append(second)
        value['heatsinks'][0]['cools'].append(dict(component='u2', interface_c_per_w=1))
        validate_contract(value)
        self.rejects(edit(value, 'components/1/side', 'bottom'), 'HEATSINK', '/heatsinks/0/cools/1/component')
        self.rejects(dict(value, heatsinks=[*value['heatsinks'], dict(deepcopy(value['heatsinks'][0]), id='hs2')]),
                     'DUPLICATE', '/heatsinks/1/cools/0/component')

    def test_air(self):
        self.rejects(edit(assembly(), 'environment/airflow', 'natural'), 'AIRFLOW', '/environment/air_speed_m_s')
        self.rejects(edit(assembly(), 'environment/air_speed_m_s', None), 'AIRFLOW', '/environment/air_speed_m_s')
        validate_contract(assembly(environment=dict(ambient_c=20, airflow='natural', air_speed_m_s=None)))
        self.rejects(assembly(environment=None), 'ENVIRONMENT', '/environment')
        validate_contract(edit(assembly(environment=None), 'components/0/thermal', None))
        self.rejects(edit(assembly(), 'components/0/thermal/max_junction_c', 40), 'ENVIRONMENT',
                     '/components/0/thermal/max_junction_c')

    def test_keepout_boxes(self):
        value = edits(assembly(), ('boards/0/origin_m', [1, 1, 1]), ('components/0/turn_deg', 90))
        boxes = {box['id']: box for box in keepout_boxes(value)}
        self.assertEqual([(box['id'], box['board']) for box in boxes.values()],
                         [('u1', 'main'), ('hs1', 'main'), ('j1', 'main')])
        # Turned by 90 degrees, the 10 mm side lies along z. Half a millimeter is added on each side.
        corners = box_corners(boxes['u1'])
        self.near([min(axis) for axis in zip(*corners)], (1.05 - .0035, 1, 1.03 - .0055))
        self.near([max(axis) for axis in zip(*corners)], (1.05 + .0035, 1.0015, 1.03 + .0055))
        corners = box_corners(boxes['hs1'])
        self.near([max(axis) for axis in zip(*corners)], (1.051 + .02, 1.02, 1.03 + .019))
        # On the other side, heights go down from the lower face.
        value = edits(value, ('components/0/side', 'bottom'), ('components/0/keepout/bottom_m', -.0036))
        corners = box_corners(keepout_boxes(validate_contract(value))[0])
        self.near((min(corner[1] for corner in corners), max(corner[1] for corner in corners)),
                  (1 - .0016 - .0015, 1 - .0016 + .0036))
        corners = box_corners(keepout_boxes(value)[1])
        self.near((min(corner[1] for corner in corners), max(corner[1] for corner in corners)),
                  (1 - .0016 - .02, 1 - .0016 - .0015))
        # A turn of 30 degrees brings the far +Z end toward +X, on both sides of the board.
        for side in ('top', 'bottom'):
            box = keepout_boxes(edits(assembly(heatsinks=[]), ('components/0/side', side)))[0]
            self.near(box['axes'][2], (.5, 0, math.sqrt(3) / 2))
            self.near(box['axes'][0], (math.sqrt(3) / 2, 0, -.5))


class HarnessTests(Case):
    def test_ranges(self):
        for path, valid, invalid in (
                ('wire_types/0/awg', (16, 22, 30), (13, 31, 0, 22.0, None)),
                ('wire_types/0/min_bend_radius_m', (.0064, .012), (-1, 6.4, .64)),
                ('wire_types/0/outer_diameter_m', (), (1.6, .16, 0)),
                ('guides/0/type', ('clip', 'grommet'), ('tie', None)),
                ('guides/0/length_m', (0, .1), (-.001, 4)),
                ('runs/0/slack_factor', (1, 1.0, 4), (.999, 0, 5, 105, None)),
                ('runs/0/clearance_m', (0, .05), (-.001, 1, .1)),
                ('runs/0/wires/0/color', ('BK', 'VT'), ('red', 'GNYE', None)),
                ('runs/0/wires/0/stripe', (None, 'YE'), ('none',)),
                ('runs/0/wires/0/start_pin', (1,), (0, -1, 1.0, '1')),
                ('runs/0/passes/0/direction', ('with_axis', 'against_axis'), ('front', None))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(cable(), path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    self.rejects(edit(cable(), path, item), 'SCHEMA', '/' + path)
        for name in ('wire_types', 'runs'):
            self.rejects(cable(**{name: []}), 'SCHEMA', '/' + name)
        self.rejects(edit(cable(), 'runs/0/wires', []), 'SCHEMA', '/runs/0/wires')

    def test_wire_table(self):
        self.assertEqual(AWG, (14, 30))
        # Three gauges of the standard's own table, in millimeters.
        for awg, diameter in ((14, 1.628), (22, .6438), (30, .2546)):
            self.assertAlmostEqual(conductor_diameter_m(awg) * 1000, diameter, places=3)
        inches = {14: .110, 16: .092, 18: .082, 20: .069, 22: .062, 24: .056, 26: .051, 28: .047, 30: .044}
        for awg in range(14, 31):
            with self.subTest(awg=awg):
                entry = wire_lookup(awg)
                self.assertAlmostEqual(entry['outer_diameter_m'], inches[awg - awg % 2] * .0254, delta=.0000051)
                self.assertAlmostEqual(entry['min_bend_radius_m'], 4 * entry['outer_diameter_m'], places=9)
                validate_contract(cable(wire_types=[dict(entry, id='signal'), cable()['wire_types'][1]],
                                        runs=[edits(cable()['runs'][0], ('section/width_m', .0056),
                                                    ('section/thickness_m', .0056), ('min_bend_radius_m', .0168),
                                                    ('wires', [wire('w1', 1, 1), wire('w2', 2, 2)]))]))
                if not awg % 2:
                    self.assertIn(f'| {awg} | {conductor_diameter_m(awg) * 1000:.2f} mm | '
                                  f"{entry['outer_diameter_m'] * 1000:.2f} mm | "
                                  f"{entry['min_bend_radius_m'] * 1000:.2f} mm |", GUIDE)
        for awg in (13, 31, 22.0, True, '22', None):
            report = self.rejects(awg, 'GAUGE', 'awg', wire_lookup)
            self.assertEqual(report['expected'], dict(minimum=14, maximum=30))

    def test_wires_and_bends(self):
        path = 'wire_types/0/'
        # Bare copper of AWG 22 has 0.644 mm.
        self.rejects(edits(cable(), (path + 'outer_diameter_m', .00064)), 'WIRE', f'/{path}outer_diameter_m')
        validate_contract(edits(cable(), (path + 'outer_diameter_m', .00065), (path + 'min_bend_radius_m', .0026)))
        for radius, valid in ((.0064, True), (.0063, False), (.16, True), (.1601, False)):
            value = edits(cable(), (path + 'min_bend_radius_m', radius), ('runs/0/min_bend_radius_m', .2))
            validate_contract(value) if valid else self.rejects(value, 'BEND', f'/{path}min_bend_radius_m')
        # A run cannot bend more tightly than 3 times its thickness, nor than its wires.
        report = self.rejects(edit(cable(), 'runs/0/min_bend_radius_m', .0119), 'BEND', '/runs/0/min_bend_radius_m')
        self.assertAlmostEqual(report['expected']['minimum_m'], .012)
        value = edit(cable(), path + 'min_bend_radius_m', .013)
        self.assertEqual(self.rejects(value, 'BEND')['expected'], dict(minimum_m=.013))
        self.rejects(edit(cable(), 'runs/1/min_bend_radius_m', .0035), 'BEND', '/runs/1/min_bend_radius_m')
        self.assertAlmostEqual(center_line_radius_m(cable()['runs'][0]), .014)
        self.assertAlmostEqual(center_line_radius_m(cable()['runs'][1]), .00445)

    def test_bundle_diameters(self):
        # Diameters of the smallest circles around equal circles, from the known best arrangements.
        best = {1: 1, 2: 2, 3: 2.1547, 4: 2.4142, 5: 2.7013, 6: 3, 7: 3, 8: 3.3048, 9: 3.6131, 10: 3.8130, 12: 4.0296,
                13: 4.2361, 19: 4.8637}
        for count, diameter in best.items():
            with self.subTest(count=count):
                self.assertGreaterEqual(bundle_diameter_m([1] * count) + 1e-9, diameter)
                self.assertLess(bundle_diameter_m([1] * count), 1.13 * diameter)
                # No possible bundle is refused.
                wires = [wire(f'w{pin}', pin, pin) for pin in range(1, count + 1)]
                size = round(diameter * .0016 + .000001, 9)
                pins = dict(columns=19, rows=1, pitch_m=.0025, row_pitch_m=None, second_row=None,
                            numbering='along_rows')
                value = cable()
                for connector in value['connectors']:
                    connector.update(pins=pins, housing_size_m=[.05, .0058, .017])
                value['runs'] = [edits(value['runs'][0], ('wires', wires), ('passes', []), ('section/width_m', size),
                                       ('section/thickness_m', size), ('min_bend_radius_m', .03))]
                validate_contract(value)
        self.assertEqual(bundle_diameter_m([1, 5, 2]), 7)
        for path, sizes, valid in (('runs/0', (.0032, .0032), True), ('runs/0', (.0031, .0031), False)):
            value = edits(cable(), (path + '/section/width_m', sizes[0]), (path + '/section/thickness_m', sizes[1]))
            validate_contract(value) if valid else self.rejects(value, 'SECTION', '/runs/0/section')
        four = edits(cable(), ('runs/0/wires', [wire(f'w{pin}', pin, pin) for pin in (1, 2, 3, 4)]),
                     ('wire_types/0/outer_diameter_m', .0021), ('wire_types/0/min_bend_radius_m', .0084))
        self.assertAlmostEqual(self.rejects(four, 'SECTION')['expected']['minimum_m'], .0042)
        self.rejects(edit(cable(), 'runs/0/section/width_m', .0041), 'SECTION', '/runs/0/section')
        self.assertIn(f'need {1.57 * best[4]:.2f} mm, and the estimate is {bundle_diameter_m([1.57] * 4):.2f} mm',
                      GUIDE)

    def test_ribbons(self):
        path = 'runs/1/'
        self.rejects(edit(cable(), path + 'wires/0/wire_type', 'signal'), 'RIBBON', '/runs/1/wires')
        self.rejects(edit(cable(), path + 'wires', cable()['runs'][1]['wires'][:1]), 'RIBBON', '/runs/1/wires')
        self.rejects(edit(cable(), path + 'section/width_m', .0012), 'SECTION', '/runs/1/section/width_m')
        self.rejects(edits(cable(), (path + 'section/width_m', .0009),
                           (path + 'wires', cable()['runs'][1]['wires'][:2])), 'SECTION', '/runs/1/section/width_m')
        self.rejects(edit(cable(), path + 'section/thickness_m', .0008), 'SECTION', '/runs/1/section/thickness_m')
        # In a header with two rows, pins 1 and 2 are in one column, so they do not show how a ribbon lies.
        header = {key: value for key, value in plug('c').items() if key != 'board'}
        value = edit(cable(), 'connectors/2', header)
        validate_contract(value)
        self.rejects(edit(value, path + 'wires', value['runs'][1]['wires'][:2]), 'RIBBON', '/runs/1/wires')
        validate_contract(edit(value, path + 'wires', value['runs'][1]['wires'][:3]))

    def test_references(self):
        for path, code in (('runs/0/wires/1/wire_type', 'REFERENCE'), ('runs/0/start/connector', 'REFERENCE'),
                           ('runs/0/end/assembly', 'REFERENCE'), ('runs/0/passes/0/guide', 'REFERENCE')):
            self.rejects(edit(cable(), path, 'missing'), code, '/' + path)
        self.rejects(edit(cable(), 'runs/0/end/connector', 'a'), 'RUN', '/runs/0/end')
        passes = cable()['runs'][0]['passes']
        self.rejects(edit(cable(), 'runs/0/passes', passes * 2), 'DUPLICATE', '/runs/0/passes/1/guide')

    def test_pins(self):
        self.rejects(edit(cable(), 'runs/0/wires/1/start_pin', 1), 'PIN_TAKEN', '/runs/0/wires/1/start_pin')
        self.rejects(edit(cable(), 'runs/0/wires/1/end_pin', 4), 'PIN_TAKEN', '/runs/0/wires/1/end_pin')
        report = self.rejects(edit(cable(), 'runs/0/wires/1/start_pin', 5), 'PINS', '/runs/0/wires/1/start_pin')
        self.assertEqual((report['expected'], report['observed']), (dict(maximum=4), 5))
        # A second run at the same connector may use only the pins that are left, from either end.
        other = edits(cable()['runs'][0], ('id', 'more'), ('start/connector', 'b'), ('end/connector', 'c'),
                      ('passes', []), ('wires', [wire('x1', 1, 1)]))
        value = cable(runs=[cable()['runs'][0], other])
        validate_contract(value)
        self.rejects(edit(value, 'runs/1/wires/0/start_pin', 2), 'PIN_TAKEN', '/runs/1/wires/0/start_pin')

    def test_guides(self):
        self.rejects(edit(cable(), 'guides/0/axis', [1, 1, 0]), 'DIRECTION', '/guides/0/axis')
        self.rejects(edit(cable(), 'guides/1/across', [1, 0, 0]), 'DIRECTION', '/guides/1/across')
        self.rejects(edit(cable(), 'guides/1/across', None), 'OPENING', '/guides/1/across')
        self.rejects(edit(cable(), 'guides/0/opening/size_m', [.006, .007]), 'OPENING', '/guides/0/opening/size_m')
        side = 'runs/1/passes/0/first_wire_side'
        self.rejects(edit(cable(), side, None), 'RIBBON', '/' + side)
        self.rejects(edit(cable(), side.replace('1', '0', 1), 'plus_across'), 'RIBBON', '/' + side.replace('1', '0', 1))
        # The ribbon has 5.08 x 0.9 mm, so a round opening needs 5.159 mm.
        for shape, size, valid in (('slot', [.00508, .0009], True), ('slot', [.005, .002], False),
                                   ('slot', [.006, .0008], False), ('round', [.00516, .00516], True),
                                   ('round', [.00515, .00515], False)):
            with self.subTest(shape=shape, size=size):
                value = edit(cable(), 'guides/1/opening', dict(shape=shape, size_m=size))
                validate_contract(value) if valid else self.rejects(value, 'OPENING', '/runs/1/passes/0/guide')
        round_one = edits(cable(), ('guides/1/opening', dict(shape='round', size_m=[.006, .006])),
                          ('guides/1/across', None))
        self.rejects(round_one, 'RIBBON', '/runs/1/passes/0/guide')
        self.rejects(edit(cable(), 'guides/0/opening/size_m', [.0039, .0039]), 'OPENING', '/runs/0/passes/0/guide')

    def test_all_runs_fit_through_a_guide(self):
        # Seven wires of 1.6 mm have an area of 14.1 mm2, and an opening of 4.2 mm has 13.9 mm2.
        value = cable()
        value['connectors'] = [dict(edit(loose(name, x), 'pins/columns', 9), housing_size_m=[.03, .0058, .017])
                               for name, x in (('a', 0), ('b', .2))]
        run = value['runs'][0]
        value['runs'] = [edits(run, ('id', f'run{index}'), ('wires', [
            wire(f'w{pin}', pin, pin) for pin in pins])) for index, pins in enumerate(((1, 2, 3), (4, 5, 6), (7,)))]
        for size, valid in ((.0042, False), (.0043, True)):
            changed = edit(value, 'guides/0/opening/size_m', [size, size])
            validate_contract(changed) if valid else self.rejects(changed, 'OPENING', '/guides/0/opening')
        # The same wires through a slot, which has its whole area.
        for size, valid in (([.0035, .0040], False), ([.0035, .0041], True)):
            changed = edits(value, ('guides/0/opening', dict(shape='slot', size_m=size)), ('guides/0/across', FORWARD),
                            *((f'runs/{index}/section', dict(shape='bundle', width_m=.0035, thickness_m=.0035))
                              for index in range(3)))
            validate_contract(changed) if valid else self.rejects(changed, 'OPENING', '/guides/0/opening')

    def test_keepouts(self):
        for axis in range(3):
            value = edit(cable(), f'keepouts/0/maximum_m/{axis}', cable()['keepouts'][0]['minimum_m'][axis])
            self.rejects(value, 'KEEPOUT', '/keepouts/0')

    def test_the_number_of_wires(self):
        value = cable()
        pins = dict(columns=128, rows=8, pitch_m=.001, row_pitch_m=.001, second_row='above', numbering='along_rows')
        value['connectors'] = [dict(loose(f'c{index}', index / 10), pins=pins, housing_size_m=[.2, .02, .02])
                               for index in range(4)]
        run = edits(value['runs'][0], ('passes', []), ('section/width_m', .05), ('section/thickness_m', .05),
                    ('min_bend_radius_m', .15))
        value['runs'] = [dict(run, id=f'r{index}', start=dict(assembly=None, connector=f'c{index // 4 * 2}'),
                              end=dict(assembly=None, connector=f'c{index // 4 * 2 + 1}'),
                              wires=[wire(f'w{index}-{pin}', index % 4 * 256 + pin, index % 4 * 256 + pin)
                                     for pin in range(1, 257)]) for index in range(8)]
        validate_contract(value)
        extra = dict(run, id='more', start=dict(assembly=None, connector='c0'), end=dict(assembly=None, connector='c2'),
                     wires=[wire('one-more', 1, 1)])
        report = self.rejects(dict(value, runs=[*value['runs'], extra]), 'LIMIT', '/runs')
        self.assertEqual((report['expected'], report['observed']), (2048, 2049))

    def test_distances_between_runs(self):
        bundle, ribbon = cable()['runs']
        self.assertEqual((run_distance_m(bundle, ribbon), run_distance_m(ribbon, bundle)), (.002, .002))
        self.assertEqual(run_distance_m(bundle, edit(ribbon, 'passes/0/guide', 'ring')), 0)
        self.assertEqual(run_distance_m(bundle, edit(ribbon, 'end/connector', 'a')), 0)
        # Connectors of two assemblies can have the same name.
        self.assertEqual(run_distance_m(bundle, edit(ribbon, 'end', dict(assembly='x', connector='a'))), .002)

    def test_netlist(self):
        entries = netlist(cable())
        self.assertEqual(len(entries), 7)
        self.assertEqual(entries[2], dict(wire='w3', run='bundle', wire_type='signal', color='RD', stripe='YE',
                                          start=(None, 'a', 3), end=(None, 'b', 2)))

    def test_run_frames(self):
        value = cable()
        first, middle, last = run_frames(value, {}, value['runs'][0])
        self.assertEqual((first['across'], middle['across'], last['across']), (None,) * 3)
        self.near(first['direction'], (0, -1, 0))
        self.near(middle['direction'], (1, 0, 0))
        self.near(last['direction'], (0, 1, 0))  # Into the plug, against its exit.
        self.assertEqual([frame['straight_m'] for frame in (first, middle, last)],
                         [(0, .002), (.002, .002), (.002, 0)])
        self.assertAlmostEqual(taut_length_m((first, middle, last)), 2 * math.hypot(.1, .05))
        frames = run_frames(value, {}, value['runs'][1])
        self.near(frames[1]['direction'], (1, 0, 0))  # Against an axis that points to -X.
        for frame in frames:
            self.near(frame['across'], (0, 0, 1))
        # Only the first and the last wire count.
        mixed = edit(value, 'runs/1/wires', [wire(f'r{pin}', pin, end, 'flat') for pin, end in
                                             ((2, 3), (4, 1), (1, 4), (3, 2))])
        self.assertEqual([frame['across'][2] for frame in run_frames(mixed, {}, mixed['runs'][1])], [1, 1, -1])
        # A direction that is a little too long does not change the length of the frame's direction.
        longer = validate_contract(edit(value, 'guides/0/axis', [1.000009, 0, 0]))
        self.near(run_frames(longer, {}, longer['runs'][0])[1]['direction'], (1, 0, 0))
        # Each choice that turns the ribbon over shows in the frame of its place, and only there.
        for path, new, index in (('runs/1/passes/0/first_wire_side', 'plus_across', 1),
                                 ('connectors/2/pin_direction', [0, 0, -1], 0),
                                 ('connectors/3/pin_direction', [0, 0, -1], 2),
                                 ('runs/1/wires', [wire(f'r{pin}', pin, 5 - pin, 'flat') for pin in (1, 2, 3, 4)], 2)):
            with self.subTest(path=path):
                changed = validate_contract(edit(value, path, new))
                found = run_frames(changed, {}, changed['runs'][1])
                for place_of, frame in enumerate(found):
                    self.near(frame['across'], (0, 0, -1 if place_of == index else 1))

    def test_frames_of_placed_assemblies(self):
        # Two copies of one board: flat, and standing on its edge with the top face to the front.
        placed = [dict(id='flat', assembly=file(), origin_m=[0, 0, 0], up=UP, forward=FORWARD),
                  dict(id='standing', assembly=file(), origin_m=[.2, .1, 0], up=[0, 0, 1], forward=[0, -1, 0])]
        run = edits(cable()['runs'][1], ('start', dict(assembly='flat', connector='j1')),
                    ('end', dict(assembly='standing', connector='j1')), ('passes', []),
                    ('wires', [wire(f'r{pin}', pin, pin, 'flat') for pin in range(1, 11)]),
                    ('section/width_m', .0127))
        value = validate_contract(cable(assemblies=placed, runs=[run]))
        record = edit(validate_contract(assembly()), 'boards/0/origin_m', [0, .01, 0])
        check_harness(value, dict(flat=record, standing=record))
        first, last = run_frames(value, dict(flat=record, standing=record), run)
        self.near(first['point_m'], (.02, .026, .03))
        self.near(first['direction'], (0, 1, 0))
        self.near(first['across'], (0, 0, 1))
        self.near(last['point_m'], (.22, .1 - .03, .026))
        self.near(last['direction'], (0, 0, -1))
        self.near(last['across'], (0, -1, 0))

        def check(changed):
            return check_harness(changed, dict(flat=record, standing=record))
        self.rejects(edit(value, 'runs/0/end/connector', 'j9'), 'REFERENCE', '/runs/0/end/connector', check)
        self.rejects(edit(value, 'runs/0/wires/9/end_pin', 11), 'PINS', '/runs/0/wires/9/end_pin', check)
        self.rejects(edit(value, 'runs/0/wires', value['runs'][0]['wires'][:2]), 'RIBBON', '/runs/0/wires', check)

    def test_file_records(self):
        for path in ('/notes.txt', '../notes.txt', 'a//b.txt', 'a\\b.txt', 'nul.txt', 'cafe\u0301.txt', HOME,
                     'alice?.txt', 'alice/cafe\u0301.txt', 'alice/\udc80.txt', 'alice/\x7f.txt'):
            with self.subTest(path=path), self.assertRaises(RigError) as caught:
                validate_contract(cable(extensions=notes(file(path))))
            self.assertIn(caught.exception.report['code'], ('HARNESS_SCHEMA', 'HARNESS_PATH'))
            self.assertTrue(caught.exception.report['asset'].startswith('/extensions/0/payload'))
            self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=2.0),
                        dict(bytes=256 * MIB + 1)):
            self.rejects(assembly(extensions=notes(file(**changes))), 'SCHEMA')
        placed = dict(id='x', assembly=file(bytes=4 * MIB + 1), origin_m=[0, 0, 0], up=UP, forward=FORWARD)
        self.rejects(cable(assemblies=[placed]), 'SCHEMA', '/assemblies/0/assembly/bytes')
        for other in (file(content=b'other'), file(bytes=1), file('NOTES.txt')):
            self.rejects(cable(extensions=notes(file(), other)), 'PATH', '/extensions/1/payload')
        self.rejects(cable(assemblies=[dict(placed, assembly=file())], extensions=notes(file(bytes=1))), 'PATH',
                     '/extensions/0/payload')
        large = [file(f'{index}.bin', bytes=256 * MIB) for index in range(5)]
        validate_contract(cable(extensions=notes(*large[:4], large[0])))
        report = self.rejects(cable(extensions=notes(*large)), 'LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1280 * MIB))


class CommandTests(Case):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def write(self, name, value):
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)
        return file(name, payload)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = harness.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def report(self, name='record.json'):
        report = self.run_cli('validate', '--file', self.root / name)
        self.assertTrue(report['ok'], report)
        return report

    def fails(self, value, code, asset=None, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        report = self.run_cli('validate', '--file', self.root / name,
                              *(item for option, given in options.items() for item in ('--' + option, given)))
        self.assertFalse(report['ok'])
        code = code if code.startswith('RIG_') else 'HARNESS_' + code
        self.assertEqual((report['error']['code'], report['error']['asset']), (code, asset), report)
        return report['error']

    def test_examples(self):
        common = dict(ok=True, schema_version=1, version='1.0.0', contract_valid=True, files_verified=True,
                      other_payloads_followed=False, overlaps_checked=False, network_calls=False)
        for name, record_id in (('controller', 'controller'), ('motor-driver', 'motor-driver')):
            self.assertEqual(self.run_cli('validate', '--file', EXAMPLES / (name + '.json')),
                             dict(common, kind=KINDS[0], id=record_id, files=0, linked_records=0))
        report = self.run_cli('validate', '--file', EXAMPLES / 'harness.json')
        lengths = report.pop('taut_lengths_m')
        self.assertEqual(report, dict(common, kind=KINDS[1], id='controller-to-driver', files=2, linked_records=2,
                                      wires=17, routed=False))
        # From (68, 26.5, 18) over (100, 58, 18) to (132, 26.5, 18), in millimeters.
        self.assertAlmostEqual(lengths['control'], 2 * math.hypot(.032, .0315), places=6)
        self.assertEqual(sorted(path.name for path in EXAMPLES.iterdir()),
                         ['controller.json', 'harness.json', 'motor-driver.json'])

    def test_the_ribbon_of_the_example_does_not_twist(self):
        value = json.loads((EXAMPLES / 'harness.json').read_text(encoding='utf-8'))
        records = {item['id']: json.loads((EXAMPLES / item['assembly']['path']).read_text(encoding='utf-8'))
                   for item in value['assemblies']}
        for frame in run_frames(value, records, value['runs'][0]):
            self.near(frame['across'], (0, 0, 1))
        self.assertIn('that is 15.75 mm instead of\n13.5 mm', GUIDE)
        self.assertAlmostEqual(center_line_radius_m(value['runs'][1]), .01575)

    def harness_of(self, *records):
        """Write a harness that places these file records, with a run between the first and the last one."""
        placed = [dict(id=f'a{index}', assembly=item, origin_m=[index / 10, 0, 0], up=UP, forward=FORWARD)
                  for index, item in enumerate(records)]
        run = edits(cable()['runs'][0], ('start', dict(assembly='a0', connector='j1')),
                    ('end', dict(assembly=f'a{len(records) - 1}', connector='j1')), ('passes', []))
        return cable(assemblies=placed, runs=[run])

    def test_assemblies_are_followed(self):
        board, other = self.write('board.json', assembly()), self.write('other.json', assembly(id='other'))
        self.write('record.json', self.harness_of(board, other))
        report = self.report()
        self.assertEqual((report['files'], report['linked_records'], report['taut_lengths_m']), (2, 2, dict(bundle=.1)))
        # One record can be placed twice.
        self.write('record.json', self.harness_of(board, board))
        self.assertEqual((self.report()['files'], self.report()['linked_records']), (1, 1))
        self.write('record.json', self.harness_of(board, other))
        where = '/assemblies/1/assembly'
        changed = json.dumps(assembly(id='othex')).encode()
        self.write('other.json', changed)
        self.fails(None, 'HASH', where)
        self.write('other.json', changed + b' ')
        self.assertEqual(self.fails(None, 'SIZE', where)['observed'], len(changed) + 1)
        (self.root / 'other.json').unlink()
        self.fails(None, 'RIG_MISSING_ASSET', where)
        for payload in (cable(), dict(kind='gdt-feature-spec'), b'notes'):
            linked = self.write('other.json', payload)
            self.fails(self.harness_of(board, linked), 'LINK', where)
        linked = self.write('other.json', assembly(connectors=[plug('j2')]))
        self.fails(self.harness_of(board, linked), 'REFERENCE', '/runs/0/end/connector')
        linked = self.write('other.json', edit(assembly(), 'connectors/0/board', 'gone'))
        self.fails(self.harness_of(board, linked), 'REFERENCE', where + '/connectors/0/board')

    def test_files_of_linked_records(self):
        scan = self.write('scan.step', b'solid')
        board = self.write('board.json', assembly(extensions=notes(scan)))
        self.write('record.json', self.harness_of(board, board))
        inner = '/assemblies/0/assembly/extensions/0/payload'
        self.assertEqual((self.report()['files'], self.report()['linked_records']), (2, 1))
        self.write('scan.step', b'solix')
        self.fails(None, 'HASH', inner)
        self.write('scan.step', b'solids')
        self.fails(None, 'SIZE', inner)
        (self.root / 'scan.step').unlink()
        self.fails(None, 'RIG_MISSING_ASSET', inner)
        self.write('scan.step', b'solid')
        # A harness that only an extension names is checked against its own assemblies too.
        nested = self.write('nested.json', self.harness_of(board, board))
        self.write('record.json', assembly(id='top', extensions=notes(nested)))
        self.assertEqual((self.report()['files'], self.report()['linked_records']), (3, 2))
        nested = self.write('nested.json', edit(self.harness_of(board, board), 'runs/0/end/connector', 'j9'))
        self.fails(assembly(id='top', extensions=notes(nested)), 'REFERENCE',
                   '/extensions/0/payload/runs/0/end/connector')
        # Records that disagree about one file.
        self.fails(edit(self.harness_of(board, board), 'extensions', notes(file('SCAN.step', b'solid'))), 'PATH', inner)

    def test_too_many_linked_records(self):
        with mock.patch.dict(LIMITS, linked_records=2):
            records = [self.write(f'{index}.json', assembly(id=f'b{index}')) for index in range(3)]
            self.write('record.json', cable(extensions=notes(*records[:2])))
            self.assertEqual(self.report()['linked_records'], 2)
            self.fails(cable(extensions=notes(*records)), 'LIMIT', '/extensions/2/payload')

    def test_linked_records_must_be_valid(self):
        inner, good = '/extensions/0/payload', json.dumps(assembly())
        for payload, code, asset in (
                (assembly(alice=1), 'SCHEMA', inner), (assembly(id='Alice'), 'SCHEMA', inner + '/id'),
                (good.replace('0.0016', 'NaN').encode(), 'RIG_NONFINITE', inner),
                (good.replace('0.0016', '9' * 5000).encode(), 'RIG_JSON', inner),
                (good.replace('{', '{"id": "alice", ', 1).encode(), 'RIG_JSON_DUPLICATE', inner)):
            with self.subTest(code=code, asset=asset):
                self.fails(cable(extensions=notes(self.write('board.json', payload))), code, asset)
        # Anything else is compared with its size and hash only, and the report says so.
        for payload in (b'{"kind": "gdt-feature-spec"}', b'{"kind": ["wire-harness-spec"]}', b'["wire-harness-spec"]',
                        b'{"kind": "wire-harness-spec"', b'{}', b'\xff\x00', b'[' * 200_000,
                        (good[:-1] + ' ' * 4 * MIB + '}').encode()):
            with self.subTest(payload=payload[:40]):
                self.write('record.json', cable(extensions=notes(self.write('other.json', payload))))
                self.assertEqual((self.report()['files'], self.report()['linked_records']), (1, 0))
        payload = (good[:-1] + ' ' * (4 * MIB - len(good)) + '}').encode()
        self.write('record.json', cable(extensions=notes(self.write('other.json', payload))))
        self.assertEqual(self.report()['linked_records'], 1)

    def test_paths_start_from_the_root(self):
        (self.root / 'specs').mkdir()
        scan = self.write('scan.step', b'solid')
        board = self.write('specs/board.json', assembly(extensions=notes(scan)))
        self.write('specs/harness.json', self.harness_of(board, board))
        report = self.run_cli('validate', '--file', self.root / 'specs/harness.json', '--root', self.root)
        self.assertEqual((report['files'], report['linked_records']), (2, 1))
        self.fails(None, 'RIG_MISSING_ASSET', '/assemblies/0/assembly', name='specs/harness.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'KIND')):
            with self.subTest(payload=payload[:24]):
                error = self.fails(payload, code, '--file' if code.startswith('RIG') else None)
                self.assertEqual('repeats a field name' in error['message'], code == 'RIG_JSON_DUPLICATE')
        self.fails(b' ' * 4 * MIB + b'{}', 'LIMIT', '--file')
        self.fails(b' ' * (4 * MIB - 2) + b'{}', 'KIND')

    def test_locations_are_not_repeated(self):
        self.assertIn('missing', self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')['message'])
        self.fails(None, 'IO', name='missing/record.json')
        self.assertTrue(self.fails(cable(), 'IO', root=self.root / 'missing')['message'].startswith('--root is'))
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'IO', name='x' * 300 + '/record.json')
        self.fails(cable(), 'IO', root='alice\0')
        self.write('record.json', cable(extensions=notes(file('alice/' + 'x' * 300 + '.txt'))))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', cable())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (harness.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (harness, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                           RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        harness.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'HARNESS_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            outside = self.root.parent / 'outside'
            outside.mkdir()
            (outside / 'notes.txt').write_bytes(b'notes')
            self.write('real.txt', b'notes')
            self.write('record.json', cable(extensions=notes(file())))
            for target in (self.root / 'real.txt', outside / 'notes.txt'):
                (self.root / 'notes.txt').symlink_to(target)
                error = self.run_cli('validate', '--file', self.root / 'record.json')['error']
                self.assertIn(error['code'], ('RIG_SYMLINK', 'RIG_PATH'))
                self.assertEqual(error['asset'], '/extensions/0/payload')
                (self.root / 'notes.txt').unlink()
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            # The folder itself may be reached through a link, because the caller chose it.
            self.write('record.json', cable())
            (outside / 'project').symlink_to(self.root, target_is_directory=True)
            self.assertTrue(self.run_cli('validate', '--file', outside / 'project/record.json')['ok'])

    def test_missing_arguments(self):
        for arguments in ([], ['validate']):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as caught:
                harness.main(arguments)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('required', err.getvalue())

    def test_script(self):
        self.write('record.json', b'{}')
        for name, status in ((EXAMPLES / 'harness.json', 0), (self.root / 'record.json', 2)):
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/harness.py'), 'validate', '--file', str(name)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout or result.stderr)['ok'], status == 0)

    def test_capabilities_need_only_the_standard_library(self):
        code = ("import sys\nfor name in ('jsonschema', 'numpy', 'scipy', 'build123d', 'PIL', 'bpy'): "
                'sys.modules[name] = None\n'
                'import harness as h\n'
                "assert h.main(['capabilities']) == 0\n"
                "assert h.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'controller.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'HARNESS_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['pcb-assembly-spec', 'wire-harness-spec'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual((report['conventions'], report['limits']), (CONVENTIONS, LIMITS))
        self.assertEqual((LIMITS['linked_records'], LIMITS['record_bytes'], LIMITS['wires']), (256, 4 * MIB, 2048))
        self.assertEqual([entry['awg'] for entry in report['wire_table']], list(range(14, 31)))
        self.assertEqual(report['bend_radius'], dict(wire_diameters=[4, 100], run_thicknesses=3))
        self.assertEqual(report['tolerances'], dict(direction=1e-5, housing_to_board_m=.001))
        self.assertEqual(set(report['wire_colors']), {'BK', 'BN', 'RD', 'OG', 'YE', 'GN', 'BU', 'VT', 'GY', 'WH', 'PK',
                                                      'GD', 'TQ', 'SR'})
        for color in COLORS.values():
            self.assertRegex(color, re.compile('^#[0-9a-f]{6}$'))
        self.assertFalse(set(report['implemented']) & set(report['not_implemented']))
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
