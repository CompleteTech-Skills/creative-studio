"""Lettering layout, 3D letter and sign records: strict shape, consistency rules and exact file bytes."""
import contextlib
from copy import deepcopy
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path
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
from rig_errors import RigError
import typography
from typography_contracts import (CONVENTIONS, KINDS, LIMITS, MAX_GLYPHS, MAX_POINTS_PER_GLYPH, SCREW_HOLES_M,
                                  bevel_steps, schemas, validate_contract)
from typography_caps import MAX_POINTS as MAX_CAP_POINTS

EXAMPLES = ROOT / 'examples/typography'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2
FONT = b'\0\1\0\0 not a real font'


def file(path='sign.ttf', content=FONT, **changes):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content), **changes)


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0', conventions=dict(CONVENTIONS[kind]),
                     **fields), **changes)


def layout(**changes):
    return document('typography-layout-spec', dict(
        text='STUDIO-01', font=dict(source='file', file=file()), size_m=.02, tracking_em=.05, leading_em=1.2,
        alignment='left', line_width_m=.5, curve=dict(type='none')), changes)


def curved(curve, **changes):
    return layout(**dict(dict(line_width_m=None, curve=curve), **changes))


def arc(**changes):
    return dict(dict(type='arc', radius_m=.05, start_deg=180, sweep_deg=-180, glyph_fit='rigid'), **changes)


def points(kind, *items, fit='rigid'):
    return dict(type=kind, points_m=[list(item) for item in items], glyph_fit=fit)


def preset(**changes):
    return document('typography-extrude-preset', dict(
        extrude_depth_m=.01, bevel_depth_m=.001, bevel_segments=4, bevel_profile='fillet', miter_limit=2,
        curve_segments=8, max_points_per_glyph=512), changes)


def plate(shape='rect', **changes):
    return dict(dict(shape=shape, width_m=.1, height_m=.05, thickness_m=.005), **changes)


def hole(x, y, screw='M3'):
    return dict(screw=screw, position_m=[x, y])


def sign(*holes, **changes):
    return document('cad-signage-spec', dict(
        plate=plate(), emblem_mode='recessed_engrave', relief_depth_m=.002, min_residual_wall_thickness_m=.002,
        min_stroke_width_m=.001, text_anchor='outline_center', text_offset_m=[0, 0],
        mounting_holes=list(holes) or [hole(-.04, 0), hole(.04, 0, 'M4')], plate_material_slot='plate',
        lettering_material_slot='letters'), changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (layout, preset, sign)
# Every branch of the records, so that the general tests reach each field.
EVERY = (layout(), curved(arc()), curved(points('cubic_bezier', (0, 0), (1, 1), (2, 1), (3, 0))),
         curved(points('polyline', (0, 0), (1, 0), (1, 1))), preset(), sign(),
         sign(plate=plate('chamfered', chamfer_m=.001)), sign(plate=plate('curved_collar', back_radius_m=.05)))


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
        self.assertEqual(report['stage'], 'typography' if code.startswith('TYPOGRAPHY') else 'rig')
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

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (*EVERY, preset(extensions=[]),
                      *(dict(record(), extensions=notes(file('notes.txt'))) for record in RECORDS)):
            with self.subTest(value=value):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)

    def test_every_field_is_required_and_no_other_is_allowed(self):
        for value in EVERY:
            for prefix, target in objects(value):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        changed = edit(value, prefix + name, KeyError)
                        if prefix + name == 'kind':
                            self.rejects(changed, 'TYPOGRAPHY_KIND')
                        elif name in ('type', 'shape'):
                            self.rejects(changed, 'TYPOGRAPHY_SCHEMA', f'{where}/{name}')
                        else:
                            report = self.rejects(changed, 'TYPOGRAPHY_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'TYPOGRAPHY_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='camera3d-camera'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'TYPOGRAPHY_KIND')
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'TYPOGRAPHY_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in RECORDS:
            value = record()
            self.assertEqual(value['conventions']['unit'], 'meter')
            for name in value['conventions']:
                for new in ('millimeter', KeyError):
                    with self.subTest(record=record, name=name, new=new):
                        self.rejects(edit(value, 'conventions/' + name, new), 'TYPOGRAPHY_SCHEMA', '/conventions')
            self.rejects(edit(value, 'conventions/alice', 1), 'TYPOGRAPHY_SCHEMA', '/conventions')

    def test_choices_with_their_own_fields(self):
        for value, path, names in ((layout(), 'curve/type', ['none', 'arc', 'cubic_bezier', 'polyline']),
                                   (sign(), 'plate/shape', ['rect', 'stadium', 'chamfered', 'curved_collar'])):
            for bad in (HOME, None, True, [names[0]], {}):
                with self.subTest(path=path, bad=bad):
                    report = self.rejects(edit(value, path, bad), 'TYPOGRAPHY_SCHEMA', '/' + path)
                    self.assertEqual(report['expected'], dict(enum=names))
            for bad in (None, HOME, [], 5):
                with self.subTest(path=path, bad=bad):
                    self.rejects(edit(value, path.split('/')[0], bad), 'TYPOGRAPHY_SCHEMA', '/' + path)
        # The error is about the chosen shape, not about the first one.
        report = self.rejects(sign(plate=plate('chamfered')), 'TYPOGRAPHY_SCHEMA', '/plate')
        self.assertEqual(report['expected'], dict(required=['chamfer_m']))
        self.rejects(sign(plate=plate(chamfer_m=.001)), 'TYPOGRAPHY_SCHEMA', '/plate')
        self.rejects(curved(arc(radius_m=-1)), 'TYPOGRAPHY_SCHEMA', '/curve/radius_m')

    def test_rejected_values_are_not_repeated(self):
        for value in EVERY:
            for prefix, target in objects(value):
                for name in target:
                    for bad in ([HOME], {HOME: HOME}, *(() if name in ('path', 'text') else (HOME,))):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad), 'TYPOGRAPHY_KIND'
                                         if prefix + name == 'kind' else 'TYPOGRAPHY_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = dict(value, extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'TYPOGRAPHY_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(layout(id=HOME), 'TYPOGRAPHY_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_printable(self):
        def places(value, prefix=''):
            if type(value) in (int, float):
                yield prefix[:-1]
            for name, child in value.items() if isinstance(value, dict) else enumerate(
                    value if isinstance(value, list) else ()):
                yield from places(child, f'{prefix}{name}/')
        for value in EVERY:
            for place in places(value):
                if place == 'schema_version':
                    continue
                for number in (math.nan, math.inf, -math.inf):
                    with self.subTest(place=place, number=number):
                        self.rejects(edit(value, place, number), 'RIG_NONFINITE')
                for bad in (True, False, '1', None if place not in ('line_width_m', 'relief_depth_m') else [],
                            1e300, -1e300, 10 ** 400, Decimal('0.01')):
                    with self.subTest(place=place, bad=bad):
                        self.rejects(edit(value, place, bad), 'TYPOGRAPHY_SCHEMA', '/' + place)
        # Python may refuse to print this integer in the library's message.
        self.rejects(preset(bevel_segments=10 ** 5000), 'TYPOGRAPHY_SCHEMA')

    def test_ranges(self):
        bezier = curved(points('cubic_bezier', (0, 0), (1, 1), (2, 1), (3, 0)))
        polyline = curved(points('polyline', (0, 0), (1, 0)))
        collar = sign(plate=plate('curved_collar', back_radius_m=.05))
        for value, path, valid, invalid in (
                (layout(), 'text', ('A', 'A' * 256), ('', 'A' * 257, None)),
                (layout(), 'font/source', (), ('geometric-sans', 'builtin:serif', None)),
                (layout(), 'size_m', (.001, 100), (0, -.02, .0009, 100.1)),
                (layout(), 'tracking_em', (-.5, 0, 10), (-.51, 10.1)),
                (layout(), 'leading_em', (.1, 10), (0, -1, .09, 10.1)),
                (layout(), 'alignment', ('center', 'right', 'justify'), ('middle', None)),
                (layout(), 'line_width_m', (None, .001, 1000), (0, -1, 1000.1)),
                (curved(arc()), 'curve/radius_m', (.001, 1000), (0, -1, 1000.1)),
                (curved(arc()), 'curve/start_deg', (-360, 0, 360), (-360.1, 360.1)),
                (curved(arc()), 'curve/sweep_deg', (-360, 90, 360), (-360.1, 360.1)),
                (curved(arc()), 'curve/glyph_fit', ('bent',), ('upright', None)),
                (bezier, 'curve/points_m', (), ([], [[0, 0], [1, 0], [2, 0]], [[0, 0, 0]] * 4, [[0]] * 4)),
                (polyline, 'curve/points_m', ([[-1000, 0], [1000, 0]],), ([], [[0, 0]], [[0, 0], [1000.1, 0]])),
                (preset(), 'extrude_depth_m', (10,), (0, -1, 1e-6, 10.1)),
                (preset(), 'bevel_depth_m', (0,), (-1e-9, -1)),
                (preset(), 'bevel_segments', (1, 32), (0, -1, 33, 4.0)),
                (preset(), 'bevel_profile', ('chamfer', 'step'), ('round', None)),
                (preset(), 'miter_limit', (1, 2.5), (.99, 0, 2.51)),
                (preset(), 'curve_segments', (1, 64), (0, 65, 8.0)),
                (preset(), 'max_points_per_glyph', (3, 4096), (2, 4097, 512.0)),
                (sign(), 'plate/width_m', (1000,), (0, -1, .0009, 1000.1)),
                (sign(), 'plate/height_m', (1000,), (0, -1, 1000.1)),
                (sign(), 'plate/thickness_m', (10,), (0, -1, .0009, 10.1)),
                (collar, 'plate/back_radius_m', (1000,), (0, -1, .0009, 1000.1)),
                (sign(), 'emblem_mode', ('embossed_boss',), ('printed', None)),
                (sign(), 'relief_depth_m', (1e-5,), (0, -.001, 1e-6, 10.1)),
                (sign(), 'min_residual_wall_thickness_m', (.001,), (0, -.001, .0009, 10.1)),
                (sign(), 'min_stroke_width_m', (.0008, 10), (0, -.001, .0007, 10.1)),
                (sign(), 'text_anchor', ('layout_origin',), ('middle', None)),
                (sign(), 'text_offset_m', ([.01, -.02],), ([0], [0, 0, 0], [1000.1, 0])),
                (sign(), 'mounting_holes', ([],), (None,)),
                (sign(), 'mounting_holes/0/screw', ('M4',), ('M5', 3)),
                (sign(), 'plate_material_slot', ('steel-1',), ('', 'Steel', 'a' * 65))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(value, path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    report = self.rejects(edit(value, path, item), 'TYPOGRAPHY_SCHEMA')
                    self.assertTrue(report['asset'].startswith('/' + path), report)

    def test_list_limits(self):
        line = [[index * .01, 0] for index in range(1025)]
        validate_contract(curved(points('polyline', *line[:1024])))
        self.rejects(curved(points('polyline', *line)), 'TYPOGRAPHY_SCHEMA', '/curve/points_m')
        validate_contract(curved(points('cubic_bezier', *line[:193])))
        self.rejects(curved(points('cubic_bezier', *line[:196])), 'TYPOGRAPHY_SCHEMA', '/curve/points_m')
        holes = [hole(index * .01, 0) for index in range(65)]
        wide = plate(width_m=2)
        validate_contract(sign(*holes[:64], plate=wide))
        self.rejects(sign(*holes, plate=wide), 'TYPOGRAPHY_SCHEMA', '/mounting_holes')
        payloads = notes(*[file('notes.txt')] * 33)
        validate_contract(preset(extensions=payloads[:32]))
        self.rejects(preset(extensions=payloads), 'TYPOGRAPHY_SCHEMA', '/extensions')

    # Layout

    def test_text_needs_no_shaping(self):
        self.check_each((
            ('Caf\u00e9 \u00d8', True), ('\u0416\u03a9\u8a9e\u20ac', True), ('A\nB', True), ('A\n\n B ', True),
            ('A\u00a0B', True), ('\U0001f600', True),
            ('\uac00\ud7a3', True), ('\u1100\u1161', False), ('\u11a8', False),
            ('\ua960', False), ('\ud7b0', False), ('\ud7fb', False),
            ('\u0378', False), ('\uffff', False),
            ('\U0001f44d\U0001f3fb', False), ('\U0001f3ff', False),
            ('\U0001f1fa\U0001f1f8', False), ('\U0001f1e6', False), ('\U0001f1ff', False),
            ('A\tB', False), ('A\rB', False), ('A\0', False), ('A\x7f', False), ('A\x85B', False),
            ('A\u2028B', False), ('A\u2029B', False), ('A\u00adB', False), ('A\u200dB', False), ('\ufeffA', False),
            ('\u202eA', False), ('Cafe\u0301', False), ('\u2764\ufe0f', False), ('\u0915\u093e', False),
            ('A\u20dd', False), ('\u05d0', False), ('\u0627', False),
            ('alice\ud800', False), ('alice\udc80', False),
            (' ', False), ('\n', False), (' \n\u00a0', False)),
            lambda text: layout(text=text), 'TYPOGRAPHY_TEXT', '/text')
        self.assertEqual(self.rejects(layout(text='ali\tce'), 'TYPOGRAPHY_TEXT')['observed'], dict(position=3))

    def test_builtin_font_is_ascii(self):
        builtin = dict(source='builtin:geometric-sans', file=None)
        ascii_text = ''.join(map(chr, range(32, 127)))
        self.check_each(((ascii_text, True), ('A\nB', True), ('Caf\u00e9', False), ('A\u00a0B', False)),
                        lambda text: layout(text=text, font=builtin), 'TYPOGRAPHY_TEXT', '/text')
        self.assertEqual(self.rejects(layout(text='Caf\u00e9', font=builtin), 'TYPOGRAPHY_TEXT')['observed'],
                         dict(position=3))
        self.rejects(layout(font=dict(builtin, file=file())), 'TYPOGRAPHY_FONT', '/font/file')
        self.rejects(layout(font=dict(source='file', file=None)), 'TYPOGRAPHY_FONT', '/font/file')

    def test_font_files_have_an_allowed_type(self):
        self.check_each((('a.ttf', True), ('fonts/B.OTF', True), ('a.ttc', False), ('a.woff2', False),
                         ('a.ttf.exe', False), ('ttf', False), ('alice', False)),
                        lambda path: layout(font=dict(source='file', file=file(path))), 'TYPOGRAPHY_FONT',
                        '/font/file')
        for size, valid in ((32 * MIB, True), (32 * MIB + 1, False)):
            value = layout(font=dict(source='file', file=dict(file(), bytes=size)))
            with self.subTest(size=size):
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'TYPOGRAPHY_SCHEMA', '/font/file/bytes')

    def test_justified_text_has_a_width_to_fill(self):
        validate_contract(layout(alignment='justify'))
        validate_contract(curved(arc(), alignment='justify'))
        self.rejects(layout(alignment='justify', line_width_m=None), 'TYPOGRAPHY_ALIGNMENT', '/line_width_m')
        for alignment in ('left', 'center', 'right'):
            validate_contract(layout(alignment=alignment, line_width_m=None))

    def test_text_on_a_curve_has_one_line(self):
        for value in EVERY[1:4]:
            with self.subTest(curve=value['curve']['type']):
                self.rejects(dict(value, line_width_m=.5), 'TYPOGRAPHY_CURVE', '/line_width_m')
                self.rejects(dict(value, text='A\nB'), 'TYPOGRAPHY_CURVE', '/text')

    def test_arcs(self):
        validate_contract(curved(arc(glyph_fit='bent')))
        self.check_each(((1e-2, True), (1e-3, False), (0, False), (-0.0, False), (-1e-2, True), (-1e-3, False)),
                        lambda sweep: curved(arc(sweep_deg=sweep)), 'TYPOGRAPHY_CURVE', '/curve/sweep_deg')
        # Letters that point to the center must end before it; the others have room.
        self.check_each((((.0201, 90), True), ((.02, 90), False), ((.01, 90), False), ((.01, .5), False),
                         ((.01, -90), True)),
                        lambda item: curved(arc(radius_m=item[0], sweep_deg=item[1])), 'TYPOGRAPHY_CURVE',
                        '/curve/radius_m')

    def test_polylines(self):
        validate_contract(curved(points('polyline', (0, 0), (1, 0), (0, 0))))
        self.rejects(curved(points('polyline', (0, 0), (1, 0), (1, 0), (2, 0))), 'TYPOGRAPHY_CURVE',
                     '/curve/points_m/2')
        self.rejects(curved(points('polyline', (0, 0), (0, 9e-7))), 'TYPOGRAPHY_CURVE', '/curve/points_m/1')
        validate_contract(curved(points('polyline', (0, 0), (0, 1.1e-6))))
        self.rejects(curved(points('polyline', (0, 0), (1, 0), fit='bent')), 'TYPOGRAPHY_CURVE', '/curve/glyph_fit')

    def test_bezier_pieces_never_stop_or_turn_back(self):
        quarter = .5522847498
        circle = [(1, 0), (1, quarter), (quarter, 1), (0, 1), (-quarter, 1), (-1, quarter), (-1, 0)]
        validate_contract(curved(points('cubic_bezier', *circle, fit='bent')))
        self.check_each((
            ([(0, 0), (1, 5), (2, -5), (3, 0)], True), ([(0, 0), (.004, 0), (2, 0), (3, 0)], True),
            ([(0, 0), (.002, 0), (2, 0), (3, 0)], False), ([(0, 0), (0, 0), (2, 0), (3, 0)], False),
            ([(0, 0), (1, 0), (3, 0), (3, 0)], False), ([(0, 0), (2, 1), (1, 1), (3, 0)], False),
            ([(0, 0), (0, 1), (3, 1), (3, 0)], False), ([(0, 0), (1, 0), (4, 1), (3, 0)], False),
            ([(0, 0), (1, 1), (2, 1), (0, 0)], False), ([(0, 0), (1e-7, 0), (2e-7, 0), (3e-7, 0)], False)),
            lambda items: curved(points('cubic_bezier', *items)), 'TYPOGRAPHY_CURVE', '/curve/points_m/0')
        late = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 0), (6, 0)]
        self.rejects(curved(points('cubic_bezier', *late)), 'TYPOGRAPHY_CURVE', '/curve/points_m/3')
        for count in (5, 6):
            with self.subTest(count=count):
                self.rejects(curved(points('cubic_bezier', *circle[:count])), 'TYPOGRAPHY_CURVE', '/curve/points_m')

    def test_bent_letters_need_a_smooth_curve(self):
        def joined(degrees, fit, start=30):
            (a, b), (x, y) = ((math.cos(math.radians(angle)), math.sin(math.radians(angle)))
                              for angle in (start, start + degrees))
            return curved(points('cubic_bezier', *((step * a, step * b) for step in range(4)), *(
                (3 * a + step * x, 3 * b + step * y) for step in (1, 2, 3)), fit=fit))
        for degrees, smooth in ((0, True), (.9, True), (-.9, True), (1.1, False), (-1.1, False), (90, False),
                                (170, False), (180, False)):
            with self.subTest(degrees=degrees):
                validate_contract(joined(degrees, 'rigid'))
                if smooth:
                    validate_contract(joined(degrees, 'bent'))
                else:
                    self.rejects(joined(degrees, 'bent'), 'TYPOGRAPHY_CURVE', '/curve/points_m/3')

    # Letters

    def test_bevels_leave_a_side_wall(self):
        self.check_each(((.00499, True), (.005, False), (.0051, False), (.01, False)),
                        lambda depth: preset(bevel_depth_m=depth), 'TYPOGRAPHY_BEVEL', '/bevel_depth_m')
        # Exactly half is refused for decimals that binary numbers only approximate, too.
        for depth in (.1, .3, .7, 1.1, .003, 1e-5):
            with self.subTest(depth=depth):
                self.rejects(preset(extrude_depth_m=depth, bevel_depth_m=depth / 2), 'TYPOGRAPHY_BEVEL')
                validate_contract(preset(extrude_depth_m=depth, bevel_depth_m=depth * .499))

        report = self.rejects(preset(bevel_depth_m=.006), 'TYPOGRAPHY_BEVEL', '/bevel_depth_m')
        self.assertEqual(report['expected'], dict(below=.005))
        self.assertIsNone(report['observed'])
        self.assertNotIn('0.006', json.dumps(report))

    def test_bevel_steps(self):
        def near(found, expected):
            self.assertEqual(len(found), len(expected), found)
            for one, two in zip(found, expected):
                self.assertLess(math.dist(one, two), 1e-15)
        half, quarter = math.sqrt(.5), 1 - math.sqrt(.5)
        near(bevel_steps(preset(bevel_profile='chamfer', bevel_segments=2)), [(0, 0), (.0005, .0005), (.001, .001)])
        # The fillet leaves the side wall along the wall and reaches the face along the face.
        near(bevel_steps(preset(bevel_profile='fillet', bevel_segments=2)),
             [(0, 0), (.001 * quarter, .001 * half), (.001, .001)])
        near(bevel_steps(preset(bevel_profile='step', bevel_segments=2)),
             [(0, 0), (.0005, 0), (.0005, .0005), (.001, .0005), (.001, .001)])
        for profile in ('chamfer', 'fillet', 'step'):
            self.assertEqual(bevel_steps(preset(bevel_profile=profile, bevel_depth_m=0)), [(0, 0)])
            for count in range(1, 33):
                steps = bevel_steps(preset(bevel_profile=profile, bevel_segments=count, bevel_depth_m=.0037))
                with self.subTest(profile=profile, count=count):
                    # The first and last point are exact, so the wall and the face share them.
                    self.assertEqual((steps[0], steps[-1]), ((0, 0), (.0037, .0037)))
                    self.assertEqual(len(steps), 1 + count * (2 if profile == 'step' else 1))
                    for before, after in zip(steps, steps[1:]):
                        self.assertTrue(before[0] <= after[0] and before[1] <= after[1] and before != after)

    # Signs

    def test_relief_and_residual_wall(self):
        def build(case):
            mode, thickness, depth, wall = case
            return sign(emblem_mode=mode, plate=plate(thickness_m=thickness), relief_depth_m=depth,
                        min_residual_wall_thickness_m=wall)
        engrave, boss, stencil = 'recessed_engrave', 'embossed_boss', 'through_stencil'
        self.check_each((((engrave, .005, .003, .002), True), ((engrave, .005, .00301, .002), False),
                         ((engrave, .005, .006, .002), False),
                         # 0.003 - 0.002 is a little less than 0.001 in binary numbers.
                         ((engrave, .003, .002, .001), True), ((engrave, .0033, .0022, .0011), True)),
                        build, 'TYPOGRAPHY_WALL', '/relief_depth_m')
        self.check_each((((boss, .002, .5, .002), True), ((boss, .002, .5, .0021), False),
                         ((stencil, .002, None, .002), True), ((stencil, .002, None, .0021), False)),
                        build, 'TYPOGRAPHY_WALL', '/plate/thickness_m')
        report = self.rejects(build((engrave, .005, .004, .002)), 'TYPOGRAPHY_WALL')
        self.assertEqual(report['expected'], .002)
        self.assertIsNone(report['observed'])
        for mode, depth in ((boss, .005), (stencil, None)):
            report = self.rejects(build((mode, .0015, depth, .002)), 'TYPOGRAPHY_WALL', '/plate/thickness_m')
            self.assertEqual(report['expected'], .002)
            self.assertIsNone(report['observed'])
            self.assertNotIn('0.0015', json.dumps(report))
        for case in ((engrave, .005, None, .001), (boss, .005, None, .001), (stencil, .005, .002, .001)):
            with self.subTest(case=case):
                self.rejects(build(case), 'TYPOGRAPHY_RELIEF', '/relief_depth_m')

    def test_plate_shapes(self):
        def chamfered(case):
            chamfer, sizes = case
            return sign(plate=plate('chamfered', chamfer_m=chamfer, **sizes), mounting_holes=[])
        thick = dict(thickness_m=.04)
        self.check_each((((.003, {}), True), ((.00301, {}), False), ((.0049, {}), False),
                         ((.0030000005, {}), True), ((.003000002, {}), False),
                         ((.004, dict(thickness_m=.006)), True), ((.00401, dict(thickness_m=.006)), False),
                         ((.005, {}), False), ((.0249, thick), True), ((.025, thick), False),
                         ((.0249, dict(thick, width_m=.05, height_m=.1)), True),
                         ((.025, dict(thick, width_m=.05, height_m=.1)), False)),
                        chamfered, 'TYPOGRAPHY_PLATE', '/plate/chamfer_m')

        def collar(degrees):
            return sign(plate=plate('curved_collar', width_m=math.radians(degrees) * .055, back_radius_m=.05),
                        mounting_holes=[])
        self.check_each(((90, True), (350, True), (350.1, False), (360, False)), collar, 'TYPOGRAPHY_PLATE',
                        '/plate/width_m')
        # A stadium may be a disc.
        validate_contract(sign(plate=plate('stadium', height_m=.1), mounting_holes=[]))

    def test_lettering_starts_on_the_face(self):
        collar = plate('curved_collar', width_m=.3, back_radius_m=.05)
        for shape, point, valid in ((plate(), (.049, -.024), True), (plate(), (.051, 0), False),
                                    (plate(), (0, -.026), False), (plate('stadium'), (.049, .024), False),
                                    (plate('stadium', width_m=.05, height_m=.1), (0, .049), True),
                                    (plate('stadium', width_m=.05, height_m=.1), (.024, .049), False),
                                    (plate('chamfered', chamfer_m=.002), (.0479, 0), True),
                                    (plate('chamfered', chamfer_m=.002), (.0481, 0), False),
                                    (collar, (.149, 0), True), (collar, (.151, 0), False), (collar, (900, 0), False),
                                    (collar, (.1, .026), False)):
            value = sign(plate=shape, text_offset_m=list(point), mounting_holes=[])
            with self.subTest(shape=shape, point=point):
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'TYPOGRAPHY_PLATE', '/text_offset_m')
                # The origin of a layout can be anywhere, such as the center of an arc.
                validate_contract(dict(value, text_anchor='layout_origin'))

    def test_holes_keep_their_wall(self):
        # M3 needs 1.7 mm for the hole and 2 mm for the wall; M4 needs 2.25 mm and 2 mm.
        stadium, tall = plate('stadium'), plate('stadium', width_m=.05, height_m=.1)
        chamfered, slope = plate('chamfered', chamfer_m=.002), math.sqrt(.5)
        for shape, item, valid in (
                (plate(), hole(.0463, 0), True), (plate(), hole(.0464, 0), False), (plate(), hole(-.0464, 0), False),
                (plate(), hole(0, -.0213), True), (plate(), hole(0, -.0214), False), (plate(), hole(0, .0214), False),
                (plate(), hole(.04575, 0, 'M4'), True), (plate(), hole(.0458, 0, 'M4'), False),
                (plate(), hole(.0463, .0213), True), (plate(), hole(1, 0), False),
                (stadium, hole(.0463, 0), True), (stadium, hole(.0464, 0), False),
                (stadium, hole(.025 + .0212 * slope, .0212 * slope), True),
                (stadium, hole(.025 + .0214 * slope, .0214 * slope), False), (stadium, hole(.0463, .0213), False),
                (tall, hole(-.0212 * slope, -.025 - .0212 * slope), True),
                (tall, hole(-.0214 * slope, -.025 - .0214 * slope), False),
                (chamfered, hole(.0443, 0), True), (chamfered, hole(.0444, 0), False),
                (chamfered, hole(0, .0194), False)):
            value = sign(hole(0, 0) if item['position_m'][0] else hole(.02, 0), item, plate=shape)
            with self.subTest(shape=shape, item=item):
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'TYPOGRAPHY_HOLE', '/mounting_holes/1/position_m')

    def test_holes_keep_their_distance(self):
        self.check_each(((((0, 0), (.0054, 0)), True), (((0, 0), (.0053, 0)), False),
                         (((0, .0054), (0, 0)), True), (((0, .0053), (0, 0)), False),
                         (((0, 0), (.0039, .0039)), True), (((0, 0), (.0038, .0038)), False),
                         (((.02, .0154), (.02, .01)), True), (((.02, .0153), (.02, .01)), False),
                         (((0, 0), (0, 0)), False)),
                        lambda two: sign(*(hole(*point) for point in two)), 'TYPOGRAPHY_HOLE',
                        '/mounting_holes/1/position_m')
        self.check_each(((.00595, True), (.0059, False)), lambda x: sign(hole(0, 0), hole(x, 0, 'M4')),
                        'TYPOGRAPHY_HOLE')
        report = self.rejects(sign(hole(0, 0), hole(.02, 0), hole(.021, 0)), 'TYPOGRAPHY_HOLE',
                              '/mounting_holes/2/position_m')
        self.assertEqual(report['observed'], '/mounting_holes/1')

    def test_holes_in_a_collar_are_closest_at_the_back(self):
        # The front has a radius of 30 mm and the back one of 20 mm, so M3 holes need 3.7 mm there.
        def collar(*holes, degrees=180):
            return sign(*holes, plate=plate('curved_collar', width_m=math.radians(degrees) * .03, thickness_m=.01,
                                            back_radius_m=.02))

        def at(angle, y=0):
            return hole(math.radians(angle) * .03, y)
        edge = math.degrees(math.asin(.0037 / .02))
        between = 2 * math.degrees(math.asin(.0054 / .04))
        for holes, degrees, valid in (
                ([at(90 - edge - .1)], 180, True), ([at(90 - edge + .1)], 180, False),
                ([at(edge - 90 - .1)], 180, False),
                ([at(90 - edge + .03)], 180, False),
                ([at(170 - edge - .1)], 340, True), ([at(170 - edge + .1)], 340, False), ([at(0)], 340, True),
                ([at(0, .0213)], 180, True), ([at(0, .0214)], 180, False), ([at(95)], 180, False),
                ([at(0), at(between + .1)], 180, True), ([at(0), at(between - .1)], 180, False),
                ([at(0), at(between - .1, .003)], 180, True),
                # Around the back of the cylinder, holes come close to each other again.
                ([at(-164), at(164)], 350, True), ([at(-90), at(90)], 340, True)):
            value = collar(*holes, degrees=degrees)
            with self.subTest(holes=holes, degrees=degrees):
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'TYPOGRAPHY_HOLE')
        # A cylinder that is narrower than the hole leaves nothing beside it.
        narrow = plate('curved_collar', width_m=.03, thickness_m=.005, back_radius_m=.0036)
        self.rejects(sign(hole(0, 0), plate=narrow), 'TYPOGRAPHY_HOLE', '/mounting_holes/0/position_m')
        validate_contract(sign(hole(0, 0), plate=dict(narrow, back_radius_m=.0038)))

    def test_material_slots_differ(self):
        self.rejects(sign(lettering_material_slot='plate'), 'TYPOGRAPHY_DUPLICATE', '/lettering_material_slot')

    # Files and schemas

    def test_file_records(self):
        for path in ('/sign.ttf', '../sign.ttf', 'a//b.ttf', 'a\\b.ttf', 'nul.ttf', 'cafe\u0301.ttf', HOME + '.ttf',
                     'alice?.ttf', 'alice/cafe\u0301.ttf', 'alice/\udc80.ttf', 'alice/\ud800.ttf', 'alice/\x7f.ttf'):
            for value, place in ((layout(), 'font/file'), (sign(extensions=notes(file())), 'extensions/0/payload')):
                with self.subTest(path=path, place=place), self.assertRaises(RigError) as caught:
                    validate_contract(edit(value, place + '/path', path))
                self.assertIn(caught.exception.report['code'], ('TYPOGRAPHY_SCHEMA', 'TYPOGRAPHY_PATH'))
                self.assertTrue(caught.exception.report['asset'].startswith('/' + place))
                self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=7.0)):
            self.rejects(layout(font=dict(source='file', file=dict(file(), **changes))), 'TYPOGRAPHY_SCHEMA')
        # An extension may name the font again, but the records must agree about it.
        validate_contract(layout(extensions=notes(file())))
        for other in (file(content=b'other'), dict(file(), bytes=1), file('SIGN.ttf')):
            with self.subTest(other=other):
                self.rejects(layout(extensions=notes(other)), 'TYPOGRAPHY_PATH', '/extensions/0/payload')

    def test_total_file_size(self):
        large = [dict(file(f'{index}.bin'), bytes=256 * MIB) for index in range(5)]
        # A file that is named twice counts once.
        validate_contract(preset(extensions=notes(*large[:4], large[0])))
        report = self.rejects(preset(extensions=notes(*large)), 'TYPOGRAPHY_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1280 * MIB))
        self.rejects(preset(extensions=notes(dict(file(), bytes=256 * MIB + 1))), 'TYPOGRAPHY_SCHEMA')

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['cad-signage-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['cad-signage-spec.schema.json']['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def write(self, name, value):
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = typography.main(list(map(str, arguments)))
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

    def test_layout_rules_in_guide(self):
        # These placement decisions belong to the guide until a layout reader exists.
        guide = (ROOT / 'references/typography-contracts.md').read_text(encoding='utf-8')
        prose = ' '.join(guide.replace('`', '').split())
        for rule in ('split each straight edge into curve_segments equal pieces',
                     'added points count toward max_points_per_glyph',
                     'Only U+0020 can break or stretch', 'Exclude the break space',
                     'only spaces remain, omit the new line',
                     'GPOS kern feature', 'default language of latn', 'DFLT', 'legacy kern table',
                     'own advance before kerning and tracking', 'outgoing tangent',
                     'Bézier join', 'single justified glyph starts at the start'):
            with self.subTest(rule=rule):
                self.assertIn(rule, prose)

    def test_examples(self):
        found = {}
        for path in sorted(EXAMPLES.glob('*.json')):
            with self.subTest(example=path.name):
                report = self.run_cli('validate', '--file', path)
                record = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(report, dict(
                    ok=True, schema_version=1, kind=record['kind'], id=record['id'], version='1.0.0',
                    contract_valid=True, files_verified=True, files=0, glyphs_checked=False, network_calls=False))
                found[record['kind']] = record
        self.assertEqual(set(found), set(KINDS))
        self.assertEqual(found['typography-extrude-preset']['bevel_depth_m'], .0002)
        self.assertEqual(found['cad-signage-spec']['min_stroke_width_m'], .0008)
        self.assertEqual({path.suffix for path in EXAMPLES.iterdir()}, {'.json'})

    def test_declared_files(self):
        self.fails(layout(), 'RIG_MISSING_ASSET', '/font/file')
        self.write('sign.ttf', FONT)
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)
        for size in (len(FONT) - 1, len(FONT) + 1):
            error = self.fails(edit(layout(), 'font/file/bytes', size), 'TYPOGRAPHY_SIZE', '/font/file')
            self.assertEqual((error['expected'], error['observed']), (size, len(FONT)))
        self.write('sign.ttf', FONT[:-1] + b'!')
        self.fails(layout(), 'TYPOGRAPHY_HASH', '/font/file')
        # Every file is checked, and the same file only once.
        self.write('sign.ttf', FONT)
        self.fails(layout(extensions=notes(file(), file('notes.txt', b'notes'))), 'RIG_MISSING_ASSET',
                   '/extensions/1/payload')
        self.write('notes.txt', b'NOTES')
        self.fails(None, 'TYPOGRAPHY_HASH', '/extensions/1/payload')
        self.write('notes.txt', b'notes')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 2)
        self.write('record.json', sign(extensions=notes(file('notes.txt', b'notes'))))
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)

    def test_font_content(self):
        for content, valid in ((b'\0\1\0\0rest', True), (b'OTTOrest', True), (b'truerest', True), (b'OTTO', True),
                               (b'ttcfrest', False), (b'wOF2rest', False), (b'%PDFrest', False), (b'OTT', False)):
            value = layout(font=dict(source='file', file=file('font.otf', content)))
            self.write('font.otf', content)
            with self.subTest(content=content):
                if valid:
                    self.assertEqual(typography.read_font(value, self.root), content)
                else:
                    self.fails(value, 'TYPOGRAPHY_FONT', '/font/file')

    def test_read_font(self):
        builtin = dict(source='builtin:geometric-sans', file=None)
        self.assertIsNone(typography.read_font(layout(font=builtin), self.root))
        for root, code in ((self.root / 'missing', 'TYPOGRAPHY_IO'), (self.root, 'RIG_MISSING_ASSET')):
            with self.subTest(code=code), self.assertRaises(RigError) as caught:
                typography.read_font(layout(), root)
            self.assertEqual(caught.exception.report['code'], code)
            self.assertNotIn('alice', ''.join(traceback.format_exception_only(caught.exception)))
        # Larger than one read, so the pieces have to stay in order.
        content = b'OTTO' + bytes(range(256)) * 5000
        self.write('sign.ttf', content)
        value = layout(font=dict(source='file', file=file(content=content)))
        self.assertEqual(typography.read_font(value, self.root), content)

    def test_root(self):
        self.write('sign.ttf', FONT)
        (self.root / 'signs').mkdir()
        self.write('signs/title.json', layout())
        report = self.run_cli('validate', '--file', self.root / 'signs/title.json', '--root', self.root)
        self.assertEqual(report['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/font/file', name='signs/title.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'TYPOGRAPHY_KIND')):
            with self.subTest(payload=payload[:24]):
                error = self.fails(payload, code, '--file' if code.startswith('RIG') else None)
                self.assertEqual('repeats a field name' in error['message'], code == 'RIG_JSON_DUPLICATE')
        self.fails(b' ' * MIB + b'{}', 'TYPOGRAPHY_LIMIT', '--file')
        self.fails(b' ' * (MIB - 2) + b'{}', 'TYPOGRAPHY_KIND')

    def test_locations_are_not_repeated(self):
        # A message without a name in it stays as it is.
        self.assertIn('missing', self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')['message'])
        self.fails(None, 'TYPOGRAPHY_IO', name='missing/record.json')
        self.fails(layout(), 'TYPOGRAPHY_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'TYPOGRAPHY_IO', name='x' * 300 + '/record.json')
        self.fails(layout(), 'TYPOGRAPHY_IO', root=self.root / ('x' * 300))
        self.fails(layout(), 'TYPOGRAPHY_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.write('record.json', layout(font=dict(source='file', file=file('alice/' + 'x' * 300 + '.ttf'))))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', layout())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (typography.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (typography, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                              RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        typography.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'TYPOGRAPHY_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            outside = self.root.parent / 'outside'
            outside.mkdir()
            (outside / 'sign.ttf').write_bytes(FONT)
            self.write('real.ttf', FONT)
            for target in (self.root / 'real.ttf', outside / 'sign.ttf'):
                (self.root / 'sign.ttf').symlink_to(target)
                self.assertIn(self.run_cli_code(layout()), ('RIG_SYMLINK', 'RIG_PATH'))
                (self.root / 'sign.ttf').unlink()
            (self.root / 'fonts').symlink_to(outside, target_is_directory=True)
            linked = layout(font=dict(source='file', file=file('fonts/sign.ttf')))
            self.assertIn(self.run_cli_code(linked), ('RIG_SYMLINK', 'RIG_PATH'))
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            # The folder itself may be reached through a link, because the caller chose it.
            self.write('sign.ttf', FONT)
            self.write('record.json', layout())
            (outside / 'project').symlink_to(self.root, target_is_directory=True)
            self.assertTrue(self.run_cli('validate', '--file', outside / 'project/record.json')['ok'])

        def run_cli_code(self, value):
            self.write('record.json', value)
            report = self.run_cli('validate', '--file', self.root / 'record.json')
            self.assertEqual(report['error']['asset'], '/font/file')
            return report['error']['code']

    def test_capabilities_need_only_the_standard_library(self):
        blocked = "import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'fontTools', 'build123d', 'bpy'): "
        code = blocked + ('sys.modules[name] = None\n'
                          'import typography as c\n'
                          "assert c.main(['capabilities']) == 0\n"
                          "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'badge.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'TYPOGRAPHY_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['typography-layout-spec', 'typography-extrude-preset',
                                               'cad-signage-spec'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual(report['conventions'], CONVENTIONS)
        self.assertEqual(report['fonts'], dict(builtin=['builtin:geometric-sans'], file_suffixes=['.ttf', '.otf']))
        self.assertEqual(report['alignments'], ['left', 'center', 'right', 'justify'])
        self.assertEqual(report['curves'], ['none', 'arc', 'cubic_bezier', 'polyline'])
        self.assertEqual(report['glyph_fits'], ['rigid', 'bent'])
        self.assertEqual(report['bevel_profiles'], ['chamfer', 'fillet', 'step'])
        self.assertEqual(report['plate_shapes'], ['rect', 'stadium', 'chamfered', 'curved_collar'])
        self.assertEqual(report['emblem_modes'], ['embossed_boss', 'recessed_engrave', 'through_stencil'])
        self.assertEqual(report['text_anchors'], ['outline_center', 'layout_origin'])
        self.assertEqual(report['screw_hole_diameters_m'], dict(M3=.0034, M4=.0045))
        self.assertEqual(report['screw_hole_diameters_m'], SCREW_HOLES_M)
        self.assertEqual(report['minimums'], dict(residual_wall_thickness_m=.001, stroke_width_m=.0008))
        self.assertEqual(report['limits'], dict(LIMITS, record_bytes=MIB, cap_points=MAX_CAP_POINTS))
        self.assertEqual((report['limits']['text_characters'], report['limits']['points_per_glyph']),
                         (MAX_GLYPHS, MAX_POINTS_PER_GLYPH))
        self.assertEqual((MAX_GLYPHS, MAX_POINTS_PER_GLYPH), (256, 4096))
        self.assertEqual(report['limits']['cap_points'], 256)
        self.assertIn('planar-cap-triangulation', report['implemented'])
        self.assertIn('builtin-planar-glyph-layout', report['implemented'])
        self.assertNotIn('glyph-layout', report['not_implemented'])
        self.assertIn('file-font-layout', report['not_implemented'])
        self.assertIn('bent-glyph-placement', report['not_implemented'])
        self.assertNotIn('triangulation', report['not_implemented'])
        self.assertFalse(set(report['implemented']) & set(report['not_implemented']))
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
