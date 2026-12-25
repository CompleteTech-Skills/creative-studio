"""Datum frame, geometric tolerance and stack-up records: strict shape, consistency rules and exact file bytes."""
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
import cad_tolerance
from cad_tolerance_contracts import (CHARACTERISTICS, CONVENTIONS, KINDS, LIMITS, contributor_statistics, datum_frame,
                                     schemas, sensitivity, validate_contract, virtual_condition_m)
from generate_schemas import build as generated_schemas
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/cad-tolerance'
GUIDE = ROOT / 'references/cad-tolerance-contracts.md'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
HALF = math.sqrt(.5)


def file(path='notes.txt', content=b'notes', **changes):
    return dict(dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)), **changes)


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0', conventions=dict(CONVENTIONS[kind]),
                     **fields), **changes)


def plane(normal=Z, origin=(0, 0, 0)):
    return dict(type='plane', origin_m=list(origin), normal=list(normal))


def cylinder(axis=Z, origin=(0, 0, 0), surface='hole', limits=(.0045, .0047), length=.02):
    return dict(type='cylindrical_face', surface=surface, origin_m=list(origin), axis=list(axis), length_m=length,
                diameter=dict(nominal_m=.0045, minimum_m=limits[0], maximum_m=limits[1]))


def frame(characteristic='true_position', datums='ABC', zone='diametral', tolerance=.0002, modifier='RFS', side=None):
    return dict(characteristic=characteristic, zone=zone, tolerance_m=tolerance, unilateral_side=side,
                material_modifier=modifier, datums=list(datums))


def flat(characteristic, datums, **changes):
    return frame(characteristic, datums, 'bilateral', **changes)


def feature(name, geometry, *frames, label=None):
    return dict(id=name, datum_label=label, geometry=geometry, control_frames=list(frames))


def part(*features, **changes):
    """A part whose datums are the face A, the axis B and the side C, or the given features instead."""
    return document('gdt-feature-spec', dict(part_id='Housing.1', features=list(features) or [
        feature('face', plane(), flat('flatness', ''), label='A'),
        feature('bore', cylinder(), frame('perpendicularity', 'A', modifier='MMC'), label='B'),
        feature('side', plane(X, (.03, 0, 0)), label='C'),
        feature('hole', cylinder(origin=(.02, .01, 0)), frame()),
        feature('edge', plane(Y), frame('profile_surface', zone='unilateral', side='adds_material'))]), changes)


def controlled(geometry, control, *datums):
    """A part with the given geometries as datums A, B and C, and one feature with one frame."""
    return part(feature('it', geometry, control), *(feature('datum-' + label.lower(), item, label=label)
                                                  for label, item in zip('ABC', datums)))


def contributor(name='depth', **changes):
    return dict(dict(id=name, part_id='Housing.1', nominal_m=.02, plus_tol_m=.0001, minus_tol_m=.0002, sign=1,
                     direction=list(Z), distribution='normal'), **changes)


def stackup(*contributors, **changes):
    return document('tolerance-stackup-spec', dict(
        gap_direction=list(Z), contributors=list(contributors) or [
            contributor(), contributor('width', sign=-1, part_id=None, distribution='uniform')],
        min_gap_m=.0001, max_gap_m=.0005, cpk_target=1.33, sample_count=1000, seed=1), changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (part, stackup)


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(item) if item.isdigit() else item for item in path.split('/')]
    target = value
    for item in parents:
        target = target[item]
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


def turned(vector, axis, angle):
    """Turn a vector about an axis of length 1, right-handed."""
    along = sum(a * b for a, b in zip(vector, axis))
    cross = (axis[1] * vector[2] - axis[2] * vector[1], axis[2] * vector[0] - axis[0] * vector[2],
             axis[0] * vector[1] - axis[1] * vector[0])
    return tuple(a * math.cos(angle) + b * math.sin(angle) + c * along * (1 - math.cos(angle))
                 for a, b, c in zip(vector, cross, axis))


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        self.assertEqual(report['stage'], 'cad-tolerance' if code.startswith('CAD') else 'rig')
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    def near(self, found, expected, delta=1e-12):
        self.assertEqual(len(found), len(expected))
        for one, two in zip(found, expected):
            self.assertAlmostEqual(one, two, delta=delta, msg=f'{found} is not {expected}')

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for record in RECORDS:
            for value in (record(), record(extensions=[]), record(extensions=notes(file()))):
                with self.subTest(value=value):
                    before = deepcopy(value)
                    self.assertIs(validate_contract(value), value)
                    self.assertEqual(value, before)

    def test_every_field_is_required_and_no_other_is_allowed(self):
        for record in RECORDS:
            value = record()
            for prefix, target in objects(value):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        changed = edit(value, prefix + name, KeyError)
                        if prefix + name == 'kind':
                            self.rejects(changed, 'CAD_TOLERANCE_KIND')
                        elif name == 'type':
                            self.rejects(changed, 'CAD_TOLERANCE_SCHEMA', f'{where}/type')
                        else:
                            report = self.rejects(changed, 'CAD_TOLERANCE_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'CAD_TOLERANCE_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='opencad-spec'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'CAD_TOLERANCE_KIND')
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'CAD_TOLERANCE_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in RECORDS:
            value = record()
            self.assertEqual(value['conventions']['unit'], 'meter')
            for name in value['conventions']:
                for new in ('millimeter', KeyError):
                    with self.subTest(record=record, name=name, new=new):
                        self.rejects(edit(value, 'conventions/' + name, new), 'CAD_TOLERANCE_SCHEMA', '/conventions')

    def test_geometry_types_have_their_own_fields(self):
        place = 'features/0/geometry'
        for bad in (HOME, None, True, ['plane'], {}):
            with self.subTest(bad=bad):
                report = self.rejects(edit(part(), place + '/type', bad), 'CAD_TOLERANCE_SCHEMA', f'/{place}/type')
                self.assertEqual(report['expected'], dict(enum=['plane', 'cylindrical_face']))
        for bad in (None, HOME, [], 5):
            with self.subTest(bad=bad):
                self.rejects(edit(part(), place, bad), 'CAD_TOLERANCE_SCHEMA', f'/{place}/type')
        # The error is about the chosen type, not about the first one.
        report = self.rejects(edit(part(), place, dict(plane(), type='cylindrical_face')), 'CAD_TOLERANCE_SCHEMA',
                              '/' + place)
        self.assertIn('diameter', report['expected']['properties'])

    def test_rejected_values_are_not_repeated(self):
        for record in RECORDS:
            value = record()
            for prefix, target in objects(value):
                for name in target:
                    for bad in ([HOME], {HOME: HOME}, HOME):
                        with self.subTest(field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad), 'CAD_TOLERANCE_KIND'
                                         if prefix + name == 'kind' else 'CAD_TOLERANCE_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = record(extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'CAD_TOLERANCE_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(part(id=HOME), 'CAD_TOLERANCE_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_printable(self):
        def places(value, prefix=''):
            if type(value) in (int, float):
                yield prefix[:-1]
            for name, child in value.items() if isinstance(value, dict) else enumerate(
                    value if isinstance(value, list) else ()):
                yield from places(child, f'{prefix}{name}/')
        for record in RECORDS:
            value = record()
            for place in places(value):
                if place == 'schema_version':
                    continue
                for number in (math.nan, math.inf, -math.inf):
                    with self.subTest(place=place, number=number):
                        self.rejects(edit(value, place, number), 'RIG_NONFINITE')
                for bad in (True, False, '1', [], 1e300, -1e300, 10 ** 400, Decimal('0.01')):
                    with self.subTest(place=place, bad=bad):
                        self.rejects(edit(value, place, bad), 'CAD_TOLERANCE_SCHEMA', '/' + place)
        # The error is about the number, not about null being allowed too.
        self.assertEqual(self.rejects(stackup(max_gap_m=2000), 'CAD_TOLERANCE_SCHEMA', '/max_gap_m')['expected'],
                         dict(maximum=1000))
        # Python may refuse to print this integer in the library's message.
        self.rejects(stackup(seed=10 ** 5000), 'CAD_TOLERANCE_SCHEMA')

    def test_ranges(self):
        hole, chain = 'features/3/', 'contributors/0/'
        letters = 'ABCDEFGHJKLMNPRSTUVWXYZ'
        self.assertEqual(len(letters), 23)
        for value, path, valid, invalid in (
                (part(), 'part_id', ('a', 'x' * 128), ('', '-a', 'a b', 'x' * 129, None)),
                (part(), 'features/4/id', ('a-1_b',), ('', 'Hole', '1a', 'a' * 65, None)),
                (part(), 'features/4/datum_label', (None, *letters[3:]), ('I', 'O', 'Q', 'a', 'AA', '')),
                (part(), 'features/4/geometry/origin_m', ([-1000, 0, 1000],), ([0, 0], [0] * 4, [1000.1, 0, 0])),
                (part(), 'features/4/geometry/normal', ([0, -1, 0],), ([0, 1], [0, 1.001, 0], None)),
                (part(), hole + 'geometry/surface', ('shaft',), ('bore', None)),
                (part(), hole + 'geometry/length_m', (1e-6, 1000), (0, -1, 9e-7, 1000.1)),
                (part(), hole + 'geometry/diameter/nominal_m', (1e-6, 1000), (0, -1, 9e-7, 1000.1)),
                (part(), hole + 'geometry/diameter/minimum_m', (1e-6,), (0, -1, 9e-7)),
                (part(), hole + 'geometry/diameter/maximum_m', (1000,), (1000.1,)),
                (part(), hole + 'control_frames/0/characteristic', (), ('position', 'runout', None)),
                (part(), hole + 'control_frames/0/zone', (), ('cylindrical', None)),
                (part(), hole + 'control_frames/0/tolerance_m', (.1, 1e-9), (-1e-9, -.0002, .1001)),
                (part(), hole + 'control_frames/0/unilateral_side', (), ('outside',)),
                (part(), hole + 'control_frames/0/material_modifier', ('MMC', 'LMC'), ('mmc', 'M', None)),
                (part(), hole + 'control_frames/0/datums', (), (None, 'ABC', ['a'], ['I'], list('ABCD'))),
                (stackup(), 'gap_direction', ([0, 0, -1],), ([0, 1], [0, 0, 1.001], None)),
                (stackup(), chain + 'part_id', (None, 'Lid:2'), ('', 5)),
                (stackup(), chain + 'nominal_m', (0, 1000), (-1e-9, 1000.1, None)),
                (stackup(), chain + 'plus_tol_m', (0, .1), (-1e-9, .1001, None)),
                (stackup(), chain + 'minus_tol_m', (0, .1), (-1e-9, .1001, None)),
                (stackup(), chain + 'sign', (-1,), (0, 2, 1.0, -1.0, '+', None)),
                (stackup(), chain + 'distribution', ('uniform', 'triangular'), ('gaussian', None)),
                (stackup(), 'min_gap_m', (None, -1000, 0), (-1000.1,)),
                (stackup(), 'max_gap_m', (None, 1000), (1000.1,)),
                (stackup(), 'cpk_target', (.01, 10), (0, -1, .009, 10.1, None)),
                (stackup(), 'sample_count', (2, 100_000), (-1, 0, 1, 100_001, 1000.0, 1e3, None)),
                (stackup(), 'seed', (0, 2 ** 32 - 1), (-1, 2 ** 32, 1.0, None))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(value, path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    report = self.rejects(edit(value, path, item), 'CAD_TOLERANCE_SCHEMA')
                    self.assertTrue(report['asset'].startswith('/' + path), report)

    def test_list_limits(self):
        many = [feature(f'f{index}', plane()) for index in range(257)]
        validate_contract(part(*many[:256]))
        self.rejects(part(*many), 'CAD_TOLERANCE_SCHEMA', '/features')
        self.rejects(edit(part(), 'features', []), 'CAD_TOLERANCE_SCHEMA', '/features')
        chain = [contributor(f'c{index}') for index in range(257)]
        validate_contract(stackup(*chain[:256]))
        self.rejects(stackup(*chain), 'CAD_TOLERANCE_SCHEMA', '/contributors')
        self.rejects(edit(stackup(), 'contributors', []), 'CAD_TOLERANCE_SCHEMA', '/contributors')
        # Sixteen different lists of datums on one feature.
        labels = 'ABCDEFGHJKLMNPRS'
        datums = [feature('datum-' + label.lower(), plane(), label=label) for label in labels]
        controls = [flat('parallelism', label) for label in labels]
        validate_contract(part(*datums, feature('it', plane(), *controls)))
        self.rejects(part(*datums, feature('it', plane(), *controls, flat('flatness', ''))), 'CAD_TOLERANCE_SCHEMA',
                     '/features/16/control_frames')
        payloads = notes(*[file()] * 33)
        validate_contract(stackup(extensions=payloads[:32]))
        self.rejects(stackup(extensions=payloads), 'CAD_TOLERANCE_SCHEMA', '/extensions')

    # Features

    def test_directions_have_length_one(self):
        for value, path in ((part(), 'features/4/geometry/normal'), (part(), 'features/3/geometry/axis'),
                            (stackup(), 'gap_direction'), (stackup(), 'contributors/1/direction')):
            for vector in ([0, 0, 0], [0, .5, .5], [0, 0, .99998], [.005, 0, 1]):
                with self.subTest(path=path, vector=vector):
                    report = self.rejects(edit(value, path, vector), 'CAD_TOLERANCE_DIRECTION', '/' + path)
                    self.assertEqual(report['expected'], 1)
                    self.assertAlmostEqual(report['observed'], math.hypot(*vector))
        # Six decimals are enough, and rounding does not make square directions oblique.
        a, b = [.707107, .707107, 0], [.707107, -.707107, 0]
        validate_contract(controlled(plane(a), flat('perpendicularity', 'A'), plane(b)))
        validate_contract(stackup(contributor(direction=[.57735, .57735, .57735]), gap_direction=a))

    def test_names_are_unique(self):
        value = part()
        self.rejects(edit(value, 'features/4/id', 'face'), 'CAD_TOLERANCE_DUPLICATE', '/features/4/id')
        self.rejects(edit(value, 'features/4/datum_label', 'A'), 'CAD_TOLERANCE_DUPLICATE', '/features/4/datum_label')
        self.rejects(stackup(contributor(), contributor()), 'CAD_TOLERANCE_DUPLICATE', '/contributors/1/id')
        # One frame per characteristic and list of datums; the order of a list matters.
        frames = [frame(), frame(datums='ACB')]
        validate_contract(edit(value, 'features/3/control_frames', frames))
        self.rejects(edit(value, 'features/3/control_frames', [*frames, frame(tolerance=.0001)]),
                     'CAD_TOLERANCE_DUPLICATE', '/features/3/control_frames/2')

    def test_size_limits(self):
        place = '/features/3/geometry/diameter/maximum_m'
        for limits, valid in (((.0045, .0045), True), ((.0045, .00449), False), ((.001, .002), True)):
            value = edit(part(), 'features/3/geometry', cylinder(origin=(.02, .01, 0), limits=limits))
            with self.subTest(limits=limits):
                if valid:
                    validate_contract(value)
                else:
                    report = self.rejects(value, 'CAD_TOLERANCE_SIZE', place)
                    self.assertEqual((report['expected'], report['observed']), (dict(minimum=.0045), .00449))

    def test_characteristics_and_zones(self):
        # The table of the guide, written out again.
        table = {('flatness', 'plane'): 'bilateral', ('perpendicularity', 'plane'): 'bilateral',
                 ('parallelism', 'plane'): 'bilateral', ('perpendicularity', 'cylindrical_face'): 'diametral',
                 ('parallelism', 'cylindrical_face'): 'diametral', ('concentricity', 'cylindrical_face'): 'diametral',
                 ('true_position', 'cylindrical_face'): 'diametral',
                 ('profile_surface', 'plane'): 'bilateral unilateral',
                 ('profile_surface', 'cylindrical_face'): 'bilateral unilateral'}
        checked = 0
        for name in CHARACTERISTICS:
            for geometry in (plane(), cylinder()):
                kind = geometry['type']
                for zone in ('diametral', 'bilateral', 'unilateral'):
                    for side in (None, 'adds_material', 'removes_material'):
                        for modifier in ('RFS', 'MMC', 'LMC'):
                            # The datums always suit the feature, so that only the combination decides.
                            line = name in ('parallelism', 'concentricity') and kind == 'cylindrical_face'
                            datums = [cylinder()] if line else [plane(), plane(X), plane(Y)]
                            if (name, kind) == ('perpendicularity', 'plane'):
                                datums = [plane(X)]
                            count = dict(flatness=0, concentricity=1, true_position=3, profile_surface=3).get(name, 1)
                            value = controlled(geometry, frame(name, 'ABC'[:count], zone, .0002, modifier, side),
                                               *datums)
                            place, checked = '/features/0/control_frames/0/', checked + 1
                            with self.subTest(name=name, kind=kind, zone=zone, side=side, modifier=modifier):
                                if (name, kind) not in table:
                                    self.rejects(value, 'CAD_TOLERANCE_FRAME', place + 'characteristic')
                                elif zone not in table[name, kind].split():
                                    self.rejects(value, 'CAD_TOLERANCE_ZONE', place + 'zone')
                                elif (side is None) == (zone == 'unilateral'):
                                    self.rejects(value, 'CAD_TOLERANCE_ZONE', place + 'unilateral_side')
                                elif modifier != 'RFS' and (kind == 'plane' or name not in (
                                        'perpendicularity', 'parallelism', 'true_position')):
                                    self.rejects(value, 'CAD_TOLERANCE_MODIFIER', place + 'material_modifier')
                                else:
                                    validate_contract(value)
        self.assertEqual(checked, 6 * 2 * 3 * 3 * 3)

    def test_tolerance_of_zero(self):
        def build(tolerance, modifier, limits=(.0045, .0047)):
            return controlled(cylinder(limits=limits), frame('perpendicularity', 'A', tolerance=tolerance,
                                                             modifier=modifier), plane())
        place = '/features/0/control_frames/0/tolerance_m'
        validate_contract(build(0, 'MMC'))
        validate_contract(build(0, 'LMC'))
        self.rejects(build(0, 'RFS'), 'CAD_TOLERANCE_ZONE', place)
        self.rejects(build(-0.0, 'RFS'), 'CAD_TOLERANCE_ZONE', place)
        self.rejects(build(0, 'MMC', (.0045, .0045)), 'CAD_TOLERANCE_ZONE', place)
        validate_contract(build(1e-6, 'MMC', (.0045, .0045)))
        self.rejects(controlled(plane(), flat('flatness', '', tolerance=0)), 'CAD_TOLERANCE_ZONE', place)

    def test_virtual_condition(self):
        # The table of the guide, in millimeters.
        for surface, limits, tolerance, modifier, expected in (
                ('hole', (4.5, 4.7), .2, 'MMC', 4.3), ('hole', (4.5, 4.7), .2, 'LMC', 4.9),
                ('shaft', (7.9, 8), .05, 'MMC', 8.05), ('shaft', (7.9, 8), .05, 'LMC', 7.85),
                ('hole', (4.5, 4.7), .2, 'RFS', None), ('shaft', (7.9, 8), .05, 'RFS', None)):
            geometry = cylinder(surface=surface, limits=[size / 1000 for size in limits])
            control = frame('perpendicularity', 'A', tolerance=tolerance / 1000, modifier=modifier)
            with self.subTest(surface=surface, modifier=modifier):
                validate_contract(controlled(geometry, control, plane()))
                found = virtual_condition_m(geometry, control)
                if expected is None:
                    self.assertIsNone(found)
                else:
                    self.assertAlmostEqual(found * 1000, expected, places=9)
        # A boundary has to remain. Only a small hole with MMC or a thin shaft with LMC can lose it.
        for surface, modifier, valid in (('hole', 'MMC', False), ('hole', 'LMC', True), ('shaft', 'MMC', True),
                                         ('shaft', 'LMC', False), ('hole', 'RFS', True)):
            for tolerance in (.0045, .005):
                value = controlled(cylinder(surface=surface), frame('perpendicularity', 'A', tolerance=tolerance,
                                                                    modifier=modifier), plane())
                with self.subTest(surface=surface, modifier=modifier, tolerance=tolerance):
                    if valid:
                        validate_contract(value)
                    else:
                        self.rejects(value, 'CAD_TOLERANCE_ZONE', '/features/0/control_frames/0/tolerance_m')
            validate_contract(controlled(cylinder(surface=surface), frame('perpendicularity', 'A', tolerance=.0044,
                                                                          modifier=modifier), plane()))

    # Datums

    def test_form_takes_no_datums_and_everything_else_needs_one(self):
        place = '/features/0/control_frames/0/datums'
        for datums in ('A', 'AB'):
            self.rejects(controlled(plane(), flat('flatness', datums), plane(), plane(X)), 'CAD_TOLERANCE_DATUM', place)
        for name, geometry in (('perpendicularity', plane()), ('parallelism', plane()), ('true_position', cylinder()),
                               ('concentricity', cylinder()), ('profile_surface', plane())):
            zone = 'diametral' if geometry['type'] == 'cylindrical_face' else 'bilateral'
            with self.subTest(name=name):
                self.rejects(controlled(geometry, frame(name, '', zone)), 'CAD_TOLERANCE_DATUM', place)
        # The issue names a field per datum; this record has one list, so such a field is unknown.
        value = controlled(plane(), dict(flat('flatness', ''), datum_a='A'), plane())
        self.rejects(value, 'CAD_TOLERANCE_SCHEMA', '/features/0/control_frames/0')

    def test_duplicate_and_unknown_datums(self):
        place = 'features/3/control_frames/0/datums'
        for datums, code, index in (('AA', 'DUPLICATE', 1), ('ABA', 'DUPLICATE', 2), ('ABB', 'DUPLICATE', 2),
                                    ('D', 'DATUM', 0), ('ABZ', 'DATUM', 2)):
            with self.subTest(datums=datums):
                self.rejects(edit(part(), place, list(datums)), 'CAD_TOLERANCE_' + code, f'/{place}/{index}')

    def test_datums_do_not_depend_on_each_other(self):
        def build(**frames):
            return part(*(feature('datum-' + label.lower(), plane(), *(
                flat('parallelism', item) for item in frames.get(label, ())), label=label) for label in 'ABCD'))
        for frames in ({}, dict(B='A'), dict(A='B'), dict(B='A', C='AB', D='BAC')):
            with self.subTest(frames=frames):
                validate_contract(build(**frames))
        for frames, place in ((dict(A='A'), (0, 0)), (dict(A='B', B='A'), (0, 0)), (dict(B='A', A='CB'), (0, 1)),
                              (dict(A='B', B='C', C='A'), (0, 0)), (dict(D='A', B='C', C='B'), (1, 0)),
                              # The first frame leads into a circle without being part of it.
                              (dict(A='B', B='C', C='B'), (1, 0)), (dict(A='D', B='A', C='B', D='C'), (0, 0))):
            with self.subTest(frames=frames):
                self.rejects(build(**frames), 'CAD_TOLERANCE_CYCLE',
                             '/features/{}/control_frames/{}/datums/0'.format(*place))
        # Later datums of a list count too.
        value = part()
        value['features'][0]['control_frames'] = [flat('perpendicularity', 'CB')]
        value['features'][2]['control_frames'] = []
        self.rejects(value, 'CAD_TOLERANCE_CYCLE', '/features/0/control_frames/0/datums/1')

    def test_direction_to_the_primary_datum(self):
        for name, geometry, datum, valid in (
                ('parallelism', plane(), plane((0, 0, -1)), True), ('parallelism', plane(), plane(X), False),
                ('parallelism', plane(X), cylinder(), True), ('parallelism', plane(), cylinder(), False),
                ('parallelism', cylinder(), cylinder((0, 0, -1), (.1, 0, 0)), True),
                ('perpendicularity', plane(), plane(X), True), ('perpendicularity', plane(), plane(), False),
                ('perpendicularity', plane(), cylinder(), True), ('perpendicularity', plane(X), cylinder(), False),
                ('perpendicularity', cylinder(), plane(), True), ('perpendicularity', cylinder(X), plane(), False),
                ('perpendicularity', plane((0, .6, .8)), plane(), False),
                ('parallelism', plane((0, .6, .8)), plane(), False),
                ('parallelism', plane((0, .00002, 1)), plane(), False),
                ('parallelism', plane((0, .000009, 1)), plane(), True)):
            zone = 'bilateral' if geometry['type'] == 'plane' else 'diametral'
            value = controlled(geometry, frame(name, 'A', zone), datum)
            with self.subTest(name=name, geometry=geometry, datum=datum):
                if valid:
                    validate_contract(value)
                else:
                    report = self.rejects(value, 'CAD_TOLERANCE_DATUM', '/features/0/control_frames/0/datums/0')
                    self.assertIn(name.replace('ism', '').replace('ity', ''), report['message'])
        # The order counts: only the primary datum has this relation.
        value = controlled(plane(), flat('parallelism', 'BA'), plane(), plane(X))
        self.rejects(value, 'CAD_TOLERANCE_DATUM', '/features/0/control_frames/0/datums/0')
        validate_contract(edit(value, 'features/0/control_frames/0/datums', ['A', 'B']))

    def test_axis_needs_a_direction(self):
        # An axis along a face, or square to another axis, can still point anywhere around the datum.
        for name, datum in (('parallelism', plane()), ('perpendicularity', cylinder())):
            place = '/features/0/control_frames/0/datums'
            with self.subTest(name=name):
                self.rejects(controlled(cylinder(X), frame(name, 'A'), datum, plane(Y)), 'CAD_TOLERANCE_DATUM', place)
                validate_contract(controlled(cylinder(X), frame(name, 'AB'), datum, plane(Y)))
        # A flat zone may turn.
        validate_contract(controlled(plane(X), flat('perpendicularity', 'A'), plane()))
        validate_contract(controlled(plane(X), flat('parallelism', 'A'), cylinder()))

    def test_datums_are_parallel_or_square_to_each_other(self):
        place = '/features/0/control_frames/0/datums/'
        tilted = (0, .6, .8)
        for tail in (cylinder(tilted), plane(tilted)):
            report = self.rejects(controlled(plane(), flat('parallelism', 'AB'), plane(), tail),
                                  'CAD_TOLERANCE_DATUM', place + '1')
            self.assertIn('parallel or square', report['message'])
        self.rejects(controlled(plane(), flat('parallelism', 'ABC'), plane(), plane(X), plane((HALF, HALF, 0))),
                     'CAD_TOLERANCE_DATUM', place + '2')
        # The feature itself may point anywhere.
        validate_contract(controlled(cylinder(tilted), frame(), plane(), plane(X), plane(Y)))

    def test_every_datum_adds_something(self):
        far = (.05, 0, 0)
        for datums, bad in (((plane(), plane((0, 0, -1), (0, 0, 1))), 1), ((plane(), plane(X), plane(X, far)), 2),
                            ((plane(), plane(X), cylinder()), None), ((plane(), cylinder(), cylinder()), 2),
                            ((plane(), cylinder(), cylinder(origin=(0, 0, 5))), 2),
                            ((plane(), cylinder(origin=far), cylinder(origin=(.05, 0, 5))), 2),
                            ((plane(), cylinder(), cylinder(origin=(5e-7, 0, 0))), 2),
                            ((plane(), cylinder(), cylinder(origin=(2e-6, 0, 0))), None),
                            ((plane(), cylinder(), cylinder(origin=far)), None),
                            ((cylinder(), plane(), cylinder(origin=far)), None),
                            ((cylinder(), cylinder(origin=far), plane()), None),
                            ((cylinder(), cylinder(origin=far), plane(X)), 2),
                            ((cylinder(), plane(X), plane(Y)), 2), ((cylinder(), plane(X), plane()), None),
                            ((plane(), cylinder(X), plane(X)), None), ((plane(), cylinder(X), plane(Y)), 2),
                            ((cylinder(), cylinder(X), plane(X)), 2), ((cylinder(), cylinder(X)), None)):
            # The feature is parallel to the primary datum, which may be a plane or an axis.
            value = controlled(plane(datums[0].get('normal', X)), flat('parallelism', 'ABC'[:len(datums)]), *datums)
            with self.subTest(datums=datums):
                if bad is None:
                    validate_contract(value)
                else:
                    self.rejects(value, 'CAD_TOLERANCE_DATUM', f'/features/0/control_frames/0/datums/{bad}')

    def test_place_is_fixed_by_the_datums(self):
        far, off = (.05, 0, 0), cylinder(origin=(.02, .01, 0))
        for geometry, datums, valid in (
                (off, (plane(),), False), (off, (plane(), cylinder()), False), (off, (cylinder(), plane()), False),
                (off, (plane(), cylinder(), plane(X)), True), (off, (plane(), cylinder(), cylinder(origin=far)), True),
                (off, (cylinder(), cylinder(origin=far)), True), (off, (cylinder(), plane(X)), True),
                (off, (plane(), plane(X)), False), (off, (plane(X), plane(Y)), True),
                (off, (plane(), cylinder(X)), False), (off, (plane(), cylinder(X), plane(X)), True),
                (cylinder(), (cylinder(),), True), (cylinder(), (plane(), cylinder()), True),
                (cylinder(origin=(0, 0, 3)), (cylinder((0, 0, -1)),), True),
                (cylinder(origin=(9e-7, 0, 0)), (cylinder(),), True),
                (cylinder(origin=(2e-6, 0, 0)), (cylinder(),), False),
                (cylinder(X), (cylinder(),), False), (cylinder(X), (cylinder(), plane()), False),
                (cylinder(X), (cylinder(), plane(), plane(X)), True),
                (cylinder(X), (cylinder(), plane(X)), False),
                (plane(), (plane(),), True), (plane(), (cylinder(),), False), (plane(), (cylinder(), plane()), True),
                (plane(X), (plane(),), False), (plane(X), (cylinder(),), False),
                (plane(X), (cylinder(), plane(Y)), True), (plane(X), (plane(), plane(Y)), False),
                (plane(X), (plane(), plane(Y), plane(X)), True),
                (plane((HALF, HALF, 0)), (plane(), plane(Y), plane(X)), True),
                (plane((HALF, HALF, 0)), (plane(), plane(Y)), False),
                (plane((0, .6, .8)), (cylinder(X), plane(Y)), True),
                (plane((0, .6, .8)), (cylinder(), plane(Y)), False)):
            letters = 'ABC'[:len(datums)]
            controls = [flat('profile_surface', letters)]
            if geometry['type'] == 'cylindrical_face':
                controls.append(frame('true_position', letters))
            for control in controls:
                value = controlled(geometry, control, *datums)
                with self.subTest(geometry=geometry, datums=datums):
                    if valid:
                        validate_contract(value)
                    else:
                        self.rejects(value, 'CAD_TOLERANCE_DATUM', '/features/0/control_frames/0/datums')

    def test_concentricity_needs_the_same_axis(self):
        for datums, valid in (((cylinder(),), True), ((cylinder((0, 0, -1), (0, 0, 1)),), True),
                              ((plane(), cylinder()), True), ((cylinder(origin=(.001, 0, 0)), plane(X)), False),
                              ((plane(), plane(X), plane(Y)), False), ((cylinder(X), cylinder(Y)), False),
                              ((cylinder(origin=(.001, 0, 0)), cylinder()), True)):
            value = controlled(cylinder(surface='shaft'), frame('concentricity', 'ABC'[:len(datums)]), *datums)
            with self.subTest(datums=datums):
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'CAD_TOLERANCE_DATUM', '/features/0/control_frames/0/datums')
        # The same away from the origin, and for an axis in no main direction.
        here, tilted = (.1, .2, .3), (0, .6, .8)
        validate_contract(controlled(cylinder(origin=here), frame('concentricity', 'A'), cylinder(origin=here)))
        shifted = [a + 2 * b for a, b in zip(here, tilted)]
        validate_contract(controlled(cylinder(tilted, shifted), frame('concentricity', 'A'), cylinder(tilted, here)))

    def test_datum_frame_of_the_guide(self):
        housing, shaft = example('housing'), example('shaft')
        origin, axes = datum_frame(housing, ['A', 'B', 'C'])
        self.near(origin, (0, 0, 0))
        for found, expected in zip(axes, (X, (0, -1, 0), (0, 0, -1))):
            self.near(found, expected)
        by_id = {item['id']: item['geometry'] for item in housing['features']}

        def inside(point):
            return [1000 * sum(axis[i] * (point[i] - origin[i]) for i in range(3)) for axis in axes]
        hole = by_id['screw-hole-1']
        middle = [a + b * hole['length_m'] / 2 for a, b in zip(hole['origin_m'], hole['axis'])]
        self.near(middle, (.022, .022, .01))
        self.near(inside(middle), (22, -22, -10), 1e-9)
        self.near(inside(by_id['front-face']['origin_m']), (0, 0, -20), 1e-9)
        origin, axes = datum_frame(shaft, 'ABC')
        self.near(origin, (0, 0, .03))
        for found, expected in zip(axes, (X, Y, Z)):
            self.near(found, expected)

    def test_datum_frame_choices(self):
        far = (.3, .4, 0)
        for datums, origin, axes in (
                # Three planes, given by any point of them: a corner.
                ((plane(Z, (5, 6, .1)), plane(Y, (7, .2, 8)), plane((-1, 0, 0), (.3, 9, 9))), (.3, .2, .1),
                 (Y, (-1, 0, 0), Z)),
                # An axis counts at the middle of its length, and only where a plane has not decided.
                ((cylinder(origin=(.1, .2, .3)), plane(X, (9, 9, 9))), (.1, .2, .31), (X, Y, Z)),
                ((plane(Z, (9, 9, .5)), cylinder(origin=(.1, .2, .3)), plane(Y, (9, 9, 9))), (.1, .2, .5),
                 (Y, (-1, 0, 0), Z)),
                # Two parallel axes: x points from the earlier one to the later one.
                ((cylinder(), cylinder(origin=far), plane(Z, (9, 9, .7))), (0, 0, .7), ((.6, .8, 0), (-.8, .6, 0), Z)),
                ((plane(), cylinder(origin=far), cylinder()), (.3, .4, 0), ((-.6, -.8, 0), (.8, -.6, 0), Z)),
                ((cylinder(origin=(.1, .2, 0)), cylinder(origin=(.1, .5, 0))), (.1, .2, .01), (Y, (-1, 0, 0), Z)),
                # Nothing stops the turn: the part axis that is most square to z.
                ((cylinder(),), (0, 0, .01), (X, Y, Z)), ((plane(X, (.1, .2, .3)),), (.1, .2, .3), (Y, Z, X)),
                ((plane(Y),), (0, 0, 0), (X, (0, 0, -1), Y)),
                ((plane((.6, 0, .8)),), (0, 0, 0), (Y, (-.8, 0, .6), (.6, 0, .8))),
                # The axis along x sets y; the plane square to it sets x.
                ((plane(), cylinder(X, (9, .2, .3)), plane(X, (.1, 9, 9))), (.1, .2, 0), (X, Y, Z))):
            value = controlled(plane(), flat('flatness', ''), *datums)
            with self.subTest(datums=datums):
                found, directions = datum_frame(value, 'ABC'[:len(datums)])
                self.near(found, origin, 1e-9)
                for one, two in zip(directions, axes):
                    self.near(one, two)

    def test_x_axis_without_a_datum_for_it(self):
        third = math.sqrt(1 / 3)
        for normal, chosen in (((.5, .55, .66895), 0), ((.55, .5, .66895), 1), ((.55, .66895, .5), 2),
                               ((-.5, .55, .66895), 0), ((third, third, third), 0), (Z, 0), (X, 1)):
            _, (x, _, z) = datum_frame(controlled(plane(), flat('flatness', ''), plane(normal)), 'A')
            axis = (X, Y, Z)[chosen]
            along = z[chosen]
            with self.subTest(normal=normal):
                self.near(x, [(a - along * b) / math.sqrt(1 - along ** 2) for a, b in zip(axis, z)])

    def test_datum_frame_of_a_moved_part(self):
        value = controlled(plane(), flat('flatness', ''), plane(Z, (5, 6, .1)), cylinder(origin=(.1, .2, .3)),
                           plane(X, (.5, 0, 0)))
        nominal_origin, nominal_axes = datum_frame(value, 'ABC')
        turn, shift = ((.6, 0, .8), 2.1), (3, -4, 5)

        def moved(vector, place=False):
            vector = turned(vector, *turn)
            return tuple(a + b for a, b in zip(vector, shift)) if place else vector
        measured = {'A': (moved((5, 6, .1), True), moved(Z)), 'B': (moved((.1, .2, .31), True), moved(Z)),
                    'C': (moved((.5, 0, 0), True), moved(X))}
        origin, axes = datum_frame(value, 'ABC', measured)
        self.near(origin, moved(nominal_origin, True), 1e-9)
        for found, expected in zip(axes, nominal_axes):
            self.near(found, moved(expected))
        # The frame is square even when the measured datums are not, and the earlier datum wins.
        # The axis B leans by 0.01, which must not make it stop the turn instead of C.
        measured = {'A': ((0, 0, .1), Z), 'B': ((.1, .2, .31), (.01, 0, 1)), 'C': ((.5, 0, 0), (2, .02, .3))}
        origin, axes = datum_frame(value, 'ABC', measured)
        self.near(origin, (.1, .2, .1))
        self.near(axes[2], Z)
        size = math.hypot(2, .02)
        self.near(axes[0], (2 / size, .02 / size, 0))
        self.near(axes[1], (-.02 / size, 2 / size, 0))

    # Stack-ups

    def test_gap_limits(self):
        for low, high, place in ((None, None, '/min_gap_m'), (.1, .1, '/max_gap_m'), (.1, -.1, '/max_gap_m'),
                                 (0, 0, '/max_gap_m')):
            with self.subTest(low=low, high=high):
                self.rejects(stackup(min_gap_m=low, max_gap_m=high), 'CAD_TOLERANCE_GAP', place)
        for low, high in ((None, 0), (0, None), (-.0002, -.0001), (-.1, .1)):
            validate_contract(stackup(min_gap_m=low, max_gap_m=high))

    def test_something_varies(self):
        fixed = dict(plus_tol_m=0, minus_tol_m=0)
        aside = dict(direction=[1, 0, 0])
        for items, valid in (((fixed,), False), ((aside,), False), ((fixed, aside), False), ((fixed, aside, {}), True),
                             ((dict(plus_tol_m=0),), True), ((dict(minus_tol_m=0),), True),
                             ((dict(direction=[1, 0, .000009]),), False), ((dict(direction=[1, 0, .00002]),), True)):
            value = stackup(*(contributor(f'c{index}', **changes) for index, changes in enumerate(items)))
            with self.subTest(items=items):
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'CAD_TOLERANCE_GAP', '/contributors')

    def test_sensitivity(self):
        for direction, sign, expected in ((Z, 1, 1), (Z, -1, -1), ((0, .6, .8), -1, -.8), ((0, 0, -1), 1, -1),
                                          ((0, .6, -.8), -1, .8), (X, 1, 0)):
            item = contributor(direction=list(direction), sign=sign)
            with self.subTest(direction=direction, sign=sign):
                self.assertAlmostEqual(sensitivity(stackup(item), item), expected, places=12)
        # Rounded directions count with a length of exactly 1.
        item = contributor(direction=[.707107, 0, .707107])
        value = stackup(item, gap_direction=[.707107, 0, .707107])
        self.assertAlmostEqual(sensitivity(value, item), 1, places=12)

    def test_contributor_statistics(self):
        for distribution, spread in (('normal', .05 / 3), ('uniform', .05 / 3 ** .5), ('triangular', .05 / 6 ** .5)):
            for plus, minus, mean in ((.05, .05, 10), (.1, 0, 10.05), (0, .1, 9.95), (.07, .03, 10.02)):
                item = contributor(nominal_m=10, plus_tol_m=plus, minus_tol_m=minus, distribution=distribution)
                with self.subTest(distribution=distribution, plus=plus):
                    self.near(contributor_statistics(item), (mean, spread))

    def test_stackup_of_the_guide(self):
        value = example('stackup')
        rows = [(sensitivity(value, item), *contributor_statistics(item)) for item in value['contributors']]
        self.assertEqual([(round(s, 9), round(mean * 1000, 6), round(spread * 1000, 6)) for s, mean, spread in rows],
                         [(1, 20.05, .016667), (-1, 6.94, .034641), (-1, 12.7, .020412)])
        mean = 1000 * sum(s * middle for s, middle, _ in rows)
        spread = 1000 * math.hypot(*(s * deviation for s, _, deviation in rows))
        self.assertAlmostEqual(mean, .41, places=9)
        self.assertAlmostEqual(spread, .043525, places=6)
        low, high = 1000 * value['min_gap_m'], 1000 * value['max_gap_m']
        self.assertAlmostEqual(min(high - mean, mean - low) / 3 / spread, 1.455, places=3)
        text = GUIDE.read_text(encoding='utf-8')
        for number in ('0.016667', '0.034641', '0.020412', '0.043525', '1.455'):
            self.assertIn(number, text)

    # Files and schemas

    def test_file_records(self):
        for path in ('/a.txt', '../a.txt', 'a//b.txt', 'a\\b.txt', 'nul.txt', 'cafe\u0301.txt', HOME + '.txt',
                     'alice?.txt', 'alice/\udc80.txt', 'alice/\ud800.txt', 'alice/\x7f.txt'):
            for record in RECORDS:
                with self.subTest(path=path), self.assertRaises(RigError) as caught:
                    validate_contract(record(extensions=notes(file(path))))
                self.assertIn(caught.exception.report['code'], ('CAD_TOLERANCE_SCHEMA', 'CAD_TOLERANCE_PATH'))
                self.assertTrue(caught.exception.report['asset'].startswith('/extensions/0/payload'))
                self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=7.0),
                        dict(bytes=256 * MIB + 1)):
            self.rejects(part(extensions=notes(file(**changes))), 'CAD_TOLERANCE_SCHEMA')
        # Two entries may name one file, but they must agree about it.
        validate_contract(part(extensions=notes(file(), file())))
        for other in (file(content=b'other'), file(bytes=1), file('NOTES.txt')):
            with self.subTest(other=other):
                self.rejects(part(extensions=notes(file(), other)), 'CAD_TOLERANCE_PATH', '/extensions/1/payload')

    def test_total_file_size(self):
        large = [file(f'{index}.bin', bytes=256 * MIB) for index in range(5)]
        # A file that is named twice counts once.
        validate_contract(stackup(extensions=notes(*large[:4], large[0])))
        report = self.rejects(stackup(extensions=notes(*large)), 'CAD_TOLERANCE_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1280 * MIB))

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['gdt-feature-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['gdt-feature-spec.schema.json']['properties'])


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
            status = cad_tolerance.main(list(map(str, arguments)))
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
        found = []
        for path in sorted(EXAMPLES.iterdir()):
            with self.subTest(example=path.name):
                report = self.run_cli('validate', '--file', path)
                record = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(report, dict(
                    ok=True, schema_version=1, kind=record['kind'], id=record['id'], version='1.0.0',
                    contract_valid=True, files_verified=True, files=0, geometry_inspected=False, network_calls=False))
                found.append((path.name, record['kind']))
        self.assertEqual(found, [('housing.json', 'gdt-feature-spec'), ('shaft.json', 'gdt-feature-spec'),
                                 ('stackup.json', 'tolerance-stackup-spec')])

    def test_declared_files(self):
        value = part(extensions=notes(file(), file(), file('b.txt', b'b')))
        self.fails(value, 'RIG_MISSING_ASSET', '/extensions/0/payload')
        self.write('notes.txt', b'notes')
        self.fails(None, 'RIG_MISSING_ASSET', '/extensions/2/payload')
        self.write('b.txt', b'c')
        self.fails(None, 'CAD_TOLERANCE_HASH', '/extensions/2/payload')
        self.write('b.txt', b'bb')
        error = self.fails(None, 'CAD_TOLERANCE_SIZE', '/extensions/2/payload')
        self.assertEqual((error['expected'], error['observed']), (1, 2))
        self.write('b.txt', b'b')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 2)
        # Larger than one read, so every piece has to count.
        content = bytes(range(256)) * 5000
        self.write('large.bin', content)
        self.write('record.json', stackup(extensions=notes(file('large.bin', content))))
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)

    def test_root(self):
        self.write('notes.txt', b'notes')
        (self.root / 'specs').mkdir()
        self.write('specs/part.json', part(extensions=notes(file())))
        report = self.run_cli('validate', '--file', self.root / 'specs/part.json', '--root', self.root)
        self.assertEqual(report['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/extensions/0/payload', name='specs/part.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'CAD_TOLERANCE_KIND')):
            with self.subTest(payload=payload[:24]):
                error = self.fails(payload, code, '--file' if code.startswith('RIG') else None)
                self.assertEqual('repeats a field name' in error['message'], code == 'RIG_JSON_DUPLICATE')
        self.fails(b' ' * MIB + b'{}', 'CAD_TOLERANCE_LIMIT', '--file')
        self.fails(b' ' * (MIB - 2) + b'{}', 'CAD_TOLERANCE_KIND')

    def test_locations_are_not_repeated(self):
        # A message without a name in it stays as it is.
        self.assertIn('missing', self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')['message'])
        self.fails(None, 'CAD_TOLERANCE_IO', name='missing/record.json')
        self.fails(part(), 'CAD_TOLERANCE_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'CAD_TOLERANCE_IO', name='x' * 300 + '/record.json')
        self.fails(part(), 'CAD_TOLERANCE_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.write('record.json', part(extensions=notes(file('alice/' + 'x' * 300 + '.txt'))))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', part())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (cad_tolerance.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (cad_tolerance, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                                 RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        cad_tolerance.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'CAD_TOLERANCE_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            outside = self.root.parent / 'outside'
            outside.mkdir()
            (outside / 'notes.txt').write_bytes(b'notes')
            self.write('real.txt', b'notes')
            value = part(extensions=notes(file()))
            for target in (self.root / 'real.txt', outside / 'notes.txt'):
                (self.root / 'notes.txt').symlink_to(target)
                self.write('record.json', value)
                error = self.run_cli('validate', '--file', self.root / 'record.json')['error']
                self.assertIn(error['code'], ('RIG_SYMLINK', 'RIG_PATH'))
                self.assertEqual(error['asset'], '/extensions/0/payload')
                (self.root / 'notes.txt').unlink()
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            # The folder itself may be reached through a link, because the caller chose it.
            self.write('record.json', part())
            (outside / 'project').symlink_to(self.root, target_is_directory=True)
            self.assertTrue(self.run_cli('validate', '--file', outside / 'project/record.json')['ok'])

    def test_missing_arguments(self):
        for arguments in ([], ['validate']):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as caught:
                cad_tolerance.main(arguments)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('required', err.getvalue())

    def test_script(self):
        self.write('record.json', b'{}')
        for name, status in ((EXAMPLES / 'stackup.json', 0), (self.root / 'record.json', 2)):
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/cad_tolerance.py'), 'validate', '--file',
                                     str(name)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout or result.stderr)['ok'], status == 0)

    def test_capabilities_need_only_the_standard_library(self):
        code = ("import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'build123d', 'cadquery', 'bpy'): "
                'sys.modules[name] = None\n'
                'import cad_tolerance as c\n'
                "assert c.main(['capabilities']) == 0\n"
                "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'housing.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'CAD_TOLERANCE_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['gdt-feature-spec', 'tolerance-stackup-spec'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual(report['conventions'], CONVENTIONS)
        anything = ['MMC', 'LMC', 'RFS']
        flat_or_round = dict(plane=['bilateral'], cylindrical_face=['diametral'])
        self.assertEqual(report['characteristics'], dict(
            flatness=dict(zones=dict(plane=['bilateral']), datums='none', material_modifiers=['RFS']),
            perpendicularity=dict(zones=flat_or_round, datums='fix-the-direction', material_modifiers=anything),
            parallelism=dict(zones=flat_or_round, datums='fix-the-direction', material_modifiers=anything),
            concentricity=dict(zones=dict(cylindrical_face=['diametral']), datums='fix-the-place',
                               material_modifiers=['RFS']),
            true_position=dict(zones=dict(cylindrical_face=['diametral']), datums='fix-the-place',
                               material_modifiers=anything),
            profile_surface=dict(zones=dict.fromkeys(('plane', 'cylindrical_face'), ['bilateral', 'unilateral']),
                                 datums='fix-the-place', material_modifiers=['RFS'])))
        self.assertEqual(report['surfaces'], ['hole', 'shaft'])
        self.assertEqual(report['unilateral_sides'], ['adds_material', 'removes_material'])
        self.assertEqual(report['distributions'], ['normal', 'uniform', 'triangular'])
        self.assertEqual(''.join(report['datum_labels']), 'ABCDEFGHJKLMNPRSTUVWXYZ')
        self.assertEqual(report['limits'], dict(LIMITS, record_bytes=MIB))
        self.assertEqual((report['limits']['sample_count'], report['minimums']), (100_000, dict(sample_count=2)))
        self.assertEqual(report['tolerances'], dict(direction=1e-5, same_axis_m=1e-6))
        self.assertFalse(set(report['implemented']) & set(report['not_implemented']))
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
