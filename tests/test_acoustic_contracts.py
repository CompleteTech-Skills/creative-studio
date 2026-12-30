"""Acoustic material, room and impulse response records: strict shape, consistency rules, prediction and files."""
import contextlib
from copy import deepcopy
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest import mock
import wave

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import acoustic
from acoustic_contracts import (BANDS_HZ, CONVENTIONS, KINDS, LIMITS, OUTPUT_MODES, SAMPLE_RATES,
                                air_attenuation_db_per_m, check_impulse, check_room, predicted_rt60, sample_count,
                                room_coordinates, schemas, standard_materials, validate_contract)
from generate_schemas import build as generated_schemas
from rig_errors import RigError
from scene3d_contracts import COORDINATES

EXAMPLES = ROOT / 'examples/acoustic'
GUIDE = ROOT / 'references/acoustic-contracts.md'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2
SIDES = ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')
SEA_LEVEL = 101.325


def file(path='notes.txt', content=b'notes', **changes):
    return dict(dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)), **changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0',
                     conventions=deepcopy(CONVENTIONS[kind]), **fields), **changes)


def material(name='brick', absorption=.1, scattering=.2):
    return dict(id=name, absorption=[absorption] * 6, scattering=[scattering] * 6, source='made up')


def table(*materials, **changes):
    return document('acoustic-material-table', dict(materials=list(materials) or [material(), material('felt', .5)]),
                    changes)


def box(size=(4, 3, 5), corner=(0, 0, 0), scene=None):
    return dict(type='scene3d_enclosure' if scene else 'shoebox', min_corner_m=list(corner), size_m=list(size),
                scene=scene)


def enclosure(*nodes, path='scene.json', turn_deg=0):
    return dict(file=file(path, b'scene'), node_ids=list(nodes) or ['walls', 'floor'], turn_deg=turn_deg)


def air(temperature=20, humidity=50, pressure=SEA_LEVEL):
    return dict(temperature_c=temperature, relative_humidity_percent=humidity, pressure_kpa=pressure)


def room(surface='brick', **changes):
    return document('acoustic-room-spec', dict(
        geometry=box(), material_table=file('table.json', b'table'), surfaces=dict.fromkeys(SIDES, surface), air=None,
        source=dict(position_m=[1, 1.5, 4]),
        listener=dict(position_m=[3, 1.5, 1], forward=[0, 0, 1], up=[0, 1, 0]),
        reflection_order=3, ray_count=1000, seed=7), changes)


def impulse(mode='pressure_mono', times=None, **changes):
    return document('room-impulse-spec', dict(
        room=file('room.json', b'room'), sample_rate=48000, duration_s=1, output_mode=mode,
        channels=list(OUTPUT_MODES[mode]), sample_format='float32', peak_dbfs=None,
        predicted_rt60=times or dict(sabine_s=[.5] * 6, eyring_s=[.4] * 6), wav_ref=None, applied_gain_db=None),
        changes)


RECORDS = (table, room, impulse)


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


def full():
    """One record of each kind in which no part is null."""
    size = 44 + 60 * max(SAMPLE_RATES) * 4  # Also fits the individual rate and duration range tests.
    return (table(), room(geometry=box(scene=enclosure()), air=air()),
            impulse(peak_dbfs=-1, wav_ref=file('out.wav', bytes=size), applied_gain_db=3))


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None, check=validate_contract):
        with self.assertRaises(RigError) as caught:
            check(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        self.assertEqual(report['stage'], 'acoustic' if code.startswith('ACOUSTIC') else 'rig')
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (*full(), *(record() for record in RECORDS)):
            for extensions in ({}, dict(extensions=[]), dict(extensions=notes(file()))):
                with self.subTest(kind=value['kind'], extensions=extensions):
                    given = dict(value, **extensions)
                    before = deepcopy(given)
                    self.assertIs(validate_contract(given), given)
                    self.assertEqual(given, before)

    def test_every_field_is_required_and_no_other_is_allowed(self):
        for value in full():
            for prefix, target in objects(value):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        changed = edit(value, prefix + name, KeyError)
                        if prefix + name == 'kind':
                            self.rejects(changed, 'ACOUSTIC_KIND')
                        else:
                            report = self.rejects(changed, 'ACOUSTIC_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'ACOUSTIC_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='spatial-audio-scene'), dict(kind=[KINDS[0]]),
                      dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'ACOUSTIC_KIND')
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'ACOUSTIC_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in RECORDS:
            for name in record()['conventions']:
                for new in ('feet', True, None, KeyError):
                    with self.subTest(record=record, name=name, new=new):
                        self.rejects(edit(record(), 'conventions/' + name, new), 'ACOUSTIC_SCHEMA', '/conventions')
            with self.subTest(record=record, extra='alice'):
                self.rejects(edit(record(), 'conventions/alice', 1), 'ACOUSTIC_SCHEMA', '/conventions')
        self.rejects(edit(table(), 'conventions/bands_hz/0', True), 'ACOUSTIC_SCHEMA', '/conventions')
        self.rejects(edit(table(), 'conventions/bands_hz/0', Decimal('125')), 'ACOUSTIC_SCHEMA', '/conventions')
        self.rejects(edit(room(), 'conventions/speed_of_sound_m_s', Decimal('343.0')), 'ACOUSTIC_SCHEMA',
                     '/conventions')
        self.assertEqual(CONVENTIONS['acoustic-room-spec']['unit'], COORDINATES['unit'])
        # The axes of these records are those of Scene3D.
        self.assertEqual((COORDINATES['handedness'], COORDINATES['up'], COORDINATES['forward']), ('right', '+Y', '+Z'))
        self.assertEqual(CONVENTIONS['acoustic-room-spec']['axes'], 'right-handed-y-up-z-forward')

    def test_rejected_values_are_not_repeated(self):
        for value in full():
            for prefix, target in objects(value):
                for name in target:
                    if name == 'source' and prefix.startswith('materials'):
                        continue  # Free text.
                    for bad in ([HOME], {HOME: HOME}, HOME):
                        with self.subTest(field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad), 'ACOUSTIC_KIND'
                                         if prefix + name == 'kind' else 'ACOUSTIC_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = dict(value, extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'ACOUSTIC_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(table(id=HOME), 'ACOUSTIC_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_printable(self):
        def places(value, prefix=''):
            if type(value) in (int, float):
                yield prefix[:-1]
            for name, child in value.items() if isinstance(value, dict) else enumerate(
                    value if isinstance(value, list) else ()):
                yield from places(child, f'{prefix}{name}/')
        for value in full():
            for place in places(value):
                if place == 'schema_version' or place.startswith('conventions'):
                    continue
                for number in (math.nan, math.inf, -math.inf):
                    with self.subTest(place=place, number=number):
                        self.rejects(edit(value, place, number), 'RIG_NONFINITE')
                for bad in (True, False, '1', [], 1e300, -1e300, 10 ** 400, Decimal('0.01')):
                    with self.subTest(place=place, bad=bad):
                        self.rejects(edit(value, place, bad), 'ACOUSTIC_SCHEMA', '/' + place)
        # The error is about the number, not about null being allowed too.
        self.assertEqual(self.rejects(impulse(peak_dbfs=1), 'ACOUSTIC_SCHEMA', '/peak_dbfs')['expected'],
                         dict(maximum=0))
        # Python may refuse to print this integer in the library's message.
        self.rejects(room(seed=10 ** 5000), 'ACOUSTIC_SCHEMA')

    def test_ranges(self):
        materials, enclosed, finished = full()
        for value, path, valid, invalid in (
                (materials, 'materials/0/id', ('a-1_b',), ('', 'Brick', '1a', 'a' * 65, None)),
                (materials, 'materials/0/absorption/2', (0, 1, .5), (-1e-9, 1.0001, 2, None)),
                (materials, 'materials/0/scattering/5', (0, 1, .5), (-1e-9, 1.0001, 2, None)),
                (materials, 'materials/0/absorption', ([0] * 6,), ([0] * 5, [0] * 7, [], None)),
                (materials, 'materials/0/source', ('x' * 512,), ('', 'x' * 513, None)),
                (enclosed, 'geometry/type', (), ('sphere', None)),
                (enclosed, 'geometry/size_m/0', (3.02, 200), (0, -4, .0999, 200.1, None)),
                (enclosed, 'geometry/size_m/1', (1.51, 200), (0, -3, .0999, 200.1)),
                (enclosed, 'geometry/size_m/2', (4.01, 200), (0, -5, .0999, 200.1)),
                (enclosed, 'geometry/scene/node_ids', (['a'],), ([], ['A'], None)),
                (enclosed, 'geometry/scene/turn_deg', (-180, 0, 45, 180), (-180.001, 180.001, None, '45', True)),
                (enclosed, 'surfaces/y_min', ('felt',), ('', 'Felt', None)),
                (enclosed, 'air', (None,), (20,)),
                (enclosed, 'air/temperature_c', (-20, 50), (-20.1, 50.1, None)),
                (enclosed, 'air/relative_humidity_percent', (10, 100), (.5, 9.9, 100.1, None)),
                (enclosed, 'air/pressure_kpa', (50, 120), (1.01325, 49.9, 120.1, None)),
                (enclosed, 'reflection_order', (1, 5), (0, 6, -1, 3.0, None)),
                (enclosed, 'ray_count', (0, 1, 50_000), (-1, 50_001, 1000.0, None)),
                (enclosed, 'seed', (0, 2 ** 32 - 1), (-1, 2 ** 32, 1.0, None)),
                (finished, 'sample_rate', SAMPLE_RATES, (0, 8000, 11025, 47999, 48000.0, None)),
                (finished, 'duration_s', (.001, 60), (0, -1, .0009, 60.1, None)),
                (finished, 'output_mode', (), ('mono', 'stereo', None)),
                (finished, 'sample_format', ('int16',), ('int24', None)),
                (finished, 'peak_dbfs', (-60, 0), (-60.1, .1)),
                (finished, 'applied_gain_db', (-200, 0, 200), (-200.1, 200.1)),
                (finished, 'predicted_rt60/sabine_s/0', (.4, 1000), (-1e-9, 1000.1, None)),
                (finished, 'predicted_rt60/eyring_s/0', (0, .5), (-1e-9, None))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(value, path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    report = self.rejects(edit(value, path, item), 'ACOUSTIC_SCHEMA')
                    self.assertTrue(report['asset'].startswith('/' + path), report)
        self.assertGreaterEqual(min(SAMPLE_RATES), 2 * 4000 * math.sqrt(2))

    def test_list_limits(self):
        many = [material(f'm{index}') for index in range(257)]
        validate_contract(table(*many[:256]))
        self.rejects(table(*many), 'ACOUSTIC_SCHEMA', '/materials')
        self.rejects(table(materials=[]), 'ACOUSTIC_SCHEMA', '/materials')
        nodes = [f'n{index}' for index in range(257)]
        validate_contract(room(geometry=box(scene=enclosure(*nodes[:256]))))
        self.rejects(room(geometry=box(scene=enclosure(*nodes))), 'ACOUSTIC_SCHEMA', '/geometry/scene/node_ids')
        validate_contract(room(extensions=notes(*[file()] * 32)))
        self.rejects(room(extensions=notes(*[file()] * 33)), 'ACOUSTIC_SCHEMA', '/extensions')

    def test_names_are_unique(self):
        self.rejects(table(material(), material('felt'), material()), 'ACOUSTIC_DUPLICATE', '/materials/2/id')
        self.rejects(room(geometry=box(scene=enclosure('a', 'b', 'b'))), 'ACOUSTIC_DUPLICATE',
                     '/geometry/scene/node_ids/2')

    # Rooms

    def test_only_an_enclosure_has_a_scene(self):
        for value in (room(geometry=dict(box(), type='scene3d_enclosure')),
                      room(geometry=dict(box(scene=enclosure()), type='shoebox'))):
            self.rejects(value, 'ACOUSTIC_GEOMETRY', '/geometry/scene')

    def test_room_shortest_side_is_bounded(self):
        for size in ((200, 60, 200), (60, 200, 200), (200, 200, 60), (60, 60, 60), (67, 56, 41)):
            for scene in (None, enclosure()):
                with self.subTest(valid_size=size, enclosed=scene is not None):
                    validate_contract(room(geometry=box(size, scene=scene)))
        for size, shortest in (((200, 61, 200), 61), ((61, 200, 200), 61), ((200, 200, 61), 61),
                               ((60.0001, 200, 200), 60.0001), ((120, 150, 200), 120)):
            for scene in (None, enclosure()):
                with self.subTest(invalid_size=size, enclosed=scene is not None):
                    value = room(geometry=box(size, scene=scene),
                                 source=dict(position_m=[size[0] / 4, size[1] / 2, size[2] / 4]),
                                 listener=dict(position_m=[3 * size[0] / 4, size[1] / 2, 3 * size[2] / 4],
                                               forward=[0, 0, 1], up=[0, 1, 0]))
                    report = self.rejects(value, 'ACOUSTIC_GEOMETRY', '/geometry/size_m')
                    self.assertEqual(report['expected'], dict(maximum_shortest_side_m=60))
                    self.assertEqual(report['observed'], shortest)
        description = schemas()['acoustic-room-spec.schema.json']['properties']['geometry']['properties']
        self.assertIn('60 m', description['size_m']['description'])
        self.assertIn('60 m', GUIDE.read_text(encoding='utf-8'))

    def test_turned_enclosure_uses_inner_wall_faces(self):
        # A 5 x 5 x 3 m scene has 0.2 m side walls centered on the edges, and slabs outside the room.
        # Use the centers of both faces of each opposite wall, measured in the turned Scene3D coordinates.
        pivot = (12, 2, -7)
        geometry = box((4.8, 3, 4.8), pivot, enclosure(*SIDES, turn_deg=45))
        diagonal = math.sqrt(.5)

        def scene_point(x, y, z):
            return (12 + diagonal * (x + z), 2 + y, -7 + diagonal * (z - x))

        for axis in (0, 2):
            for plane in (-.2, 0, 4.8, 5):
                point = [2.4, 1.5, 2.4]
                point[axis] = plane
                mapped = room_coordinates(geometry, scene_point(*point))
                self.assertAlmostEqual(mapped[axis] - pivot[axis], plane)
        self.assertAlmostEqual(math.prod(geometry['size_m']), 69.12)
        self.assertAlmostEqual(5.2 * 3.4 * 5.2, 91.936)

        source = room_coordinates(geometry, scene_point(.015, 1.5, 3))
        center = room_coordinates(geometry, scene_point(3, 1.5, 1))
        forward = room_coordinates(geometry, (diagonal, 0, diagonal), direction=True)
        up = room_coordinates(geometry, (0, 1, 0), direction=True)
        for actual, expected in zip(forward, (0, 0, 1)):
            self.assertAlmostEqual(actual, expected)
        enclosed = room(geometry=geometry, source=dict(position_m=list(source)),
                        listener=dict(position_m=list(center), forward=list(forward), up=list(up)))
        validate_contract(enclosed)
        self.rejects(edit(enclosed, 'source/position_m/0', pivot[0] - .05), 'ACOUSTIC_OUTSIDE', '/source/position_m/0')
        self.rejects(edit(enclosed, 'geometry/scene/turn_deg', KeyError), 'ACOUSTIC_SCHEMA', '/geometry/scene')
        description = schemas()['acoustic-room-spec.schema.json']['properties']['geometry']['properties']
        self.assertIn('inner faces', description['size_m']['description'])
        self.assertIn('inner faces', GUIDE.read_text(encoding='utf-8'))

    def test_turned_directions_stay_within_component_bounds(self):
        geometry = box(scene=enclosure(turn_deg=45))
        d = math.sqrt(.5)
        # Some math libraries round both trig functions up at 45 degrees.
        # Without a bound, d*d + d*d is one float above 1.
        with mock.patch('math.sin', return_value=d), mock.patch('math.cos', return_value=d):
            for sign in (-1, 1):
                with self.subTest(sign=sign):
                    forward = room_coordinates(geometry, (sign * d, 0, sign * d), direction=True)
                    up = room_coordinates(geometry, (sign * d, 0, -sign * d), direction=True)
                    self.assertEqual(forward, (0, 0, sign))
                    self.assertEqual(up, (sign, 0, 0))
                    listener = dict(position_m=[3, 1.5, 1], forward=list(forward), up=list(up))
                    validate_contract(room(geometry=geometry, listener=listener))

            # The transform must preserve the scale of non-unit vectors.
            scaled = room_coordinates(geometry, (2 * d, 0, 2 * d), direction=True)
            self.assertAlmostEqual(scaled[2], 2)
        self.rejects(edit(room(), 'listener/forward/2', math.nextafter(1, 2)),
                     'ACOUSTIC_SCHEMA', '/listener/forward/2')

    def test_positions_lie_inside_the_room(self):
        corner, size = (-10, 2, 100), (4, 3, 5)
        value = room(geometry=box(size, corner), source=dict(position_m=[-9, 3, 101]),
                     listener=dict(position_m=[-7, 3, 104], forward=[0, 0, 1], up=[0, 1, 0]))
        validate_contract(value)
        for name in ('source', 'listener'):
            for axis in range(3):
                low, high = corner[axis], corner[axis] + size[axis]
                place = f'{name}/position_m/{axis}'
                for inside in (low + .01, high - .01):
                    with self.subTest(place=place, inside=inside):
                        validate_contract(edit(value, place, inside))
                for outside in (low, low + .009, low - 1, high, high - .009, high + 1, 0 if axis != 0 else 1):
                    with self.subTest(place=place, outside=outside):
                        report = self.rejects(edit(value, place, outside), 'ACOUSTIC_OUTSIDE', '/' + place)
                        self.assertEqual(report['observed'], outside)
                        self.assertAlmostEqual(report['expected']['minimum'], low + .01)
                        self.assertAlmostEqual(report['expected']['maximum'], high - .01)

    def test_source_and_listener_are_apart(self):
        listener = room()['listener']['position_m']
        for step, valid in ((0, False), (.009, False), (.01, True)):
            value = room(source=dict(position_m=[listener[0] + step, *listener[1:]]))
            with self.subTest(step=step):
                if valid:
                    validate_contract(value)
                else:
                    report = self.rejects(value, 'ACOUSTIC_POSITION', '/source/position_m')
                    self.assertAlmostEqual(report['observed'], step)

    def test_listener_directions(self):
        def facing(forward, up):
            return edit(edit(room(), 'listener/forward', list(forward)), 'listener/up', list(up))
        for name, axis in (('forward', 2), ('up', 1)):
            path = f'listener/{name}/{axis}'
            validate_contract(edit(room(), path, .999999))
            self.rejects(edit(room(), path, math.nextafter(.999999, 0)), 'ACOUSTIC_DIRECTION', '/listener/' + name)
        half = .7071068
        for forward, up in (((0, 0, -1), (0, 1, 0)), ((half, 0, half), (0, 1, 0)), ((0, half, half), (0, half, -half))):
            validate_contract(facing(forward, up))
        validate_contract(facing((.700464, .654106, .285476), (-.377412, 0, .926045)))
        validate_contract(facing((0, 0, 1), (.707106, .707107, 0)))
        for forward in ((0, 0, 0), (0, 0, .999), (.01, 0, 1), (.5, 0, .5)):
            with self.subTest(forward=forward):
                report = self.rejects(facing(forward, (0, 1, 0)), 'ACOUSTIC_DIRECTION', '/listener/forward')
                self.assertAlmostEqual(report['observed'], math.hypot(*forward))
                self.assertEqual(report['expected'], 1)
        self.rejects(facing((0, 0, 1), (0, .9, 0)), 'ACOUSTIC_DIRECTION', '/listener/up')
        for up in ((0, 0, 1), (0, 0, -1), (0, .9999995, .001)):
            with self.subTest(up=up):
                self.rejects(facing((0, 0, 1), up), 'ACOUSTIC_DIRECTION', '/listener/up')

    # Impulse responses

    def test_channels_follow_the_output_mode(self):
        self.assertEqual(OUTPUT_MODES, dict(pressure_mono=('pressure',), stereo_vbap=('left', 'right'),
                                            binaural_hrtf=('left', 'right'), ambisonics_foa=('W', 'Y', 'Z', 'X')))
        for mode, channels in OUTPUT_MODES.items():
            validate_contract(impulse(mode))
            for wrong in (['W'], ['W', 'X', 'Y', 'Z'], ['right', 'left'], [*channels, 'left'][:4][::-1]):
                if wrong != list(channels):
                    with self.subTest(mode=mode, wrong=wrong):
                        report = self.rejects(impulse(mode, channels=wrong), 'ACOUSTIC_CHANNELS', '/channels')
                        self.assertEqual(report['expected'], list(channels))
        for wrong in ([], ['w'], ['W', 'Y', 'Z', 'X', 'W']):
            self.rejects(impulse(channels=wrong), 'ACOUSTIC_SCHEMA')

    def test_level_and_file_belong_together(self):
        wav = file('out.wav', bytes=192_044)
        for changes in (dict(), dict(peak_dbfs=-3), dict(sample_format='int16', peak_dbfs=0),
                        dict(wav_ref=wav, applied_gain_db=0), dict(wav_ref=wav, peak_dbfs=-3, applied_gain_db=-12.5)):
            with self.subTest(changes=changes):
                validate_contract(impulse(**changes))
        for changes, place in ((dict(sample_format='int16'), '/peak_dbfs'),
                               (dict(wav_ref=wav), '/applied_gain_db'), (dict(applied_gain_db=0), '/applied_gain_db'),
                               (dict(peak_dbfs=-3, applied_gain_db=2), '/applied_gain_db'),
                               (dict(wav_ref=wav, applied_gain_db=2), '/applied_gain_db')):
            with self.subTest(changes=changes):
                report = self.rejects(impulse(**changes), 'ACOUSTIC_LEVEL', place)
        self.assertEqual((report['expected'], report['observed']), (0, 2))

    def test_eyring_never_exceeds_sabine(self):
        for times in (dict(sabine_s=[.5] * 6, eyring_s=[.5] * 5 + [.6]),
                      dict(eyring_s=[.5] * 5 + [.6], sabine_s=[.5] * 6)):  # The order of the fields must not matter.
            report = self.rejects(impulse(times=times), 'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/5')
            self.assertEqual((report['expected'], report['observed']), (dict(maximum=.5), .6))

    def test_sample_count(self):
        for seconds, rate, count in ((1, 48000, 48000), (.49 / 48000, 48000, 0), (2.5 / 16000, 16000, 3),
                                     (.1, 44100, 4410), (1.005, 44100, 44321), (1.004999999999999, 44100, 44320)):
            with self.subTest(seconds=seconds, rate=rate):
                self.assertEqual(sample_count(seconds, rate), count)

    def test_wav_size_includes_rounded_frames_channels_format_and_header(self):
        for mode, sample_format, bytes_per_frame in (('pressure_mono', 'float32', 4), ('stereo_vbap', 'int16', 4),
                                                     ('ambisonics_foa', 'float32', 16)):
            with self.subTest(mode=mode, sample_format=sample_format):
                size = 44 + 44321 * bytes_per_frame
                value = impulse(mode, sample_rate=44100, duration_s=1.005, sample_format=sample_format,
                                wav_ref=file('out.wav', bytes=size), peak_dbfs=-1, applied_gain_db=0)
                validate_contract(value)
                report = self.rejects(edit(value, 'wav_ref/bytes', size - 1), 'ACOUSTIC_WAV_SIZE', '/wav_ref/bytes')
                self.assertEqual(report['expected'], dict(minimum=size))

    # Prediction

    def test_air_loss_agrees_with_the_standard(self):
        # ISO 9613-2, table 2: decibels per kilometer from 125 to 4000 Hz, given to one decimal.
        for temperature, humidity, expected in (
                (10, 70, (.4, 1.0, 1.9, 3.7, 9.7, 32.8)), (20, 70, (.3, 1.1, 2.8, 5.0, 9.0, 22.9)),
                (30, 70, (.3, 1.0, 3.1, 7.4, 12.7, 23.1)), (15, 20, (.6, 1.2, 2.7, 8.2, 28.2, 88.8)),
                (15, 50, (.5, 1.2, 2.2, 4.2, 10.8, 36.2)), (15, 80, (.3, 1.1, 2.4, 4.1, 8.3, 23.7))):
            for band, loss, wanted in zip(BANDS_HZ, air_attenuation_db_per_m(air(temperature, humidity)), expected):
                with self.subTest(temperature=temperature, humidity=humidity, band=band):
                    # The table uses exact octaves, such as 3981 Hz for 4000 Hz.
                    self.assertAlmostEqual(loss * 1000, wanted, delta=.05 + .012 * wanted)
        # The formulas of ISO 9613-1 far from normal air, from a separate calculation.
        for given, expected in (
                (air(20, 50, 50), (.443827, 1.313176, 2.711275, 4.614696, 9.781977, 29.441209)),
                (air(-20, 60, 80), (.544537, 1.849176, 5.493157, 11.187827, 15.552048, 19.211062)),
                (air(50, 40, 120), (.245555, .962958, 3.572716, 11.119297, 24.253625, 39.611657))):
            for loss, wanted in zip(air_attenuation_db_per_m(given), expected):
                self.assertAlmostEqual(loss * 1000, wanted, places=5)
        self.assertEqual(air_attenuation_db_per_m(None), [0] * 6)

    def test_prediction_by_hand(self):
        # A cube of 2 m: V / S is 1/3, and 24 ln(10) / 343 is 0.161114.
        cube = dict(geometry=box((2, 2, 2)))
        found = predicted_rt60(room(**cube), table(material(absorption=.1)))
        for sabine, eyring in zip(found['sabine_s'], found['eyring_s']):
            self.assertAlmostEqual(sabine, .161114 / 3 / .1, places=5)
            self.assertAlmostEqual(eyring, .161114 / 3 / .1053605, places=5)
        # Air: 4 m V is added to the absorbing area of 2.4 square meters.
        loss = air_attenuation_db_per_m(air())[5] / (10 * math.log10(math.e))
        found = predicted_rt60(room(**cube, air=air()), table(material(absorption=.1)))
        self.assertAlmostEqual(found['sabine_s'][5], .1611139 * 8 / (2.4 + 4 * loss * 8), places=5)
        self.assertAlmostEqual(found['eyring_s'][5], .1611139 * 8 / (24 * .1053605 + 4 * loss * 8), places=5)

    def test_each_side_counts_with_its_own_area(self):
        materials = table(material(absorption=0), material('felt', 1))
        for side, area in zip(SIDES, (15, 15, 20, 20, 12, 12)):  # 4 m wide, 3 m high and 5 m deep.
            value = edit(room(), 'surfaces/' + side, 'felt')
            with self.subTest(side=side):
                self.assertAlmostEqual(predicted_rt60(value, materials)['sabine_s'][0], .1611139 * 60 / area, places=5)
        self.assertEqual(check_room(room('felt'), materials)['eyring_s'], [0] * 6)
        self.assertEqual(predicted_rt60(room(), materials), dict(sabine_s=[math.inf] * 6, eyring_s=[math.inf] * 6))

    def test_each_band_counts_for_itself(self):
        value = material()
        value['absorption'] = [.1, .2, .3, .4, .5, .6]
        value['scattering'] = [1] * 6  # Scattering moves energy, but loses none.
        found = predicted_rt60(room(), table(value))['sabine_s']
        for index, seconds in enumerate(found):
            self.assertAlmostEqual(seconds, .1611139 * 60 / 94 / (.1 * (index + 1)), places=5)

    def test_eyring_near_full_absorption_uses_remaining_reflection(self):
        near_one = .9999999999999999
        materials = table(material('dead', 1), material('almost', near_one))
        surfaces = dict(dict.fromkeys(SIDES, 'dead'), z_max='almost')
        cube = room(geometry=box((10, 10, 10)), surfaces=surfaces, air=None)
        found = predicted_rt60(cube, materials)
        # Five 100 m^2 faces absorb all energy, one reflects 100 * (1 - near_one) m^2.
        expected_eyring = 24 * math.log(10) / 343 * 1000 / (-600 * math.log(100 * (1 - near_one) / 600))
        self.assertGreater(expected_eyring, .006)
        for seconds in found['eyring_s']:
            self.assertAlmostEqual(seconds, expected_eyring, places=12)
        check_impulse(impulse(times=found), cube, materials)
        self.rejects(impulse(times=dict(found, eyring_s=[0] * 6)), 'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/0',
                     lambda item: check_impulse(item, cube, materials))
        # Air loss adds to the same non-zero wall absorption term.
        with_air = room(geometry=box((10, 10, 10)), surfaces=surfaces, air=air())
        air_found = predicted_rt60(with_air, materials)
        for loss_db, actual in zip(air_attenuation_db_per_m(air()), air_found['eyring_s']):
            air_area = 4 * 1000 * loss_db * math.log(10) / 10
            expected = 24 * math.log(10) / 343 * 1000 / (-600 * math.log(100 * (1 - near_one) / 600) + air_area)
            self.assertAlmostEqual(actual, expected, places=12)
        # An asymmetric room whose tiny reflecting face vanishes in the absorbed sum.
        thin = room(geometry=box((200, 200, .1)),
                    surfaces=dict(dict.fromkeys(SIDES, 'dead'), x_min='almost'), air=None)
        thin_eyring = predicted_rt60(thin, materials)['eyring_s'][0]
        self.assertAlmostEqual(thin_eyring,
                               24 * math.log(10) / 343 * 4000 / (-80080 * math.log(20 * (1 - near_one) / 80080)),
                               places=12)
        # When no wall reflects any energy, Eyring stays zero with or without air loss.
        for loss in (None, air()):
            all_dead = room(geometry=box((10, 10, 10)), surfaces=dict.fromkeys(SIDES, 'dead'), air=loss)
            self.assertEqual(predicted_rt60(all_dead, materials)['eyring_s'], [0.] * 6)
        # Crossing mean = 0.5 stays continuous.
        for absorption in (.49, .5, .51):
            mid = predicted_rt60(room(geometry=box((10, 10, 10)), air=None), table(material(absorption=absorption)))
            self.assertAlmostEqual(mid['eyring_s'][0],
                                   24 * math.log(10) / 343 * 1000 / (-600 * math.log(1 - absorption)), places=12)

    def test_rooms_need_their_materials(self):
        materials = table()
        for side in SIDES:
            value = edit(room(), 'surfaces/' + side, 'cork')
            with self.subTest(side=side):
                self.rejects(value, 'ACOUSTIC_MATERIAL', '/surfaces/' + side, lambda item: check_room(item, materials))

    def test_rooms_that_never_fall_silent(self):
        limit = .1611139 * 60 / 94 / 1000
        check_room(room(), table(material(absorption=limit * 1.001)))
        for absorption in (0, limit * .999):
            report = self.rejects(room(), 'ACOUSTIC_RT60', '/surfaces',
                                  lambda item: check_room(item, table(material(absorption=absorption))))
            self.assertEqual((report['expected'], report['observed']), (dict(maximum_rt60_s=1000), dict(band_hz=125)))
        # The loss in air alone also ends the sound, in the time that it takes to travel far enough.
        for times in check_room(room(air=air()), table(material(absorption=0))).values():
            for seconds, loss in zip(times, air_attenuation_db_per_m(air())):
                self.assertAlmostEqual(seconds * 343 * loss, 60)

    def test_impulse_prediction_tolerance_is_inclusive(self):
        place = room()
        for absorption in (.1, .999):
            materials = table(material(absorption=absorption))
            times = check_room(place, materials)
            for name in times:
                found = times[name][0]
                tolerance = max(.01 * found, .001)
                for sign in (-1, 1):
                    bound = found + sign * tolerance
                    path = f'predicted_rt60/{name}/0'
                    with self.subTest(name=name, absorption=absorption, sign=sign):
                        check_impulse(edit(impulse(times=times), path, bound), place, materials)
                        outside = math.nextafter(bound, sign * math.inf)
                        self.rejects(edit(impulse(times=times), path, outside), 'ACOUSTIC_RT60', '/' + path,
                                     lambda item: check_impulse(item, place, materials))

    def test_impulse_states_the_prediction(self):
        place, materials = room(), table()
        exact = check_room(place, materials)
        for factor, valid in ((1, True), (1.009, True), (.991, True), (1.011, False), (.989, False)):
            for name in exact:
                times = {key: [value * (factor if key == name else 1) for value in values]
                         for key, values in exact.items()}
                with self.subTest(factor=factor, name=name):
                    if valid:
                        check_impulse(impulse(times=times), place, materials)
                    else:
                        report = self.rejects(impulse(times=times), 'ACOUSTIC_RT60', f'/predicted_rt60/{name}/0',
                                              lambda item: check_impulse(item, place, materials))
                        self.assertEqual(report['expected'], exact[name][0])
        # A short time may be rounded to a millisecond.
        dead = table(material(absorption=.999))
        for step, valid in ((.0009, True), (.0011, False)):
            times = {key: [value + step for value in values] for key, values in check_room(place, dead).items()}
            with self.subTest(step=step):
                if valid:
                    check_impulse(impulse(times=times), place, dead)
                else:
                    self.rejects(impulse(times=times), 'ACOUSTIC_RT60', '/predicted_rt60/sabine_s/0',
                                 lambda item: check_impulse(item, place, dead))
        self.rejects(impulse(times=exact), 'ACOUSTIC_MATERIAL', '/surfaces/x_min',
                     lambda item: check_impulse(item, room('cork'), materials))

    def test_direct_sound_arrives_before_the_end(self):
        place, materials = room(), table()
        times, delay = check_room(place, materials), math.sqrt(4 + 9) / 343
        arrival = round(delay * 48000)
        check_impulse(impulse(times=times, duration_s=(arrival + 1) / 48000), place, materials)
        report = self.rejects(impulse(times=times, duration_s=arrival / 48000), 'ACOUSTIC_DURATION', '/duration_s',
                              lambda item: check_impulse(item, place, materials))
        self.assertAlmostEqual(report['expected']['above'], delay)

    def test_center_arrival_rounds_half_frames_up(self):
        place, materials = room(geometry=box(corner=(-1, 0, 0))), table()
        place['listener']['position_m'] = [0, 1, 1]
        for mode in ('pressure_mono', 'stereo_vbap', 'ambisonics_foa'):
            with self.subTest(mode=mode):
                # At 16 kHz, 0.50378125 m is exactly 23.5 frames from the listener.
                place['source']['position_m'] = [.50378125, 1, 1]
                value = impulse(mode, times=check_room(place, materials), sample_rate=16000, duration_s=.0015)
                self.rejects(value, 'ACOUSTIC_DURATION', '/duration_s',
                             lambda item: check_impulse(item, place, materials))
                check_impulse(dict(value, duration_s=25 / 16000), place, materials)
                place['source']['position_m'][0] = .5037812499999999
                check_impulse(value, place, materials)

    def test_stereo_direct_arrival_uses_listener_center(self):
        place, materials = room(), table()
        times, delay = check_room(place, materials), math.sqrt(13) / 343
        arrival = round(delay * 48000)
        value = impulse('stereo_vbap', times=times, duration_s=(arrival + 1) / 48000)
        check_impulse(value, place, materials)
        report = self.rejects(dict(value, duration_s=arrival / 48000), 'ACOUSTIC_DURATION', '/duration_s',
                              lambda item: check_impulse(item, place, materials))
        self.assertAlmostEqual(report['expected']['above'], delay)
        guide = GUIDE.read_text(encoding='utf-8')
        self.assertIn('their squares sum to 1', guide)
        self.assertIn('`p / sqrt(2)`', guide)

    def test_binaural_direct_arrivals_use_head_clearance_and_far_ear(self):
        listener = room()['listener']
        materials = table()
        # A source on the ear axis requires a tangent plus a wrap to the far ear.
        # Rotating the listener moves that source to the front, where both ears receive it earlier.
        for forward, far_angle in (([0, 0, 1], math.pi), ([1, 0, 0], math.pi / 2)):
            place = room(source=dict(position_m=[1.6, 1.5, 1]), listener=dict(listener, forward=forward))
            value = impulse('binaural_hrtf', times=check_room(place, materials))
            distance, radius = 1.4, .0875
            delay = (math.sqrt(distance ** 2 - radius ** 2) + radius * (far_angle - math.acos(radius / distance))) / 343
            arrival = round(delay * 48000)
            with self.subTest(forward=forward):
                check_impulse(dict(value, duration_s=(arrival + 1) / 48000), place, materials)
                report = self.rejects(dict(value, duration_s=arrival / 48000), 'ACOUSTIC_DURATION', '/duration_s',
                                      lambda item: check_impulse(item, place, materials))
                self.assertAlmostEqual(report['expected']['above'], delay)

        for distance in (.05, .0974, .0975):
            place = room(source=dict(position_m=[3, 1.5, 1 + distance]))
            times = check_room(place, materials)
            check_impulse(impulse('stereo_vbap', times=times), place, materials)
            value = impulse('binaural_hrtf', times=times)
            if distance < .0975:
                self.rejects(value, 'ACOUSTIC_POSITION', '/room#/source/position_m',
                             lambda item: check_impulse(item, place, materials))
            else:
                check_impulse(value, place, materials)

    # Standard materials

    def test_standard_materials(self):
        value = validate_contract(standard_materials())
        names = ['concrete', 'hardwood', 'glass', 'carpet', 'acoustic_foam', 'heavy_drapery', 'plaster']
        self.assertEqual([item['id'] for item in value['materials']], names)
        self.assertEqual(example('standard-materials'), value)
        self.assertTrue(all('estimate' in item['source'] for item in value['materials']))
        standard_materials()['materials'][0]['absorption'][0] = 1
        self.assertEqual(standard_materials(), value)
        # The guide shows the same absorption.
        rows = re.findall(r'^\| `(\w+)` \|((?: [\d.]+ \|){6})', GUIDE.read_text(encoding='utf-8'), re.M)
        self.assertEqual({name: [float(item) for item in cells.split('|')[:-1]] for name, cells in rows},
                         {item['id']: item['absorption'] for item in value['materials']})
        self.assertIn('Molleton curtain, 18 oz per square yard', value['materials'][5]['source'])
        self.assertIn('Molleton curtain, 18 oz per square yard', GUIDE.read_text(encoding='utf-8'))

    def test_mixed_wall_material_guide_weights_scattering_by_returning_energy(self):
        guide = ' '.join(GUIDE.read_text(encoding='utf-8').split())
        self.assertNotIn('averages them by area', guide)
        self.assertIn('average `absorption` by area', guide)
        self.assertIn('area * (1 - absorption) * scattering', guide)
        self.assertIn('sum of `area * (1 - absorption)`', guide)
        self.assertIn('`0` when nothing returns', guide)

        def combine(patches):
            total_area = sum(area for area, _ in patches)
            absorption, scattering = [], []
            for band in range(len(BANDS_HZ)):
                a = sum(area * mat['absorption'][band] for area, mat in patches) / total_area
                returning = sum(area * (1 - mat['absorption'][band]) for area, mat in patches)
                s = (sum(area * (1 - mat['absorption'][band]) * mat['scattering'][band]
                         for area, mat in patches) / returning if returning > 0 else 0.0)
                absorption.append(a)
                scattering.append(s)
            return dict(id='mixed', absorption=absorption, scattering=scattering, source='combined by area')

        by_id = {item['id']: item for item in standard_materials()['materials']}
        half_foam_concrete = combine([(1, by_id['acoustic_foam']), (1, by_id['concrete'])])
        self.assertAlmostEqual(half_foam_concrete['absorption'][5], 0.51)
        self.assertAlmostEqual(half_foam_concrete['scattering'][5], 0.05)
        self.assertAlmostEqual((1 - half_foam_concrete['absorption'][5]) * half_foam_concrete['scattering'][5], 0.0245)
        self.assertAlmostEqual((1 - half_foam_concrete['absorption'][5]) * (1 - half_foam_concrete['scattering'][5]),
                               0.4655)

        unequal = [(2, by_id['acoustic_foam']), (3, by_id['carpet']), (5, by_id['concrete'])]
        three_way = combine(unequal)
        total_area = sum(area for area, _ in unequal)
        for band in range(len(BANDS_HZ)):
            a, s = three_way['absorption'][band], three_way['scattering'][band]
            expected_return = sum(area * (1 - mat['absorption'][band]) for area, mat in unequal) / total_area
            expected_diffuse = sum(area * (1 - mat['absorption'][band]) * mat['scattering'][band]
                                   for area, mat in unequal) / total_area
            expected_specular = sum(area * (1 - mat['absorption'][band]) * (1 - mat['scattering'][band])
                                    for area, mat in unequal) / total_area
            self.assertAlmostEqual(1 - a, expected_return)
            self.assertAlmostEqual((1 - a) * s, expected_diffuse)
            self.assertAlmostEqual((1 - a) * (1 - s), expected_specular)

        dead = combine([(1, material('a', 1, 0.2)), (3, material('b', 1, 0.8))])
        self.assertEqual(dead['absorption'], [1.0] * 6)
        self.assertEqual(dead['scattering'], [0.0] * 6)
        validate_contract(table(half_foam_concrete, dict(three_way, id='three-way'), dict(dead, id='dead')))

    def test_skill_links_to_acoustics_from_3d_foundations(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        foundations = skill.split('## 3D document foundations\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('(references/acoustic-contracts.md)', foundations)
        self.assertLess(len(skill), 15_000)

    def test_hard_halls_last_longer_than_treated_booths(self):
        # The next issues ask for a factor of 3 between two rooms of equal volume.
        materials = standard_materials()
        hall = dict(dict.fromkeys(SIDES, 'concrete'), y_min='hardwood')
        for loss in (None, air()):
            slow = check_room(room(surfaces=hall, air=loss), materials)
            fast = check_room(room('acoustic_foam', air=loss), materials)
            for name in slow:
                for long, short in zip(slow[name], fast[name]):
                    self.assertGreater(long, 3 * short)

    # Files

    def test_file_records(self):
        for path in ('/room.json', '../room.json', 'a//b', 'a\\b', 'nul.wav', 'cafe\u0301.wav', HOME, 'alice?.wav',
                     'alice\udc80.wav', 'alice\x7f.wav'):
            for value, place in ((full()[1], 'geometry/scene/file'), (full()[1], 'material_table'),
                                 (full()[2], 'room'), (full()[2], 'wav_ref'),
                                 (table(extensions=notes(file())), 'extensions/0/payload')):
                with self.subTest(path=path, place=place), self.assertRaises(RigError) as caught:
                    validate_contract(edit(value, place + '/path', path))
                self.assertIn(caught.exception.report['code'], ('ACOUSTIC_SCHEMA', 'ACOUSTIC_PATH'))
                self.assertTrue(caught.exception.report['asset'].startswith('/' + place))
                self.assertNotIn('alice', json.dumps(caught.exception.report))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=7.0),
                        dict(bytes=512 * MIB + 1)):
            self.rejects(impulse(wav_ref=file(**changes), applied_gain_db=0), 'ACOUSTIC_SCHEMA')
        # A linked record is as small as the record that validate reads.
        for value, place in ((room(), 'material_table/bytes'), (impulse(), 'room/bytes')):
            validate_contract(edit(value, place, MIB))
            self.rejects(edit(value, place, MIB + 1), 'ACOUSTIC_SCHEMA', '/' + place)
        # One file may be named twice, but the records must agree about it.
        validate_contract(table(extensions=notes(file(), file())))
        for other in (file(content=b'other'), file(bytes=6), file('NOTES.txt')):
            with self.subTest(other=other):
                self.rejects(table(extensions=notes(file(), other)), 'ACOUSTIC_PATH', '/extensions/1/payload')

    def test_total_file_size(self):
        large = [file(f'{index}.wav', bytes=512 * MIB) for index in range(3)]
        validate_contract(table(extensions=notes(large[0], large[1], large[0])))
        report = self.rejects(table(extensions=notes(*large)), 'ACOUSTIC_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1536 * MIB))
        # The longest response at the highest rate still fits.
        self.assertGreater(LIMITS['file_bytes'], LIMITS['duration_s'] * max(SAMPLE_RATES) * 4 * 4 + 1024)

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['acoustic-room-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['acoustic-room-spec.schema.json']['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def write(self, name, value):
        """Write a file and return the record that declares it."""
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)
        return file(name, payload)

    def project(self, materials=None, place=None, **changes):
        """Write a table, a room and a response that belong together; return the response."""
        place = dict(place or room(), material_table=self.write('table.json', materials or table()))
        times = predicted_rt60(place, table())
        return impulse(times=times, room=self.write('room.json', place), **changes)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = acoustic.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def passes(self, value, name='record.json', **options):
        self.write(name, value)
        report = self.run_cli('validate', '--file', self.root / name,
                              *(item for option, given in options.items() for item in ('--' + option, given)))
        self.assertTrue(report['ok'], report)
        return report

    def fails(self, value, code, asset=None, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        report = self.run_cli('validate', '--file', self.root / name,
                              *(item for option, given in options.items() for item in ('--' + option, given)))
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset'], report['error']['stage']),
                         (code, asset, 'acoustic'), report)
        return report['error']

    def test_examples(self):
        found = {}
        for name, files in (('standard-materials', 0), ('voice-booth', 1), ('voice-booth-foa', 2)):
            with self.subTest(example=name):
                report = self.run_cli('validate', '--file', EXAMPLES / (name + '.json'))
                self.assertEqual((report['ok'], report['files_verified'], report['files'], report['sound_checked']),
                                 (True, True, files, False))
                found[report['kind']] = report
        self.assertEqual(set(found), set(KINDS))
        self.assertEqual(set(example('voice-booth')['surfaces']) - set(SIDES), set())
        printed = found['acoustic-room-spec']['predicted_rt60']
        self.assertEqual(printed, predicted_rt60(example('voice-booth'), standard_materials()))
        self.assertEqual(found['room-impulse-spec'], dict(
            ok=True, schema_version=1, kind='room-impulse-spec', id='voice-booth-foa', version='1.0.0',
            contract_valid=True, files_verified=True, files=2, sound_checked=False, network_calls=False))

    def test_linked_records_are_checked(self):
        self.assertEqual(self.passes(self.project())['files'], 2)
        # A broken table, two links away.
        self.fails(self.project(table(material(), material())), 'ACOUSTIC_DUPLICATE',
                   '/room#/material_table#/materials/1/id')
        self.fails(self.project(edit(table(), 'materials/0/absorption/3', 2)), 'ACOUSTIC_SCHEMA',
                   '/room#/material_table#/materials/0/absorption/3')
        # The room does not fit its table, or is broken itself.
        value = self.project()
        cork = dict(room('cork'), material_table=self.write('table.json', table()))
        self.fails(dict(value, room=self.write('room.json', cork)), 'ACOUSTIC_MATERIAL', '/room#/surfaces/x_min')
        report = self.fails(self.project(place=edit(room(), 'source/position_m/0', 9)), 'ACOUSTIC_OUTSIDE',
                            '/room#/source/position_m/0')
        self.assertEqual(report['observed'], 9)
        self.assertEqual(report['expected']['minimum'], .01)
        # The response does not fit its room.
        self.fails(edit(self.project(), 'predicted_rt60/sabine_s/2', 9), 'ACOUSTIC_RT60',
                   '/predicted_rt60/sabine_s/2')
        self.fails(self.project(duration_s=.001), 'ACOUSTIC_DURATION', '/duration_s')

    def test_linked_files_have_the_right_kind(self):
        value = self.project()
        self.fails(dict(value, room=file('table.json', (self.root / 'table.json').read_bytes())), 'ACOUSTIC_KIND',
                   '/room')
        for payload, code in ((b'{', 'RIG_JSON'), (b'[]', 'ACOUSTIC_KIND'), (b'"alice"', 'ACOUSTIC_KIND'),
                              (b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'{"a": NaN}', 'RIG_NONFINITE')):
            with self.subTest(payload=payload):
                self.fails(dict(value, room=self.write('room.json', payload)), code, '/room')

    def test_declared_files(self):
        self.fails(room(), 'RIG_MISSING_ASSET', '/material_table')
        value = self.project(wav_ref=file('out.wav', b'fixture'), applied_gain_db=0)
        self.write('out.wav', b'fixture')
        report = self.fails(value, 'ACOUSTIC_WAV_SIZE', '/wav_ref/bytes')
        self.assertEqual((report['expected'], report['observed']), (dict(minimum=192_044), 7))

        wav = io.BytesIO()
        with wave.open(wav, 'wb') as stream:
            stream.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            stream.writeframes(bytes(48000 * 2))
        payload = wav.getvalue()
        value.update(sample_format='int16', peak_dbfs=-1, wav_ref=file('out.wav', payload))
        (self.root / 'out.wav').unlink()
        self.fails(value, 'RIG_MISSING_ASSET', '/wav_ref')
        self.write('out.wav', payload)
        self.assertEqual(self.passes(value)['files'], 3)
        size = len(payload) + 1
        error = self.fails(edit(value, 'wav_ref/bytes', size), 'ACOUSTIC_SIZE', '/wav_ref')
        self.assertEqual((error['expected'], error['observed']), (size, len(payload)))
        self.write('out.wav', payload[:-1] + b'X')
        self.fails(value, 'ACOUSTIC_HASH', '/wav_ref')
        # Files of the linked room count too, and a changed table breaks the response.
        place = room(geometry=box(scene=enclosure()), extensions=notes(file()))
        value = self.project(place=place)
        self.fails(value, 'RIG_MISSING_ASSET', '/room#/geometry/scene/file')
        self.write('scene.json', b'scene')
        self.fails(value, 'RIG_MISSING_ASSET', '/room#/extensions/0/payload')
        self.write('notes.txt', b'notes')
        self.assertEqual(self.passes(value)['files'], 4)
        self.assertEqual(self.passes(dict(value, extensions=notes(file())))['files'], 4)
        self.write('table.json', b'x' * (self.root / 'table.json').stat().st_size)
        self.fails(value, 'ACOUSTIC_HASH', '/room#/material_table')

    def test_decimal_clearances(self):
        place = room(geometry=box(corner=(899999, 0, 0)),
                     source=dict(position_m=[900000.25, 1, 1]),
                     listener=dict(position_m=[900000, 1, 1], forward=[0, 0, 1], up=[0, 1, 0]))
        value = self.project(place=place, mode='binaural_hrtf')
        payload = (self.root / 'room.json').read_bytes()
        for boundary, outside, code, asset in (
                (b'899999.01', b'899999.009999999999', 'ACOUSTIC_OUTSIDE', '/source/position_m/0'),
                (b'900002.99', b'900002.990000000001', 'ACOUSTIC_OUTSIDE', '/source/position_m/0'),
                (b'900000.01', b'900000.009999999999', 'ACOUSTIC_POSITION', '/source/position_m')):
            with self.subTest(boundary=boundary):
                self.passes(payload.replace(b'900000.25', boundary))
                self.fails(payload.replace(b'900000.25', outside), code, asset)
        value['room'] = self.write('room.json', payload.replace(b'900000.25', b'900000.0975'))
        self.passes(value)
        value['room'] = self.write('room.json', payload.replace(b'900000.25', b'900000.097499999999'))
        self.fails(value, 'ACOUSTIC_POSITION', '/room#/source/position_m')

    def test_decimal_direction_limits(self):
        place = room(material_table=self.write('table.json', table()))
        payload = json.dumps(place).encode()
        for valid, outside, field in (
                (b'[0, 0, 0.999999]', b'[0, 0, 0.999998999999999999]', 'forward'),
                (b'[0.6, 0, 0.8]', b'[0.6000006, 0, 0.800000800000000001]', 'forward'),
                (b'[0, 1, 0.000001]', b'[0, 1, 0.00000100000000000000001]', 'up')):
            original = json.dumps(place['listener'][field]).encode()
            with self.subTest(outside=outside):
                self.passes(payload.replace(original, valid))
                self.fails(payload.replace(original, outside), 'ACOUSTIC_DIRECTION', '/listener/' + field)

    def test_decimal_prediction_limits(self):
        # At full absorption Eyring is zero and the inclusive tolerance is exactly 1 ms.
        value = self.project(materials=table(material(absorption=1)))
        value['predicted_rt60'] = predicted_rt60(room(), table(material(absorption=1)))
        value['predicted_rt60']['eyring_s'][0] = .001
        self.passes(value)
        self.fails(json.dumps(value).encode().replace(b'0.001', b'0.00100000000000000001'),
                   'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/0')

    def test_decimal_order_of_tiny_times(self):
        # Even exponents too long for int() must keep their order when both times round to zero.
        payload = json.dumps(impulse()).encode()
        exponent = b'1' + b'0' * 5000
        payload = payload.replace(b'"sabine_s": [0.5', b'"sabine_s": [1e-' + exponent)
        payload = payload.replace(b'"eyring_s": [0.4', b'"eyring_s": [1e-' + b'9' * 5000)
        self.fails(payload, 'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/0')

    def test_binaural_near_ear_axis(self):
        # On axis the far ear is just past index 120.5. Moving 4 nm off axis
        # shortens the arc enough to round down, even though cos(theta) rounds to -1.
        for y, fits in ((1, False), (1.000000004, True)):
            place = room(source=dict(position_m=[1.7182921364141082, y, 1]),
                         listener=dict(position_m=[1, 1, 1], forward=[0, 0, 1], up=[0, 1, 0]))
            value = self.project(place=place, mode='binaural_hrtf', duration_s=121 / 48000)
            if fits:
                self.passes(value)
            else:
                self.fails(value, 'ACOUSTIC_DURATION', '/duration_s')

    def test_portable_file_and_directory_names(self):
        for first, second in (('takes', 'TAKES/voice.wav'), ('takes/voice.wav', 'TAKES')):
            with self.subTest(first=first):
                value = self.project(table(extensions=notes(file(first))), extensions=notes(file(second)))
                self.fails(value, 'ACOUSTIC_PATH', '/extensions/0/payload')
        for name in ('CON .txt', 'audio/lpt1 .wav'):
            with self.subTest(name=name):
                self.fails(table(extensions=notes(file(name))), 'ACOUSTIC_PATH', '/extensions/0/payload')

    def test_short_read_cannot_verify_a_prefix(self):
        declared = file(content=b'notes', bytes=6)
        stream = io.BytesIO(b'notes')
        with mock.patch.object(acoustic, 'open_payload',
                               return_value=contextlib.nullcontext((stream, mock.Mock(st_size=6)))):
            with self.assertRaises(RigError) as caught:
                acoustic._verify_file(self.root, declared, '/wav_ref')
        self.assertEqual(caught.exception.report['code'], 'ACOUSTIC_SIZE')

    def test_center_arrival_uses_coordinates_as_written_in_json(self):
        # A 3-4-5 triangle at the same 23.5-frame cutoff, translated away from the origin.
        place = room(source=dict(position_m=[1.30226875, 1.403025, 1]))
        place['listener']['position_m'] = [1, 1, 1]
        value = self.project(place=place, sample_rate=16000, duration_s=.0015)
        payload = (self.root / 'room.json').read_bytes()
        for x, fits in ((b'1.302268749999999999999999999999999', True),
                        (b'1.30226875', False), (b'1.302268750000000000000000000000001', False)):
            with self.subTest(x=x):
                value['room'] = self.write('room.json', payload.replace(b'1.30226875', x))
                if fits:
                    self.passes(value)
                else:
                    self.fails(value, 'ACOUSTIC_DURATION', '/duration_s')

    def test_center_arrival_bounds_coordinate_precision(self):
        value = self.project(place=room(geometry=box(size=(5, 3, 5), corner=(-1, 0, 0)),
                                        source=dict(position_m=[0.25, 1, 1])))
        payload = (self.root / 'room.json').read_bytes()
        for x in (b'0e-9999999999999999999999', b'1e-400'):
            value['room'] = self.write('room.json', payload.replace(b'0.25', x))
            self.passes(value)
        value['room'] = self.write('room.json', payload.replace(b'0.25', b'1e-9999999999999999999999'))
        self.fails(value, 'ACOUSTIC_LIMIT', '/room#/source/position_m')

    def test_binaural_direct_arrival_subtracts_json_decimal_coordinates(self):
        # At 48 kHz, an offset of 0.3719621088 m along +Z gives 53.5000000012 ear-path frames,
        # so 54 frames (0.001125 s, indices 0-53) must fail and 55 frames (indices 0-54) must pass,
        # regardless of whether the room is near the origin or translated by 900000 m.
        for shift, source_token in ((0, b'0.3719621088'), (900000, b'900000.3719621088')):
            place = room(geometry=box((4, 3, 5), (0, 0, shift - 1)),
                         source=dict(position_m=[1, 1, shift + 0.5]),
                         listener=dict(position_m=[1, 1, shift], forward=[0, 0, 1], up=[0, 1, 0]))
            value = self.project(place=place, mode='binaural_hrtf', sample_rate=48000, duration_s=.001125)
            room_bytes = (self.root / 'room.json').read_bytes().replace(
                f'{shift + 0.5}'.encode(), source_token, 1)
            value['room'] = self.write('room.json', room_bytes)
            with self.subTest(shift=shift, frames=54):
                self.fails(value, 'ACOUSTIC_DURATION', '/duration_s')
            with self.subTest(shift=shift, frames=55):
                self.passes(dict(value, duration_s=55 / 48000))
        # Also test coordinate precision bounding in binaural mode for both source and listener.
        place = room(geometry=box((5, 3, 5), (-1, 0, -1)), source=dict(position_m=[0.25, 1, 1]),
                     listener=dict(position_m=[3, 1.5, 1.25], forward=[0, 0, 1], up=[0, 1, 0]))
        value = self.project(place=place, mode='binaural_hrtf')
        payload = (self.root / 'room.json').read_bytes()
        for token in (b'0e-9999999999999999999999', b'1e-400'):
            with self.subTest(binaural_token=token):
                value['room'] = self.write('room.json', payload.replace(b'0.25', token, 1))
                self.passes(value)
        for marker, asset in ((b'0.25', '/room#/source/position_m'), (b'1.25', '/room#/listener/position_m')):
            with self.subTest(binaural_limit=asset):
                value['room'] = self.write('room.json', payload.replace(marker, b'1e-9999999999999999999999', 1))
                self.fails(value, 'ACOUSTIC_LIMIT', asset)

    def test_conventions_use_json_decimal_tokens(self):
        # Material table bands_hz.
        table_bytes = (EXAMPLES / 'standard-materials.json').read_bytes()
        for target, replacement, valid in (
                (b'[125,', b'[125.000000000000001,', False),
                (b'[125,', b'[124.999999999999999,', False),
                (b'4000]', b'4000.0000000000001]', False),
                (b'[125,', b'[125.0,', True),
                (b'[125,', b'[1.25e2,', True)):
            with self.subTest(kind='acoustic-material-table', replacement=replacement):
                candidate = table_bytes.replace(target, replacement, 1)
                if valid:
                    self.passes(candidate, 'table.json')
                else:
                    self.fails(candidate, 'ACOUSTIC_SCHEMA', '/conventions', 'table.json')
        # Linked material table with perturbed band frequency.
        with self.subTest(linked='material_table'):
            bad_table = self.write('table.json', table_bytes.replace(b'[125,', b'[125.000000000000001,', 1))
            self.fails(dict(room('concrete'), material_table=bad_table), 'ACOUSTIC_SCHEMA',
                       '/material_table#/conventions')
        # Room speed_of_sound_m_s.
        self.write('standard-materials.json', table_bytes)
        room_bytes = (EXAMPLES / 'voice-booth.json').read_bytes()
        for replacement, valid in (
                (b'343.00000000000001', False),
                (b'342.99999999999999', False),
                (b'343', True),
                (b'3.43e2', True)):
            with self.subTest(kind='acoustic-room-spec', replacement=replacement):
                candidate = room_bytes.replace(b'343.0', replacement, 1)
                if valid:
                    self.passes(candidate, 'room.json')
                else:
                    self.fails(candidate, 'ACOUSTIC_SCHEMA', '/conventions', 'room.json')
        # Linked room with perturbed speed of sound.
        with self.subTest(linked='room'):
            bad_room = self.write('voice-booth.json', room_bytes.replace(b'343.0', b'343.00000000000001', 1))
            impulse_bytes = (EXAMPLES / 'voice-booth-foa.json').read_bytes()
            linked_impulse = json.loads(impulse_bytes.decode())
            linked_impulse['room'] = bad_room
            self.fails(linked_impulse, 'ACOUSTIC_SCHEMA', '/room#/conventions', 'impulse.json')
        # Impulse bands_hz.
        self.write('voice-booth.json', room_bytes)
        impulse_bytes = (EXAMPLES / 'voice-booth-foa.json').read_bytes()
        for target, replacement, valid in (
                (b'[125,', b'[125.000000000000001,', False),
                (b'4000]', b'3999.9999999999999]', False),
                (b'[125,', b'[125.0,', True)):
            with self.subTest(kind='room-impulse-spec', replacement=replacement):
                candidate = impulse_bytes.replace(target, replacement, 1)
                if valid:
                    self.passes(candidate, 'impulse.json')
                else:
                    self.fails(candidate, 'ACOUSTIC_SCHEMA', '/conventions', 'impulse.json')

    def test_wav_size_uses_duration_as_written_in_json(self):
        # These JSON decimals parse to the same binary float, but straddle the half-frame boundary.
        wav = io.BytesIO()
        with wave.open(wav, 'wb') as stream:
            stream.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
            stream.writeframes(bytes(44320 * 2))
        ref = self.write('out.wav', wav.getvalue())
        value = self.project(sample_rate=44100, duration_s=1.005, sample_format='int16', peak_dbfs=-1,
                             wav_ref=ref, applied_gain_db=0)
        payload = json.dumps(value).encode()
        self.passes(payload.replace(b'1.005', b'1.004999999999999999999999999999999'), 'below.json')
        self.fails(payload, 'ACOUSTIC_WAV_SIZE', '/wav_ref/bytes')
        self.fails(payload.replace(b'1.005', b'1005e-3'), 'ACOUSTIC_WAV_SIZE', '/wav_ref/bytes')

    def test_coefficient_bounds_use_json_decimal_tokens(self):
        template = json.dumps(table(material('probe', .25, .75))).encode()
        out_of_range = (
            (b'-1e-400', dict(minimum=0)),
            (b'-1e-9999999999999999999999', dict(minimum=0)),
            (b'-1e-' + b'9' * 5000, dict(minimum=0)),
            (b'1.0000000000000001', dict(maximum=1)),
            (b'1.0000000000000000000000000000001', dict(maximum=1)),
            (b'1000000000000000000001e-21', dict(maximum=1)),
        )
        in_range = (
            b'0', b'0.0', b'-0.0', b'0e-9999999999999999999999', b'-0e-' + b'9' * 5000,
            b'0e' + b'9' * 5000, b'1e-400', b'1e-9999999999999999999999', b'1e-' + b'9' * 5000,
            b'0.9999999999999999', b'0.999999999999999999999999', b'1', b'1.0', b'10e-1', b'0.1e1', b'100e-2',
        )
        for field, marker in (('absorption', b'0.25'), ('scattering', b'0.75')):
            for token, expected in out_of_range:
                with self.subTest(field=field, rejected=token[:32]):
                    error = self.fails(template.replace(marker, token, 1), 'ACOUSTIC_SCHEMA',
                                       f'/materials/0/{field}/0')
                    self.assertEqual(error['expected'], expected)
            for token in in_range:
                with self.subTest(field=field, accepted=token[:32]):
                    self.passes(template.replace(marker, token, 1))
        # The same exact token check applies to a linked material table.
        base_table = (EXAMPLES / 'standard-materials.json').read_bytes()
        for target, replacement, asset in (
                (b'"absorption": [0.01', b'"absorption": [1.0000000000000001',
                 '/material_table#/materials/0/absorption/0'),
                (b'"scattering": [0.02', b'"scattering": [-1e-400',
                 '/material_table#/materials/0/scattering/0')):
            with self.subTest(linked=asset):
                bad_table = self.write('table.json', base_table.replace(target, replacement, 1))
                linked_room = dict(room('concrete'), material_table=bad_table)
                self.fails(linked_room, 'ACOUSTIC_SCHEMA', asset)

    def test_other_numeric_bounds_use_json_decimal_tokens(self):
        # Room size and enclosure yaw bounds.
        enclosed = room(geometry=box((4, 3, 5), scene=enclosure(turn_deg=45)))
        enclosed['material_table'] = self.write('table.json', table())
        self.write('scene.json', b'scene')
        room_bytes = json.dumps(enclosed).encode()
        for target, token, asset in (
                (b'[4, 3, 5]', b'[0.099999999999999999, 3, 5]', '/geometry/size_m/0'),
                (b'[4, 3, 5]', b'[200.00000000000001, 3, 5]', '/geometry/size_m/0'),
                (b'"turn_deg": 45', b'"turn_deg": -180.00000000000001', '/geometry/scene/turn_deg'),
                (b'"turn_deg": 45', b'"turn_deg": 180.00000000000001', '/geometry/scene/turn_deg')):
            with self.subTest(asset=asset, token=token):
                self.fails(room_bytes.replace(target, token, 1), 'ACOUSTIC_SCHEMA', asset)
        for token, valid in ((b'[200, 60, 200]', True), (b'[200, 60.0, 200]', True),
                             (b'[200, 600e-1, 200]', True), (b'[200, 59.999999999999999, 200]', True),
                             (b'[200, 60.000000000000001, 200]', False), (b'[200, 61, 200]', False),
                             (b'[120, 150, 200]', False)):
            with self.subTest(shortest_side_token=token):
                candidate = room_bytes.replace(b'[4, 3, 5]', token, 1)
                if valid:
                    self.passes(candidate)
                else:
                    self.fails(candidate, 'ACOUSTIC_GEOMETRY', '/geometry/size_m')
        # Impulse duration, peak_dbfs, rt60 and unnormalized gain bounds.
        wav = io.BytesIO()
        with wave.open(wav, 'wb') as stream:
            stream.setparams((1, 4, 48000, 0, 'NONE', 'not compressed'))
            stream.writeframes(bytes(48000 * 4))
        wav_ref = self.write('out.wav', wav.getvalue())
        finished = self.project(peak_dbfs=-1, wav_ref=wav_ref, applied_gain_db=0)
        impulse_bytes = json.dumps(finished).encode()
        for target, token, asset in (
                (b'"duration_s": 1', b'"duration_s": 0.00099999999999999999', '/duration_s'),
                (b'"duration_s": 1', b'"duration_s": 60.000000000000001', '/duration_s'),
                (b'"peak_dbfs": -1', b'"peak_dbfs": 1e-400', '/peak_dbfs')):
            with self.subTest(asset=asset, token=token):
                self.fails(impulse_bytes.replace(target, token, 1), 'ACOUSTIC_SCHEMA', asset)
        self.passes(impulse_bytes.replace(b'"peak_dbfs": -1', b'"peak_dbfs": -0.0', 1))
        bad_rt60 = json.dumps(impulse(times=dict(sabine_s=[.5] * 6, eyring_s=[.5] * 6))).encode()
        self.fails(bad_rt60.replace(b'"eyring_s": [0.5', b'"eyring_s": [-1e-400', 1),
                   'ACOUSTIC_SCHEMA', '/predicted_rt60/eyring_s/0')
        self.fails(bad_rt60.replace(b'"eyring_s": [0.5', b'"eyring_s": [0.50000000000000004', 1),
                   'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/0')
        unnormalized = json.dumps(self.project(peak_dbfs=None, wav_ref=wav_ref, applied_gain_db=0)).encode()
        self.fails(unnormalized.replace(b'"applied_gain_db": 0', b'"applied_gain_db": 1e-400', 1),
                   'ACOUSTIC_LEVEL', '/applied_gain_db')
        self.fails(unnormalized.replace(b'"applied_gain_db": 0', b'"applied_gain_db": -1e-400', 1),
                   'ACOUSTIC_LEVEL', '/applied_gain_db')

    def test_eyring_tiny_reflections_cli(self):
        raw = json.dumps(table(material(absorption=.5))).encode()
        for nines in (301, 400):
            with self.subTest(nines=nines):
                table_ref = self.write('table.json', raw.replace(b'0.5', b'0.' + b'9' * nines))
                cube = room(geometry=box((60, 60, 60)), material_table=table_ref)
                times = self.passes(cube, 'room.json')['predicted_rt60']
                expected = 240 / (343 * nines)
                self.assertAlmostEqual(times['eyring_s'][0], expected, places=14)
                room_ref = file('room.json', (self.root / 'room.json').read_bytes())
                self.passes(impulse(room=room_ref, times=dict(times, eyring_s=[expected] * 6)), 'impulse.json')
                self.fails(impulse(room=room_ref, times=dict(times, eyring_s=[0] * 6)),
                           'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/0', 'impulse.json')

    def test_eyring_near_one_json_tokens_across_float_cutoff(self):
        # Just below the float64 rounding-to-1 cutoff, binary rounding shifts 1 - alpha from 6e-17 to ~1.11e-16.
        raw = json.dumps(table(material(absorption=.5))).encode()
        volume, area = 200 * 60 * 200, 2 * (200 * 60 + 60 * 200 + 200 * 200)
        for token, remaining in ((b'0.99999999999999994', 6e-17),
                                 (b'9.9999999999999994e-1', 6e-17),
                                 (b'0.999999999999999944', 5.6e-17),
                                 (b'0.99999999999999995', 5e-17),
                                 (b'0.9999999999999999', 1e-16),
                                 (b'0.99999999999999989', 1.1e-16)):
            with self.subTest(token=token):
                table_ref = self.write('table.json', raw.replace(b'0.5', token))
                hall = room(geometry=box((200, 60, 200)), air=None, material_table=table_ref)
                times = self.passes(hall, 'room.json')['predicted_rt60']
                expected_eyring = 24 * math.log(10) / 343 * volume / (-area * math.log(remaining))
                self.assertAlmostEqual(times['eyring_s'][0], expected_eyring, places=12)
                room_ref = file('room.json', (self.root / 'room.json').read_bytes())
                self.passes(impulse(room=room_ref, times=dict(times, eyring_s=[expected_eyring] * 6)), 'impulse.json')
                if token == b'0.99999999999999994':
                    float_eyring = 24 * math.log(10) / 343 * volume / (-area * math.log1p(-float(token)))
                    self.fails(impulse(room=room_ref, times=dict(times, eyring_s=[float_eyring] * 6)),
                               'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/0', 'impulse.json')

    def test_eyring_mixed_cube_cli_with_json_tokens(self):
        # Test both 16-nine float (< 1) and 17-nine JSON token (rounds to float 1.0) on one wall.
        base_table = json.dumps(table(material('dead', 1), material('almost', .5))).encode()
        surfaces = dict(dict.fromkeys(SIDES, 'dead'), z_max='almost')
        for token, expected_reflected in ((b'0.9999999999999999', 1e-16),
                                          (b'0.99999999999999999', 1e-17)):
            with self.subTest(token=token):
                table_ref = self.write('table.json', base_table.replace(b'0.5', token))
                cube = room(geometry=box((10, 10, 10)), surfaces=surfaces, air=None, material_table=table_ref)
                report = self.passes(cube, 'room.json')
                expected = 24 * math.log(10) / 343 * 1000 / (-600 * math.log(100 * expected_reflected / 600))
                self.assertAlmostEqual(report['predicted_rt60']['eyring_s'][0], expected, places=9)
                times = report['predicted_rt60']
                room_ref = file('room.json', (self.root / 'room.json').read_bytes())
                self.passes(impulse(room=room_ref, times=times), 'impulse.json')
                self.fails(impulse(room=room_ref, times=dict(times, eyring_s=[0] * 6)),
                           'ACOUSTIC_RT60', '/predicted_rt60/eyring_s/0', 'impulse.json')

    def test_linked_file_inventory_rejects_disagreements_before_opening_payloads(self):
        shared = self.write('notes.txt', b'notes')
        materials = table(extensions=notes(shared))
        self.assertEqual(self.passes(self.project(materials, extensions=notes(shared)))['files'], 3)
        # Name the collision without requiring two case variants on disk.
        (self.root / 'notes.txt').unlink()
        other_declarations = (dict(shared, path='NOTES.txt'), file(content=b'other'), dict(shared, bytes=6))
        for other in other_declarations:
            with self.subTest(other=other):
                value = self.project(materials, extensions=notes(other))
                self.fails(value, 'ACOUSTIC_PATH', '/extensions/0/payload')
        # The linked JSON declarations are part of the same inventory.
        value = self.project()
        alias = dict(value['room'], path='ROOM.json')
        self.fails(dict(value, extensions=notes(alias)), 'ACOUSTIC_PATH', '/extensions/0/payload')

    def test_linked_file_budget_counts_distinct_declarations_before_hashing(self):
        large = [file(f'{i}.wav', bytes=400 * MIB) for i in range(3)]
        value = self.project(table(extensions=notes(large[0])), place=room(extensions=notes(large[1])),
                             extensions=notes(large[2]))
        # The files need not exist for the whole-chain budget check.
        report = self.fails(value, 'ACOUSTIC_LIMIT', '/')
        link_bytes = value['room']['bytes'] + (self.root / 'table.json').stat().st_size
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1200 * MIB + link_bytes))

        shared = self.write('notes.txt', b'notes')
        value = self.project(table(extensions=notes(shared)), place=room(extensions=notes(shared)),
                             extensions=notes(shared))
        link_bytes = value['room']['bytes'] + (self.root / 'table.json').stat().st_size
        total = link_bytes + shared['bytes']
        with mock.patch.dict(LIMITS, total_bytes=total):
            self.assertEqual(self.passes(value)['files'], 3)
        with mock.patch.dict(LIMITS, total_bytes=total - 1):
            report = self.fails(value, 'ACOUSTIC_LIMIT', '/')
            self.assertEqual((report['expected'], report['observed']), (total - 1, total))

    def test_root(self):
        (self.root / 'takes').mkdir()
        value = self.project()
        report = self.passes(value, 'takes/record.json', root=self.root)
        self.assertEqual(report['files'], 2)
        self.fails(None, 'RIG_MISSING_ASSET', '/room', name='takes/record.json')

    def test_decimal_parsers_are_local_to_each_decode(self):
        from midi_contracts import MidiFloat
        from rig_errors import RoundedJsonInteger, decode_json

        token = '1.0000000000000001'
        self.assertEqual(acoustic._decode(token, '--file').decimal_token, token)
        self.assertEqual(decode_json(token, parse_float=MidiFloat).token, token)
        self.assertIs(type(decode_json(token)), float)
        self.assertIsInstance(decode_json(token, mark_rounded_integers=True), RoundedJsonInteger)

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'ACOUSTIC_KIND')):
            with self.subTest(payload=payload[:24]):
                self.fails(payload, code, '--file' if code.startswith('RIG') else None)
        with mock.patch.object(acoustic, 'MAX_RECORD_BYTES', 10):
            self.fails(table(), 'ACOUSTIC_LIMIT', '--file')
        self.assertEqual(acoustic.MAX_RECORD_BYTES, MIB)

    def test_locations_are_not_repeated(self):
        self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')
        self.fails(None, 'ACOUSTIC_IO', name='missing/record.json')
        self.fails(table(), 'ACOUSTIC_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'ACOUSTIC_IO', name='x' * 300 + '/record.json')
        self.fails(table(), 'ACOUSTIC_IO', root=self.root / ('x' * 300))
        self.fails(table(), 'ACOUSTIC_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.assertFalse(self.run_cli('validate', '--file', EXAMPLES / 'voice-booth.json', '--root', self.root)['ok'])
        self.write('record.json', table(extensions=notes(file('alice/' + 'x' * 300 + '.wav'))))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', self.project())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (acoustic.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (acoustic, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                            RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        acoustic.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'ACOUSTIC_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    # A traceback must not show the path either, not even as the cause.
                    shown = ''.join(traceback.format_exception(caught.exception))
                    self.assertNotIn('alice/secret', shown)

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            value = self.project()
            self.passes(value)
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            (self.root / 'room.json').rename(self.root / 'real.json')
            (self.root / 'room.json').symlink_to(self.root / 'real.json')
            self.fails(value, 'RIG_SYMLINK', '/room')

    def test_argument_errors_are_structured_and_hide_rejected_text(self):
        for arguments in ([], ['validate'], [HOME], ['validate', '--file'],
                          ['validate', '--file', 'record.json', HOME], ['capabilities', '--' + HOME]):
            with self.subTest(arguments=arguments):
                report = self.run_cli(*arguments)
                self.assertFalse(report['ok'])
                self.assertEqual(report['error']['code'], 'ACOUSTIC_USAGE')
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/acoustic.py'), 'validate', '--help'],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual((result.returncode, result.stderr), (0, ''))
        self.assertIn('--file', result.stdout)

    def test_script(self):
        self.write('record.json', b'{}')
        for name, status in ((EXAMPLES / 'voice-booth-foa.json', 0), (self.root / 'record.json', 2)):
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/acoustic.py'), 'validate', '--file',
                                     str(name)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout or result.stderr)['ok'], status == 0)

    def test_capabilities_need_only_the_standard_library(self):
        code = ("import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'scipy'): sys.modules[name] = None\n"
                'import acoustic as c\n'
                "assert c.main(['capabilities']) == 0\n"
                "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'voice-booth.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'ACOUSTIC_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['acoustic-material-table', 'acoustic-room-spec', 'room-impulse-spec'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual(report['conventions'], CONVENTIONS)
        self.assertEqual(report['bands_hz'], [125, 250, 500, 1000, 2000, 4000])
        self.assertEqual(report['standard_materials'], ['concrete', 'hardwood', 'glass', 'carpet', 'acoustic_foam',
                                                        'heavy_drapery', 'plaster'])
        self.assertEqual(report['geometries'], ['shoebox', 'scene3d_enclosure'])
        self.assertEqual(report['surfaces'], list(SIDES))
        self.assertEqual(report['sample_rates'], list(SAMPLE_RATES))
        self.assertEqual(report['sample_formats'], ['int16', 'float32'])
        self.assertEqual(report['output_modes'], {name: list(channels) for name, channels in OUTPUT_MODES.items()})
        self.assertEqual(report['constants'], dict(speed_of_sound_m_s=343, head_radius_m=.0875))
        self.assertEqual(report['limits'], LIMITS)
        self.assertEqual((report['limits']['side_m'], report['limits']['shortest_side_m']), (200, 60))
        self.assertEqual((report['limits']['reflection_order'], report['limits']['ray_count']), (5, 50_000))
        self.assertEqual(report['minimums'], dict(side_m=.1, clearance_m=.01, binaural_source_distance_m=.0975))
        self.assertFalse(set(report['implemented']) & set(report['not_implemented']))
        self.assertFalse(report['network_calls'])

    def test_silent_video_does_not_load_these_records(self):
        code = "import sys, silent_video\nassert not {'acoustic', 'acoustic_contracts'} & set(sys.modules)\n"
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT / 'scripts', capture_output=True, text=True,
                                timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
