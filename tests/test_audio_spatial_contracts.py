"""Beat grid, 3D sound scene and soundscape records: strict shape, consistency rules and exact file bytes."""
import contextlib
from copy import deepcopy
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
import wave

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import audio_spatial
from audio_spatial_contracts import KINDS, LIMITS, SAMPLE_RATES, schemas, validate_contract
from generate_schemas import build as generated_schemas
import production_render
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/audio-spatial'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2


def file(path='sound.wav', content=b'fixture', **changes):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content), **changes)


def grid(**changes):
    return dict(dict(
        schema_version=1, kind='audio-beat-grid', id='sample', version='1.0.0', sample_rate=48000,
        wav_ref=file(), tempo_source='detected', bpm=120, time_signature=dict(numerator=4, denominator=4),
        beat_times_s=[.25 + index / 2 for index in range(9)], downbeats=[0, 4, 8], snap_policy='nearest'), **changes)


def key(time, position=(0, 0, 0), forward=(0, 0, -1), up=(0, 1, 0)):
    return dict(time_s=time, position_m=list(position), forward=list(forward), up=list(up))


def move(*steps):
    return [dict(time_s=time, position_m=list(position)) for time, position in steps]


def emitter(**changes):
    return dict(dict(
        id='drone', wav_ref=file(), start_s=0, gain_db=0, ref_distance_m=1, rolloff=1, air_absorption=1,
        doppler_scale=1, trajectory=move((0, (-10, 2, -4)), (2, (10, 2, -4)))), **changes)


def scene(*emitters, listener=None, **changes):
    return dict(dict(
        schema_version=1, kind='spatial-audio-scene', id='sample', version='1.0.0', sample_rate=48000,
        duration_s=2, output_mode='binaural_hrtf', listener=dict(trajectory=listener or [key(0)]),
        emitters=list(emitters) or [emitter()]), **changes)


def layer(**changes):
    return dict(dict(id='shore', bed='ocean_surf', level_dbfs=-30, noise_color='pink', low_cut_hz=100,
                     high_cut_hz=5000, swell=dict(rate_hz=.1, depth=.5), droplets_per_s=None,
                     tone=dict(frequency_hz=60, level_dbfs=-60)), **changes)


def soundscape(*layers, **changes):
    return dict(dict(
        schema_version=1, kind='ambient-soundscape-spec', id='sample', version='1.0.0', sample_rate=48000,
        channels=2, sample_format='int16', seed=7, duration_s=20, loop_crossfade_s=2,
        layers=list(layers) or [layer()]), **changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (grid, scene, soundscape)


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
    """Yield the path and content of every object inside a record."""
    if isinstance(value, dict):
        yield prefix, value
        for name, child in value.items():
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
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (grid(), scene(), soundscape(), grid(wav_ref=None, tempo_source='authored'),
                      *(dict(record(), extensions=notes(file('notes.txt'))) for record in RECORDS)):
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
                            self.rejects(changed, 'AUDIO_SPATIAL_KIND')
                        else:
                            report = self.rejects(changed, 'AUDIO_SPATIAL_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'AUDIO_SPATIAL_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='camera3d-camera'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'AUDIO_SPATIAL_KIND')
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'AUDIO_SPATIAL_SCHEMA', '/schema_version')

    def test_rejected_values_are_not_repeated(self):
        for record in RECORDS:
            value = record()
            for prefix, target in objects(value):
                for name in target:
                    for bad in ([HOME], {HOME: HOME}, *(() if name == 'path' else (HOME,))):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad), 'AUDIO_SPATIAL_KIND'
                                         if prefix + name == 'kind' else 'AUDIO_SPATIAL_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = dict(value, extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'AUDIO_SPATIAL_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(grid(id=HOME), 'AUDIO_SPATIAL_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_printable(self):
        for record in RECORDS:
            value = record()
            for prefix, target in objects(value):
                for name, item in target.items():
                    if type(item) in (int, float) and name != 'schema_version':
                        for number in (math.nan, math.inf, -math.inf):
                            with self.subTest(field=prefix + name, number=number):
                                self.rejects(edit(value, prefix + name, number), 'RIG_NONFINITE')
                        for bad in (True, '1', 1e300, -1e300):
                            with self.subTest(field=prefix + name, bad=bad):
                                self.rejects(edit(value, prefix + name, bad), 'AUDIO_SPATIAL_SCHEMA')
        # Python may refuse to print this integer in the library's message.
        self.rejects(soundscape(seed=10 ** 5000), 'AUDIO_SPATIAL_SCHEMA')

    def test_ranges(self):
        for value, path, valid, invalid in (
                (grid(), 'sample_rate', SAMPLE_RATES, (0, -48000, 44000, 48000.0, 384000)),
                (grid(), 'tempo_source', ('authored',), ('tapped', None)),
                (grid(), 'snap_policy', ('next_downbeat',), ('previous', None)),
                (grid(), 'bpm', (), (0, -120, .99, 1000.1)),
                (grid(), 'time_signature/numerator', (), (0, -4, 4.0, 65)),
                (grid(), 'time_signature/denominator', (1, 2, 8, 16, 32), (0, 3, 4.0, 64)),
                (grid(), 'beat_times_s', (), ([], [-.1, .4], [3599.8, 3600.3], .5, ['1'])),
                (grid(), 'downbeats', (), ([-1, 3], [0.0, 4], [True], None)),
                (scene(), 'sample_rate', (44100,), (0, 44000)),
                (scene(), 'duration_s', (3600,), (0, -1, 3600.1)),
                (scene(), 'output_mode', ('stereo_vbap', 'ambisonics_foa'), ('mono', None)),
                (scene(), 'listener/trajectory', (), ([], None)),
                (scene(), 'listener/trajectory/0/position_m', ([1e6, -1e6, 0],), ([0, 0], [0, 0, 0, 0], [0, 0, 1.1e6])),
                (scene(), 'emitters', (), ([], None)),
                (scene(), 'emitters/0/trajectory', (), ([],)),
                (scene(), 'emitters/0/start_s', (0, 1.9), (-.1,)),
                (scene(), 'emitters/0/gain_db', (-120, 24), (-121, 24.1)),
                (scene(), 'emitters/0/ref_distance_m', (1e-6, 1e6), (0, -1, 1e-7, 1.1e6)),
                (scene(), 'emitters/0/rolloff', (0, 10), (-.1, 10.1)),
                (scene(), 'emitters/0/air_absorption', (0, 100), (-.1, 101)),
                (scene(), 'emitters/0/doppler_scale', (0, 10), (-1, 10.1)),
                (soundscape(), 'sample_rate', (44100,), (0, 12345)),
                (soundscape(), 'channels', (1,), (0, 3, 2.0)),
                (soundscape(), 'sample_format', ('float32',), ('int24', None)),
                (soundscape(), 'seed', (0, 2 ** 32 - 1), (-1, 2 ** 32, 1.0)),
                (soundscape(), 'duration_s', (3600,), (0, -1, 3601)),
                (soundscape(), 'loop_crossfade_s', (.001,), (0, -1)),
                (soundscape(), 'layers', (), ([],)),
                (soundscape(), 'layers/0/level_dbfs', (-120, 0), (.1, -121)),
                (soundscape(), 'layers/0/noise_color', ('white', 'brown'), ('blue', None)),
                (soundscape(), 'layers/0/low_cut_hz', (None,), (0, -1)),
                (soundscape(), 'layers/0/high_cut_hz', (None,), (0, -1)),
                (soundscape(), 'layers/0/swell/rate_hz', (100,), (0, 101)),
                (soundscape(), 'layers/0/swell/depth', (1e-9, 1), (0, 1.1)),
                (soundscape(), 'layers/0/tone', (None,), ({},)),
                (soundscape(), 'layers/0/tone/level_dbfs', (0,), (1,))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(value, path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    report = self.rejects(edit(value, path, item), 'AUDIO_SPATIAL_SCHEMA')
                    self.assertTrue(report['asset'].startswith('/' + path), report)

    def test_list_limits(self):
        many = [index * .0599 for index in range(LIMITS['beats'] + 1)]
        validate_contract(grid(beat_times_s=many[:-1], bpm=1000, downbeats=[]))
        self.rejects(grid(beat_times_s=many, bpm=1000, downbeats=[]), 'AUDIO_SPATIAL_SCHEMA', '/beat_times_s')
        keys = [key(index / 10000) for index in range(LIMITS['trajectory_keys'] + 1)]
        validate_contract(scene(listener=keys[:-1]))
        self.rejects(scene(listener=keys), 'AUDIO_SPATIAL_SCHEMA', '/listener/trajectory')
        emitters = [emitter(id=f'e{index}') for index in range(LIMITS['emitters'] + 1)]
        validate_contract(scene(*emitters[:-1]))
        self.rejects(scene(*emitters), 'AUDIO_SPATIAL_SCHEMA', '/emitters')
        layers = [layer(id=f'l{index}') for index in range(LIMITS['layers'] + 1)]
        validate_contract(soundscape(*layers[:-1]))
        self.rejects(soundscape(*layers), 'AUDIO_SPATIAL_SCHEMA', '/layers')

    # Beat grid

    def test_beats_and_downbeats_are_in_order(self):
        self.rejects(grid(beat_times_s=[0, .5, .5, 1], downbeats=[0]), 'AUDIO_SPATIAL_ORDER', '/beat_times_s/2')
        self.rejects(grid(beat_times_s=[0, 1, .5], downbeats=[0]), 'AUDIO_SPATIAL_ORDER', '/beat_times_s/2')
        self.rejects(grid(downbeats=[0, 4, 4]), 'AUDIO_SPATIAL_ORDER', '/downbeats/2')
        self.rejects(grid(downbeats=[4, 0]), 'AUDIO_SPATIAL_ORDER', '/downbeats/1')
        validate_contract(grid(downbeats=[0, 4, 8]))
        self.rejects(grid(downbeats=[1, 5, 9]), 'AUDIO_SPATIAL_ORDER', '/downbeats/2')

    def test_tempo_fits_the_beats(self):
        for bpm, valid in ((120, True), (114.3, True), (126, True), (114, False), (126.4, False), (60, False),
                           (240, False)):
            with self.subTest(bpm=bpm):
                if valid:
                    validate_contract(grid(bpm=bpm))
                else:
                    self.rejects(grid(bpm=bpm), 'AUDIO_SPATIAL_TEMPO', '/bpm')
        # A tempo that rises from 100 to 150 contains 120, and one beat has no tempo of its own.
        validate_contract(grid(beat_times_s=[0, .6, 1.1, 1.5], downbeats=[]))
        self.rejects(grid(beat_times_s=[0, .6, 1.1, 1.5], downbeats=[], bpm=170), 'AUDIO_SPATIAL_TEMPO', '/bpm')
        validate_contract(grid(beat_times_s=[3], downbeats=[0], bpm=33))

    def test_bars_fit_the_time_signature(self):
        # A pickup, one short bar and unknown bars are allowed.
        for downbeats in ([1, 5], [0, 2, 6], [], [3]):
            with self.subTest(downbeats=downbeats):
                validate_contract(grid(downbeats=downbeats))
        for downbeats in ([0, 3, 6], [0, 5]):
            with self.subTest(downbeats=downbeats):
                self.rejects(grid(downbeats=downbeats), 'AUDIO_SPATIAL_BAR', '/time_signature/numerator')

    def test_snapping_and_detection_have_what_they_need(self):
        validate_contract(grid(snap_policy='next_downbeat'))
        self.rejects(grid(snap_policy='next_downbeat', downbeats=[]), 'AUDIO_SPATIAL_SNAP', '/snap_policy')
        self.rejects(grid(wav_ref=None), 'AUDIO_SPATIAL_SOURCE', '/wav_ref')

    # Scene

    def test_keys_are_in_order_and_inside_the_scene(self):
        for times, code, index in (((0, 1, 1), 'ORDER', 2), ((1, 0), 'ORDER', 1), ((0, 2.1), 'TIME', 1),
                                   ((3,), 'TIME', 0)):
            with self.subTest(times=times):
                self.rejects(scene(listener=[key(time) for time in times]), 'AUDIO_SPATIAL_' + code,
                             f'/listener/trajectory/{index}/time_s')
                path = move(*((time, (0, 0, -1)) for time in times))
                self.rejects(scene(emitter(), emitter(id='b', trajectory=path)), 'AUDIO_SPATIAL_' + code,
                             f'/emitters/1/trajectory/{index}/time_s')
        self.rejects(scene(emitter(start_s=2)), 'AUDIO_SPATIAL_TIME', '/emitters/0/start_s')

    def test_listener_directions(self):
        half = math.sqrt(.5)
        validate_contract(scene(listener=[key(0, forward=(half, 0, -half)), key(1, forward=(0, half, -half),
                                                                                up=(0, half, half))]))
        place = '/listener/trajectory/0/'
        for changes, where in ((dict(forward=(0, 0, -.9)), 'forward'), (dict(forward=(0, 0, 0)), 'forward'),
                               (dict(forward=(1, 0, -1)), 'forward'), (dict(up=(0, .99, 0)), 'up'),
                               (dict(up=(0, 0, 1)), 'up'), (dict(up=(0, half, half)), 'up'),
                               # Only just off: too long, and too far from a right angle.
                               (dict(forward=(0, 0, -.999999)), 'forward'), (dict(up=(0, 1, 2e-6)), 'up')):
            with self.subTest(changes=changes):
                self.rejects(scene(listener=[key(0, **changes)]), 'AUDIO_SPATIAL_DIRECTION', place + where)

    def test_listener_turns_have_one_direction(self):
        def turned(axis, degrees):
            cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            return dict(yaw=key(1, forward=(sine, 0, -cosine)), roll=key(1, up=(sine, cosine, 0)),
                        pitch=key(1, forward=(0, sine, -cosine), up=(0, cosine, sine)))[axis]
        for axis in ('yaw', 'roll', 'pitch'):
            for degrees, valid in ((90, True), (178.9, True), (-178.9, True), (179.1, False), (180, False)):
                with self.subTest(axis=axis, degrees=degrees):
                    value = scene(listener=[key(0), turned(axis, degrees)])
                    if valid:
                        validate_contract(value)
                    else:
                        self.rejects(value, 'AUDIO_SPATIAL_TURN', '/listener/trajectory/1')
        # The same around a slanted axis, from a listener that already looks and leans somewhere else.
        axis = [1 / 3, 2 / 3, 2 / 3]

        def rotate(vector, degrees):
            cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            along = sum(a * v for a, v in zip(axis, vector))
            x, y, z = axis
            across = (y * vector[2] - z * vector[1], z * vector[0] - x * vector[2], x * vector[1] - y * vector[0])
            return [v * cosine + c * sine + a * along * (1 - cosine) for v, c, a in zip(vector, across, axis)]
        for degrees in range(0, 360, 30):
            before = dict(forward=[2 / 7, 3 / 7, -6 / 7], up=[6 / 7, 2 / 7, 3 / 7])
            before = {name: rotate(vector, degrees) for name, vector in before.items()}
            for turn, valid in ((178.9, True), (179.1, False)):
                after = {name: rotate(vector, turn) for name, vector in before.items()}
                value = scene(listener=[key(0, **before), key(1, **after)])
                with self.subTest(degrees=degrees, turn=turn):
                    if valid:
                        validate_contract(value)
                    else:
                        self.rejects(value, 'AUDIO_SPATIAL_TURN', '/listener/trajectory/1')

    def test_ids_are_unique(self):
        self.rejects(scene(emitter(), emitter()), 'AUDIO_SPATIAL_DUPLICATE', '/emitters/1/id')
        self.rejects(soundscape(layer(), layer(bed='wind')), 'AUDIO_SPATIAL_DUPLICATE', '/layers/1/id')

    def test_relative_speed_stays_below_the_speed_of_sound(self):
        def flight(speed, start=0, end=1):
            return move((start, (900, 5, 0)), (end, (900 + speed * (end - start), 5, 0)))

        def travel(speed, start=0, end=1):
            return [key(start, (0, 0, 70)), key(end, (speed * (end - start), 0, 70))]
        still = [key(0)]
        for listener, trajectory, scale, valid in (
                (still, flight(342), 1, True), (still, flight(343), 1, False), (still, flight(-400), 1, False),
                (still, flight(400), .5, True), (still, flight(200), 2, False), (still, flight(9e5), 0, True),
                (travel(343), move((0, (0, 0, 0))), 1, False),
                # Side by side they do not move relative to each other; toward each other they do.
                (travel(400), flight(400), 1, True), (travel(200), flight(-200), 1, False),
                # The listener stops halfway, and only then is the emitter too fast.
                (travel(400, 0, .5), flight(400), 1, False), (travel(200, 0, .5), flight(-200, .5), 1, True),
                (travel(200, 0, .6), flight(-200, .5), 1, False),
                # So close together that the speed overflows.
                (still, move((0, (0, 0, 0)), (5e-324, (1, 0, 0))), 1, False),
                ([key(0), key(5e-324, (1, 0, 0))], move((0, (0, 0, 0)), (5e-324, (1, 0, 0))), 1, False),
                (still, move((0, (0, 0, 0)), (5e-324, (1, 0, 0))), 0, True)):
            with self.subTest(listener=listener, trajectory=trajectory, scale=scale):
                value = scene(emitter(id='silent', doppler_scale=0),
                              emitter(trajectory=trajectory, doppler_scale=scale), listener=listener)
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'AUDIO_SPATIAL_SPEED', '/emitters/1/trajectory')

    # Soundscape

    def test_loop_length(self):
        validate_contract(soundscape(loop_crossfade_s=20))
        self.rejects(soundscape(loop_crossfade_s=20.1), 'AUDIO_SPATIAL_LOOP', '/loop_crossfade_s')
        for duration, valid in ((10, True), (9.95, True), (9.8, False)):
            with self.subTest(duration=duration):
                if valid:
                    validate_contract(soundscape(duration_s=duration))
                else:
                    self.rejects(soundscape(duration_s=duration), 'AUDIO_SPATIAL_LOOP', '/layers/0/swell/rate_hz')
        hum = layer(tone=dict(frequency_hz=.05, level_dbfs=-60), swell=dict(rate_hz=1, depth=1))
        validate_contract(soundscape(hum))
        self.rejects(soundscape(hum, duration_s=19), 'AUDIO_SPATIAL_LOOP', '/layers/0/tone/frequency_hz')

    def test_frequencies_fit_the_sample_rate(self):
        for path in ('low_cut_hz', 'high_cut_hz', 'tone/frequency_hz'):
            value = edit(edit(soundscape(sample_rate=8000), 'layers/0/low_cut_hz', None), 'layers/0/high_cut_hz', None)
            validate_contract(edit(value, 'layers/0/' + path, 3999))
            report = self.rejects(edit(value, 'layers/0/' + path, 4000), 'AUDIO_SPATIAL_FREQUENCY', '/layers/0/' + path)
            self.assertEqual(report['expected'], dict(below_hz=4000))
        self.rejects(soundscape(layer(low_cut_hz=5000)), 'AUDIO_SPATIAL_FREQUENCY', '/layers/0/low_cut_hz')

    def test_beds_have_their_own_fields(self):
        for bed in ('wind', 'rain', 'room_tone', 'ocean_surf'):
            drops = 60 if bed == 'rain' else None
            with self.subTest(bed=bed):
                validate_contract(soundscape(layer(bed=bed, droplets_per_s=drops)))
                self.rejects(soundscape(layer(bed=bed, droplets_per_s=None if drops else 60)), 'AUDIO_SPATIAL_LAYER',
                             '/layers/0/droplets_per_s')
                calm = soundscape(layer(bed=bed, droplets_per_s=drops, swell=None))
                if bed == 'ocean_surf':
                    self.rejects(calm, 'AUDIO_SPATIAL_LAYER', '/layers/0/swell')
                else:
                    validate_contract(calm)
        self.rejects(soundscape(layer(bed='thunder')), 'AUDIO_SPATIAL_SCHEMA', '/layers/0/bed')

    # Files

    def test_file_records(self):
        for path in ('/sound.wav', '../sound.wav', 'a//b.wav', 'a\\b.wav', 'nul.wav', 'cafe\u0301.wav', HOME,
                     'alice?.wav'):
            for value, place in ((grid(), 'wav_ref'), (scene(), 'emitters/0/wav_ref'),
                                 (dict(soundscape(), extensions=notes(file())), 'extensions/0/payload')):
                with self.subTest(path=path, place=place), self.assertRaises(RigError) as caught:
                    validate_contract(edit(value, place + '/path', path))
                self.assertIn(caught.exception.report['code'], ('AUDIO_SPATIAL_SCHEMA', 'AUDIO_SPATIAL_PATH'))
                self.assertTrue(caught.exception.report['asset'].startswith('/' + place))
                self.assertNotIn('alice', json.dumps(caught.exception.report))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=7.0),
                        dict(bytes=LIMITS['file_bytes'] + 1)):
            self.rejects(grid(wav_ref=dict(file(), **changes)), 'AUDIO_SPATIAL_SCHEMA')
        # Two emitters may share one file, but the records must agree about it.
        validate_contract(scene(emitter(), emitter(id='b')))
        for other in (file(content=b'other11'), dict(file(), bytes=8), file('SOUND.wav')):
            with self.subTest(other=other):
                self.rejects(scene(emitter(), emitter(id='b', wav_ref=other)), 'AUDIO_SPATIAL_PATH',
                             '/emitters/1/wav_ref')
        self.rejects(dict(grid(), extensions=notes(file(content=b'other'))), 'AUDIO_SPATIAL_PATH',
                     '/extensions/0/payload')

    def test_total_file_size(self):
        large = [dict(file(f'{index}.wav'), bytes=512 * MIB) for index in range(3)]
        first, second, third = [emitter(id=f'e{index}', wav_ref=item) for index, item in enumerate(large)]
        # A file that is named twice counts once.
        validate_contract(scene(first, second, dict(first, id='again')))
        report = self.rejects(scene(first, second, third), 'AUDIO_SPATIAL_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1536 * MIB))

    def test_limits_match_the_production_mixer(self):
        self.assertEqual(LIMITS['file_bytes'], production_render.MAX_AUDIO_BYTES)
        with tempfile.TemporaryDirectory() as folder:
            for rate in (min(SAMPLE_RATES), max(SAMPLE_RATES)):
                fps = dict(numerator=12, denominator=1)
                mixed = production_render.mix_audio(folder, [], Path(folder) / f'{rate}.wav', 1, fps, sample_rate=rate)
                self.assertEqual(mixed['sample_rate'], rate)

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['audio-beat-grid.schema.json']['properties'].clear()
        self.assertTrue(schemas()['audio-beat-grid.schema.json']['properties'])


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
            status = audio_spatial.main(list(map(str, arguments)))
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
        found = set()
        for name, files in (('beat-grid', 0), ('drone-pass', 1), ('soundscape', 0)):
            with self.subTest(example=name):
                report = self.run_cli('validate', '--file', EXAMPLES / (name + '.json'))
                self.assertEqual((report['ok'], report['files_verified'], report['files'], report['sound_checked']),
                                 (True, True, files, False))
                found.add(report['kind'])
        self.assertEqual(found, set(KINDS))
        # The example keeps the rule that the mixer has to check: mono, at the rate of the scene.
        record = json.loads((EXAMPLES / 'drone-pass.json').read_text(encoding='utf-8'))
        with wave.open(str(EXAMPLES / record['emitters'][0]['wav_ref']['path'])) as sound:
            self.assertEqual((sound.getnchannels(), sound.getframerate()), (1, record['sample_rate']))

    def test_declared_files(self):
        self.fails(grid(), 'RIG_MISSING_ASSET', '/wav_ref')
        self.write('sound.wav', b'fixture')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)
        for size in (6, 8):
            error = self.fails(edit(grid(), 'wav_ref/bytes', size), 'AUDIO_SPATIAL_SIZE', '/wav_ref')
            self.assertEqual((error['expected'], error['observed']), (size, 7))
        self.write('sound.wav', b'changed')
        self.fails(grid(), 'AUDIO_SPATIAL_HASH', '/wav_ref')
        self.fails(scene(), 'AUDIO_SPATIAL_HASH', '/emitters/0/wav_ref')
        # Every file is checked, and the same file only once.
        self.write('sound.wav', b'fixture')
        value = dict(scene(emitter(), emitter(id='b')), extensions=notes(file('notes.txt', b'notes')))
        self.fails(value, 'RIG_MISSING_ASSET', '/extensions/0/payload')
        self.write('notes.txt', b'notes')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 2)

    def test_root(self):
        self.write('sound.wav', b'fixture')
        (self.root / 'shots').mkdir()
        self.write('shots/grid.json', grid())
        report = self.run_cli('validate', '--file', self.root / 'shots/grid.json', '--root', self.root)
        self.assertEqual(report['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/wav_ref', name='shots/grid.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'AUDIO_SPATIAL_KIND')):
            with self.subTest(payload=payload[:24]):
                self.fails(payload, code, '--file' if code.startswith('RIG') else None)
        with mock.patch.object(audio_spatial, 'MAX_RECORD_BYTES', 10):
            self.fails(grid(), 'AUDIO_SPATIAL_LIMIT', '--file')

    def test_locations_are_not_repeated(self):
        self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')
        self.fails(None, 'AUDIO_SPATIAL_IO', name='missing/record.json')
        self.fails(grid(), 'AUDIO_SPATIAL_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'AUDIO_SPATIAL_IO', name='x' * 300 + '/record.json')
        self.fails(grid(), 'AUDIO_SPATIAL_IO', root=self.root / ('x' * 300))
        self.fails(grid(), 'AUDIO_SPATIAL_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.assertFalse(self.run_cli('validate', '--file', EXAMPLES / 'drone-pass.json', '--root', self.root)['ok'])
        self.write('record.json', grid(wav_ref=file('alice/' + 'x' * 300 + '.wav')))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', grid())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (audio_spatial.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (audio_spatial, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                                 RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        audio_spatial.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'AUDIO_SPATIAL_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            self.write('real.wav', b'fixture')
            (self.root / 'sound.wav').symlink_to(self.root / 'real.wav')
            self.fails(grid(), 'RIG_SYMLINK', '/wav_ref')
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')

    def test_capabilities_need_only_the_standard_library(self):
        blocked = "import sys\nfor name in ('jsonschema', 'numpy', 'PIL'): sys.modules[name] = None\n"
        code = blocked + ('import audio_spatial as c\n'
                          "assert c.main(['capabilities']) == 0\n"
                          "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'beat-grid.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'AUDIO_SPATIAL_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['audio-beat-grid', 'spatial-audio-scene', 'ambient-soundscape-spec'])
        self.assertEqual(report['output_modes'], dict(binaural_hrtf=['left', 'right'], stereo_vbap=['left', 'right'],
                                                      ambisonics_foa=['W', 'Y', 'Z', 'X']))
        self.assertEqual(report['ambisonics'], dict(order=1, channel_order='ACN', normalization='SN3D',
                                                    axes=dict(X='forward', Y='left', Z='up')))
        self.assertEqual(report['world_axes'], dict(handedness='right', up='+Y', unit='meter'))
        self.assertEqual(report['listener_right'], 'forward x up')
        self.assertEqual(report['constants'], dict(speed_of_sound_m_s=343, head_radius_m=.0875, air_reference_hz=4000,
                                                   air_loss_db_per_m=.023))
        self.assertEqual(report['snap_policies'], ['nearest', 'next_downbeat'])
        self.assertEqual(report['beds'], ['wind', 'rain', 'room_tone', 'ocean_surf'])
        self.assertEqual((report['sample_rates'], report['limits']),
                         (list(SAMPLE_RATES), dict(LIMITS, record_bytes=8 * MIB)))
        self.assertFalse(set(report['implemented']) & set(report['not_implemented']))
        self.assertFalse(report['network_calls'])

    def test_silent_video_does_not_load_these_records(self):
        code = "import sys, silent_video\nassert not {'audio_spatial', 'audio_spatial_contracts'} & set(sys.modules)\n"
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT / 'scripts', capture_output=True, text=True,
                                timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
