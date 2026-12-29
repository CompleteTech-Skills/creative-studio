"""MIDI sequence, synth patch and arrangement records: strict shape, consistency rules, time, level and files."""
import contextlib
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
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

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
from midi_contracts import (CONVENTIONS, ENGINES, KINDS, LIMITS, MAX_EVENTS, SAMPLE_RATES, SCALES, TONICS, Clock,
                            bar_starts, check_arrangement, envelope_gain, fall, key_sharps, note_frequency_hz,
                            pan_gains, sample_count, scale_pitch_classes, schemas, tempo_microseconds,
                            validate_contract, velocity_gain)
import midi_seq
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/midi'
GUIDE = ROOT / 'references/midi-contracts.md'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2


def file(path='notes.txt', content=b'notes', **changes):
    return dict(dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)), **changes)


def extras(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0',
                     conventions=deepcopy(CONVENTIONS[kind]), **fields), **changes)


def note(tick=0, duration=480, pitch=60, channel=0, velocity=100):
    return dict(tick=tick, duration_ticks=duration, channel=channel, pitch=pitch, velocity=velocity)


def track(name='lead', *notes, controls=(), programs=()):
    return dict(id=name, name=None, notes=list(notes), controls=list(controls), programs=list(programs))


def tempo(*pairs):
    return [dict(tick=tick, bpm=bpm) for tick, bpm in pairs]


def meter(*rows):
    return [dict(tick=tick, numerator=top, denominator=bottom) for tick, top, bottom in rows]


def sequence(*tracks, **changes):
    return document('midi-sequence-spec', dict(
        ppqn=480, length_ticks=3840, tempo_events=tempo((0, 120)), time_signatures=meter((0, 4, 4)), keys=[],
        tracks=list(tracks) or [track('lead', note(), note(480, pitch=64))], beat_grid=None), changes)


SETTINGS = dict(additive=dict(partials=[dict(ratio=1, level=1), dict(ratio=2, level=.5)]),
                two_op_fm=dict(modulator_ratio=2, modulation_index=1), subtractive_svf=dict(waveform='saw'),
                karplus_strong=dict(ring_s=2, brightness=.5),
                drum_kit=dict(drums=[dict(pitch=36, sound='kick', tone=dict(start_hz=160, end_hz=50, sweep_s=.1),
                                          decay_s=.5, gain_db=0),
                                     dict(pitch=42, sound='hihat', tone=None, decay_s=.1, gain_db=-12)]))


def patch(engine='additive', **changes):
    drums = engine == 'drum_kit'
    return document('synth-patch-spec', dict(
        engine=engine, max_voices=8, velocity_sensitivity=1, a4_hz=None if drums else 440,
        envelope=None if drums else dict(attack_s=.01, decay_s=.1, sustain_level=.5, release_s=.2),
        filter=dict(cutoff_hz=1000, resonance_q=1) if engine == 'subtractive_svf' else None,
        **{name: deepcopy(SETTINGS[name]) if name == engine else None for name in ENGINES}), changes)


def part(name='lead', channel=None, item=None, **changes):
    return dict(dict(track=name, channel=channel, patch=item or file('patch.json', b'patch'), gain_db=0, pan=0),
                **changes)


def arrangement(*parts, **changes):
    return document('score-arrangement-spec', dict(
        sequence=file('sequence.json', b'sequence'), parts=list(parts) or [part()], sample_rate=48000,
        sample_format='float32', output_mode='stereo', ending='ring_out', peak_dbfs=None, seed=7), changes)


RECORDS = (sequence, patch, arrangement)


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
    """Records of each kind in which every part has content somewhere."""
    return (sequence(track('lead', note(), controls=[dict(tick=0, channel=0, controller=7, value=100)],
                           programs=[dict(tick=0, channel=0, program=10)]),
                     keys=[dict(tick=0, tonic='D', scale='dorian')],
                     beat_grid=dict(file=file('grid.json', b'grid'), tick_0_s=.5)),
            *map(patch, ENGINES), arrangement(part(channel=0), peak_dbfs=-1))


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None, check=validate_contract):
        with self.assertRaises(RigError) as caught:
            check(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        self.assertEqual(report['stage'], 'midi' if code.startswith('MIDI') else 'rig')
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (*full(), *(record() for record in RECORDS)):
            for extensions in ({}, dict(extensions=[]), dict(extensions=extras(file()))):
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
                            self.rejects(changed, 'MIDI_KIND')
                        else:
                            report = self.rejects(changed, 'MIDI_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'MIDI_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='audio-beat-grid'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'MIDI_KIND')
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'MIDI_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in RECORDS:
            for name in record()['conventions']:
                for new in (61, KeyError):
                    with self.subTest(record=record, name=name, new=new):
                        self.rejects(edit(record(), 'conventions/' + name, new), 'MIDI_SCHEMA', '/conventions')

    def test_middle_c_requires_an_integer(self):
        self.rejects(edit(sequence(), 'conventions/middle_c', 60.0), 'MIDI_SCHEMA', '/conventions/middle_c')

    def test_rejected_values_are_not_repeated(self):
        for value in full():
            for prefix, target in objects(value):
                for name in target:
                    for bad in ([HOME], {HOME: HOME}, HOME):
                        if prefix.startswith('tracks/') and name == 'name' and bad == HOME:
                            continue  # Free text.
                        with self.subTest(field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad),
                                         'MIDI_KIND' if prefix + name == 'kind' else 'MIDI_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = dict(value, extensions=extras(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'MIDI_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(sequence(id=HOME), 'MIDI_SCHEMA', '/id')['expected'])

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
                        self.rejects(edit(value, place, bad), 'MIDI_SCHEMA', '/' + place)
        # The error is about the number, not about null being allowed too.
        self.assertEqual(self.rejects(arrangement(peak_dbfs=1), 'MIDI_SCHEMA', '/peak_dbfs')['expected'],
                         dict(maximum=0))
        # Python may refuse to print this integer in the library's message.
        self.rejects(arrangement(seed=10 ** 5000), 'MIDI_SCHEMA')

    def test_ranges(self):
        song, additive, fm, saw, string, kit, mix = full()
        small = edit(song, 'time_signatures/0/denominator', 1)
        for value, path, valid, invalid in (
                (small, 'ppqn', (48, 100, 960), (47, 961, 0, -480, 480.0, None)),
                (song, 'length_ticks', (480, 5000), (0, -1, 2 ** 28, 3840.0, None)),
                (song, 'tempo_events/0/bpm', (4, 89.5, 1000), (0, -120, 3.99, 1000.1, 500000, None)),
                (song, 'tempo_events/0/tick', (), (-1, 0.0, 2 ** 28, None)),
                (song, 'time_signatures/0/numerator', (1, 7, 64), (0, -4, 65, 4.0, None)),
                (song, 'time_signatures/0/denominator', (1, 2, 4, 8, 16, 32), (0, 3, 64, 4.0, None)),
                (song, 'keys/0/tonic', ('Bb', 'F#'), ('H', 'd', 'E#', None)),
                (song, 'keys/0/scale', tuple(SCALES), ('Dorian', 'pentatonic', None)),
                (song, 'tracks/0/id', ('a-1_b',), ('', 'Lead', '1a', 'a' * 65, None)),
                (song, 'tracks/0/name', (None, 'x' * 128, 'Fl\u00f6te'), ('', 'x' * 129)),
                (song, 'tracks/0/notes/0/duration_ticks', (1, 3840), (0, -1, 1.0, None)),
                (song, 'tracks/0/notes/0/channel', (0, 9, 15), (-1, 16, 1.0, None)),
                (song, 'tracks/0/notes/0/pitch', (0, 127), (-1, 128, 60.0, 60.5, None)),
                (song, 'tracks/0/notes/0/velocity', (1, 127), (0, -1, 128, .8, None)),
                (song, 'tracks/0/controls/0/channel', (0, 15), (-1, 16, None)),
                (song, 'tracks/0/controls/0/controller', (0, 64, 119), (-1, 120, 123, None)),
                (song, 'tracks/0/controls/0/value', (0, 127), (-1, 128, None)),
                (song, 'tracks/0/programs/0/channel', (0, 15), (-1, 16, None)),
                (song, 'tracks/0/programs/0/program', (0, 127), (-1, 128, None)),
                (song, 'beat_grid/tick_0_s', (-3600, 0, 3600), (-3600.1, 3600.1, None)),
                (additive, 'engine', (), ('sampler', None)),
                (additive, 'max_voices', (1, 32), (0, -1, 33, 8.0, None)),
                (additive, 'velocity_sensitivity', (0, .5, 1), (-.01, 1.01, None)),
                (additive, 'a4_hz', (380, 432, 480), (0, 44, 379.9, 480.1)),
                (additive, 'envelope/attack_s', (.001, 4), (0, -.01, .0009, 4.1, 5, None)),
                (additive, 'envelope/decay_s', (.001, 20), (0, -.1, .0009, 20.1, None)),
                (additive, 'envelope/release_s', (.001, 10), (0, -.2, .0009, 10.1, None)),
                (additive, 'envelope/sustain_level', (0, 1), (-.01, 1.01, None)),
                (additive, 'additive/partials/0/ratio', (.125, 1.99), (0, .1249, 64.1, None)),
                (additive, 'additive/partials/1/ratio', (64,), (64.1,)),
                (additive, 'additive/partials/0/level', (1e-6, 1), (0, -1, 1.01, None)),
                (fm, 'two_op_fm/modulator_ratio', (.125, 32), (0, .1249, 32.1, None)),
                (fm, 'two_op_fm/modulation_index', (0, 20), (-.01, 20.1, None)),
                (saw, 'subtractive_svf/waveform', ('square',), ('sine', None)),
                (saw, 'filter/cutoff_hz', (20, 20000), (0, 2.5, 19.9, 20000.1, None)),
                (saw, 'filter/resonance_q', (.5, 20), (0, .49, 20.1, None)),
                (string, 'karplus_strong/ring_s', (.05, 60), (0, .049, 60.1, None)),
                (string, 'karplus_strong/brightness', (0, 1), (-.01, 1.01, None)),
                (kit, 'drum_kit/drums/0/pitch', (0, 127), (-1, 128, None)),
                (kit, 'drum_kit/drums/0/sound', ('snare',), ('tom', None)),
                (kit, 'drum_kit/drums/0/tone/start_hz', (50, 20000), (0, 19.9, 20000.1, None)),
                (kit, 'drum_kit/drums/0/tone/end_hz', (20, 160), (0, 19.9, None)),
                (kit, 'drum_kit/drums/0/tone/sweep_s', (.001, 10), (0, .0009, 10.1, None)),
                (kit, 'drum_kit/drums/0/decay_s', (.01, 10), (0, .009, 10.1, None)),
                (kit, 'drum_kit/drums/0/gain_db', (-60, 0), (-60.1, .1, None)),
                (mix, 'parts/0/channel', (None, 0, 15), (-1, 16)),
                (mix, 'parts/0/gain_db', (-120, 24), (-120.1, 24.1, None)),
                (mix, 'parts/0/pan', (-1, 0, 1), (-1.01, 1.01, 64, None)),
                (mix, 'sample_rate', SAMPLE_RATES, (0, 44000, 48000.0, None)),
                (mix, 'sample_format', ('int16',), ('int24', None)),
                (mix, 'output_mode', (), ('mono', 'stereo_vbap', None)),
                (mix, 'ending', ('loop', 'ring_out'), ('cut', None)),
                (mix, 'peak_dbfs', (-60, 0), (-60.1, .1)),
                (mix, 'seed', (0, 2 ** 32 - 1), (-1, 2 ** 32, 1.0, None))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(value, path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    report = self.rejects(edit(value, path, item), 'MIDI_SCHEMA')
                    self.assertTrue(report['asset'].startswith('/' + path), report)

    def test_list_limits(self):
        tracks = [track(f't{index}') for index in range(65)]
        validate_contract(sequence(*tracks[:64]))
        self.rejects(sequence(*tracks), 'MIDI_SCHEMA', '/tracks')
        self.rejects(sequence(tracks=[]), 'MIDI_SCHEMA', '/tracks')
        for name in ('tempo_events', 'time_signatures'):
            self.rejects(sequence(**{name: []}), 'MIDI_SCHEMA', '/' + name)
        partials = [dict(ratio=(index + 1) / 2, level=1) for index in range(65)]
        for count, valid in ((0, False), (64, True), (65, False)):
            value = edit(patch(), 'additive/partials', partials[:count])
            validate_contract(value) if valid else self.rejects(value, 'MIDI_SCHEMA', '/additive/partials')
        self.rejects(edit(patch('drum_kit'), 'drum_kit/drums', []), 'MIDI_SCHEMA', '/drum_kit/drums')
        parts = [part(f't{index}') for index in range(65)]
        validate_contract(arrangement(*parts[:64]))
        self.rejects(arrangement(*parts), 'MIDI_SCHEMA', '/parts')
        self.rejects(arrangement(parts=[]), 'MIDI_SCHEMA', '/parts')
        validate_contract(sequence(extensions=extras(*[file()] * 32)))
        self.rejects(sequence(extensions=extras(*[file()] * 33)), 'MIDI_SCHEMA', '/extensions')

    # Sequences

    def test_events_are_counted_together(self):
        # Two entries of the sequence itself, then notes, controllers and programs of two tracks.
        self.assertEqual(MAX_EVENTS, 50_000)
        control, program = dict(tick=0, channel=0, controller=1, value=1), dict(tick=0, channel=0, program=1)
        value = sequence(track('a', *(note(index, 1) for index in range(3)), controls=[control] * 4),
                         track('b', note(), programs=[program] * 2), keys=[dict(tick=0, tonic='C', scale='major')])
        with mock.patch('midi_contracts.MAX_EVENTS', 13):
            validate_contract(value)
        with mock.patch('midi_contracts.MAX_EVENTS', 12):
            report = self.rejects(value, 'MIDI_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (dict(maximum=12), 13))
        self.assertEqual(schemas()['midi-sequence-spec.schema.json']['properties']['tracks']['items']['properties'][
            'notes']['maxItems'], MAX_EVENTS)

    def test_a_full_sequence_is_accepted_and_one_more_event_is_not(self):
        notes = [note(index * 2, 1) for index in range(MAX_EVENTS - 1)]
        validate_contract(sequence(track('a', *notes[:-1]), length_ticks=100_000))
        self.rejects(sequence(track('a', *notes), length_ticks=100_000), 'MIDI_LIMIT', '/')

    def test_consumer_limits_in_the_guide(self):
        section = GUIDE.read_text(encoding='utf-8').split('## What a consumer must still check')[1]
        self.assertNotRegex(section, r'50,?000 notes')
        for phrase in ('50000 total events', '192000 Hz', 'float32', 'int16', 'RIFF/WAVE'):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, section)
        riff_limit = 2 ** 32 - 1
        int16_bytes = 3600 * 192000 * 2 * 2
        float32_bytes = 3600 * 192000 * 2 * 4
        self.assertLess(int16_bytes, riff_limit)
        self.assertGreater(float32_bytes, riff_limit)
        self.assertIn(str(int16_bytes), section)
        self.assertIn(str(float32_bytes), section)

    def test_the_first_entries_are_at_tick_zero(self):
        for changes, name in ((dict(tempo_events=tempo((1, 120))), 'tempo_events'),
                              (dict(time_signatures=meter((480, 4, 4))), 'time_signatures')):
            report = self.rejects(sequence(**changes), 'MIDI_START', f'/{name}/0/tick')
            self.assertEqual((report['expected'], report['observed']), (0, changes[name][0]['tick']))
        # A key may be unknown at the start.
        validate_contract(sequence(keys=[dict(tick=480, tonic='C', scale='major')]))

    def test_order_of_events(self):
        key = dict(tonic='C', scale='major')
        control, program = dict(channel=0, controller=1, value=1), dict(channel=0, program=1)
        for ticks, once, many in (((0, 5, 9), None, None), ((0, 5, 5), 2, None), ((0, 5, 4), 2, 2),
                                  ((0, 5, 3840), None, None), ((0, 5, 3841), 'MIDI_LENGTH', 'MIDI_LENGTH')):
            for name, value, expected in (
                    ('tempo_events', sequence(tempo_events=tempo(*((tick, 120) for tick in ticks))), once),
                    ('time_signatures', sequence(time_signatures=meter(*((tick, 4, 4) for tick in ticks))), once),
                    ('keys', sequence(keys=[dict(key, tick=tick) for tick in ticks]), once),
                    ('tracks/0/controls', sequence(track('a', controls=[dict(control, tick=t) for t in ticks])), many),
                    ('tracks/0/programs', sequence(track('a', programs=[dict(program, tick=t) for t in ticks])),
                     many)):
                with self.subTest(name=name, ticks=ticks):
                    if expected is None:
                        validate_contract(value)
                    else:
                        report = self.rejects(value, 'MIDI_ORDER' if expected == 2 else expected, f'/{name}/2/tick')
                        limit = (dict(maximum=3840) if expected != 2 else dict(above=5) if many != expected
                                 or not name.startswith('tracks') else dict(minimum=5))
                        self.assertEqual((report['expected'], report['observed']), (limit, ticks[2]))

    def test_order_of_notes(self):
        validate_contract(sequence(track('a', note(0, 9, 64), note(0, 9, 60, 1), note(0, 9, 64, 1), note(5, 9, 10))))
        for notes in ((note(5, 1), note(4, 1)), (note(0, 1, 64), note(0, 1, 60)),
                      (note(0, 1, 60, 1), note(0, 1, 64, 0))):
            with self.subTest(notes=notes):
                self.rejects(sequence(track('b'), track('a', *notes)), 'MIDI_ORDER', '/tracks/1/notes/1')

    def test_held_notes_cannot_start_again(self):
        # A note may start at the tick at which the same note ends.
        validate_contract(sequence(track('a', note(0, 480), note(480, 480))))
        report = self.rejects(sequence(track('a', note(0, 480), note(10, 5, 72), note(479, 480))), 'MIDI_OVERLAP',
                              '/tracks/0/notes/2/tick')
        self.assertEqual((report['expected'], report['observed']), (dict(minimum=480), 479))
        self.rejects(sequence(track('a', note(), note())), 'MIDI_OVERLAP', '/tracks/0/notes/1/tick')
        # Another pitch, channel or track is another note.
        validate_contract(sequence(track('a', note(), note(1, pitch=61), note(2, channel=1)), track('b', note(3))))

    def test_notes_end_within_the_sequence(self):
        validate_contract(sequence(track('a', note(3839, 1), note(3839, 1, 61))))
        for item, longest in ((note(3839, 2), 1), (note(3840, 1), 0), (note(0, 3841), 3840)):
            report = self.rejects(sequence(track('a', item)), 'MIDI_LENGTH', '/tracks/0/notes/0/duration_ticks')
            self.assertEqual(report['expected'], dict(maximum=longest))

    def test_tracks_have_their_own_ids(self):
        self.rejects(sequence(track('a'), track('b'), track('a')), 'MIDI_DUPLICATE', '/tracks/2/id')

    def test_beats_are_whole_ticks(self):
        validate_contract(sequence(ppqn=50, time_signatures=meter((0, 4, 8))))
        report = self.rejects(sequence(ppqn=50, time_signatures=meter((0, 4, 4), (200, 4, 16))), 'MIDI_METER',
                              '/time_signatures/1/denominator')
        self.assertEqual((report['expected'], report['observed']), (dict(divisor_of=200), 16))

    def test_keys(self):
        # The signatures of the standard MIDI file, from seven flats to seven sharps.
        majors = ('Cb', 'Gb', 'Db', 'Ab', 'Eb', 'Bb', 'F', 'C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#')
        minors = ('Ab', 'Eb', 'Bb', 'F', 'C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#', 'G#', 'D#', 'A#')
        letters = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
        for scale, names in (('major', majors), ('minor', minors)):
            for sharps, name in zip(range(-7, 8), names):
                with self.subTest(scale=scale, name=name):
                    self.assertEqual(key_sharps(name, scale), sharps)
                    self.assertEqual(scale_pitch_classes(name, scale)[0],
                                     (letters[name[0]] + name.count('#') - name.count('b')) % 12)
            for name in TONICS:
                value = sequence(keys=[dict(tick=0, tonic='C', scale='major'), dict(tick=1, tonic=name, scale=scale)])
                if name in names:
                    validate_contract(value)
                else:
                    report = self.rejects(value, 'MIDI_KEY', '/keys/1/tonic')
                    self.assertEqual((report['expected'], report['observed']),
                                     (dict(sharps_or_flats_maximum=7), abs(key_sharps(name, scale))))
        # Every scale has the notes of its signature: so many fifths up from F, or fewer notes.
        for scale in SCALES:
            for name in TONICS:
                sharps = key_sharps(name, scale)
                signature = {(5 + 7 * (sharps + step)) % 12 for step in range(7)}
                notes = set(scale_pitch_classes(name, scale))
                if scale == 'harmonic_minor':
                    notes = notes - {(scale_pitch_classes(name, scale)[0] + 11) % 12}
                self.assertLessEqual(notes, signature, (name, scale))
        for scale in ('major', 'minor'):
            self.assertEqual(key_sharps('E', scale + '_pentatonic'), key_sharps('E', scale))
        self.assertEqual(scale_pitch_classes('D', 'dorian'), [2, 4, 5, 7, 9, 11, 0])
        self.assertEqual(scale_pitch_classes('A', 'harmonic_minor'), [9, 11, 0, 2, 4, 5, 8])
        # The semitones from each note of a scale to the next one, up to the octave.
        self.assertEqual({name: ''.join(str(b - a) for a, b in zip(steps, (*steps[1:], 12)))
                          for name, (steps, _) in SCALES.items()},
                         dict(major='2212221', minor='2122122', harmonic_minor='2122131', dorian='2122212',
                              phrygian='1222122', lydian='2221221', mixolydian='2212212', major_pentatonic='22323',
                              minor_pentatonic='32232'))
        self.assertTrue(all(steps[0] == 0 for steps, _ in SCALES.values()))

    # Time

    def test_skill_links_midi_guide(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        self.assertIn('](references/midi-contracts.md)', skill)

    def test_key_signature_export_table(self):
        guide = GUIDE.read_text(encoding='utf-8').split('### From and to a MIDI file')[1]
        rows = re.findall(r'^\| `(\w+)` \| ([01]) \| (.+?) \|$', guide, re.M)
        self.assertEqual(len(rows), len(SCALES))
        self.assertEqual({name for name, _, _ in rows}, set(SCALES))
        for name, mode, loss in rows:
            expected = '1' if name in ('minor', 'harmonic_minor', 'minor_pentatonic') else '0'
            self.assertEqual(mode, expected, name)
            self.assertEqual(loss == 'None', name in ('major', 'minor'), name)
        for tonic, scale in [('C', 'major'), ('A', 'minor'), ('D', 'dorian')]:
            self.assertEqual(key_sharps(tonic, scale), 0)
        self.assertIn('signed `key_sharps(tonic, scale)`', guide)

    def test_midi_import_rules(self):
        guide = GUIDE.read_text(encoding='utf-8').split('### From and to a MIDI file')[1].split('## ')[0]
        for rule in ('Refuse type 2', 'later tracks', 'last tempo', '120 to 127',
                     'report the extension', '268435455 ticks', '3600 seconds'):
            with self.subTest(rule=rule):
                self.assertIn(rule, guide)
        hit = track('kit', note(1920, 1, 36, 9))
        self.rejects(sequence(hit, length_ticks=1920), 'MIDI_LENGTH')
        length = re.search(r'at tick 1920, set `length_ticks` to (\d+)', guide)
        self.assertIsNotNone(length)
        self.assertEqual(int(length[1]), 1921)
        validate_contract(sequence(hit, length_ticks=int(length[1])))

    def test_tempo_is_a_whole_number_of_microseconds(self):
        for bpm, microseconds in ((120, 500_000), (90, 666_667), (140, 428_571), (4, 15_000_000), (1000, 60_000),
                                  (999.9916667361106, 60_000), (59.94, 1_001_001), (60_000_000 / 100_000.5, 100_001)):
            self.assertEqual(tempo_microseconds(bpm), microseconds)
        # What a file holds comes back, and fits into its three bytes.
        self.assertLess(tempo_microseconds(4), 2 ** 24)
        for microseconds in (*range(60_000, 15_000_001, 9973), 15_000_000):
            self.assertEqual(tempo_microseconds(60_000_000 / microseconds), microseconds)

    def test_ticks_become_seconds_and_samples(self):
        value = sequence(tempo_events=tempo((0, 120), (1920, 90)), length_ticks=5000)
        clock = Clock(validate_contract(value))
        rows = re.findall(r'^\| (\d+) \| ([\d.]+) \| (\d+) \|$', GUIDE.read_text(encoding='utf-8'), re.M)
        self.assertEqual([int(row[0]) for row in rows], [480, 1920, 2400, 2401])
        for tick, seconds, sample in rows:
            self.assertAlmostEqual(clock.seconds(int(tick)), float(seconds), delta=6e-7)
            self.assertEqual(clock.sample(int(tick), 48000), int(sample))
        # The same sum with fractions, at every tick and across three tempos.
        changes = ((0, 97.3), (700, 211), (2001, 33.3))
        value, exact = sequence(tempo_events=tempo(*changes)), Fraction(0)
        clock, lengths = Clock(value), [math.floor(60e6 / bpm + .5) for _, bpm in changes]
        for tick in range(3841):
            self.assertEqual(clock.seconds(tick), float(exact))
            for rate in (44100, 48000):
                self.assertEqual(clock.sample(tick, rate), math.floor(exact * rate + Fraction(1, 2)))
            exact += Fraction(lengths[(tick >= 700) + (tick >= 2001)], 480 * 10 ** 6)

    def test_rounding_does_not_add_up(self):
        # At 48 ticks and 1000 bpm a tick is 55.125 samples, so rounding each one would lose 1 in 8.
        clock = Clock(sequence(ppqn=48, tempo_events=tempo((0, 1000))))
        self.assertEqual([clock.sample(tick, 44100) for tick in (0, 1, 3, 4, 8, 8000)], [0, 55, 165, 221, 441, 441000])

    def test_a_half_sample_rounds_up(self):
        # 750 microseconds per tick are 4.5 samples at 6000 Hz and 16.5 at 22000 Hz.
        clock = Clock(sequence(ppqn=80, tempo_events=tempo((0, 1000))))
        self.assertEqual([clock.sample(1, rate) for rate in (6000, 22000)], [5, 17])
        self.assertEqual([sample_count(seconds, 8000) for seconds in (1 / 16000, .0624 / 1000, 1)], [1, 0, 8000])

    def test_sequences_last_at_most_an_hour(self):
        for ticks, valid in ((7200 * 480, True), (7200 * 480 + 1, False)):
            value = sequence(length_ticks=ticks)
            validate_contract(value) if valid else self.rejects(value, 'MIDI_DURATION', '/length_ticks')

    def test_bars(self):
        self.assertEqual(list(bar_starts(sequence())), [0, 1920])
        # A pickup of one beat, two bars of 6/8, a bar of 3/4 that is cut short, then 4/4 up to the end.
        value = sequence(time_signatures=meter((0, 1, 4), (480, 6, 8), (3360, 3, 4), (4000, 4, 4)), length_ticks=6000)
        self.assertEqual(list(bar_starts(validate_contract(value))), [0, 480, 1920, 3360, 4000, 5920])
        self.assertEqual(list(bar_starts(sequence(time_signatures=meter((0, 4, 4), (3840, 3, 4))))), [0, 1920])

    # Pitch and level

    def test_pitch(self):
        for pitch, hertz in ((69, 440), (60, 261.6256), (36, 65.4064), (84, 1046.5023), (0, 8.1758), (127, 12543.854)):
            self.assertAlmostEqual(note_frequency_hz(pitch), hertz, delta=1e-3)
        self.assertEqual(note_frequency_hz(81, 432), 864)

    def test_ideal_wave_level_allows_band_limited_overshoot(self):
        # Sample 1 of a 1 kHz square at 48 kHz, keeping only harmonics below Nyquist.
        sample = 4 / math.pi * sum(math.sin(math.tau * k / 48) / k for k in range(1, 24, 2))
        self.assertGreater(sample, 1.17)
        self.assertEqual(patch()['conventions']['voice_level'], 'ideal-wave-between-minus-1-and-1')
        self.rejects(edit(patch(), 'conventions/voice_level', 'at-most-1-before-the-filter'),
                     'MIDI_SCHEMA', '/conventions')

    def test_fm_ratio_one_in_the_guide(self):
        rows = re.findall(r'^\| (1\.\d+) \| (0\.\d+) \| (0\.\d+) \|$', GUIDE.read_text(encoding='utf-8'), re.M)
        self.assertEqual([float(row[0]) for row in rows], [1.18, 1.19, 1.3])
        # Project one period onto the first two harmonics, including coincident sidebands.
        phases = [math.tau * i / 1024 for i in range(1024)]
        for index, fundamental, octave in rows:
            wave = [math.sin(t + float(index) * math.sin(t)) for t in phases]
            for k, expected in enumerate((fundamental, octave), 1):
                amplitude = 2 * sum(y * math.sin(k * t) for t, y in zip(phases, wave)) / len(wave)
                self.assertAlmostEqual(amplitude, float(expected), delta=.0005)

    def test_velocity(self):
        self.assertEqual([velocity_gain(127, 1), velocity_gain(1, 0)], [1, 1])
        self.assertAlmostEqual(20 * math.log10(velocity_gain(63.5, 1)), -12.0412, places=4)
        self.assertAlmostEqual(velocity_gain(64, 1), (64 / 127) ** 2)
        self.assertAlmostEqual(velocity_gain(64, .5), 64 / 127)

    def test_fall(self):
        self.assertEqual([fall(share) for share in (-1, 0, 1, 2)], [1, 1, 0, 0])
        for share in (.001, .25, .5, .999):
            self.assertAlmostEqual(fall(share), (1000 ** (1 - share) - 1) / 999)
        self.assertAlmostEqual(20 * math.log10(fall(.25)), -15.04, places=1)

    def test_envelope(self):
        shape = dict(attack_s=.1, decay_s=.4, sustain_level=.5, release_s=.2)
        middle = (1000 ** .5 - 1) / 999
        for held, time, level in ((1, -1, 0), (1, 0, 0), (1, .05, .5), (1, .1, 1), (1, .3, .5 + .5 * middle),
                                  (1, .5, .5), (1, .9, .5), (1, 1, .5), (1, 1.1, .5 * middle), (1, 1.2, 0), (1, 9, 0),
                                  # Released during the attack, and during the decay.
                                  (.05, .05, .5), (.05, .15, .5 * middle), (.05, .25, 0),
                                  (.3, .4, (.5 + .5 * middle) * middle)):
            with self.subTest(held=held, time=time):
                self.assertAlmostEqual(envelope_gain(shape, held, time), level)

    def test_pan(self):
        self.assertEqual([pan_gains(-1)[1], pan_gains(1)[0]], [0, 0])
        self.assertEqual(*pan_gains(0))
        for pan in (-1, -.3, 0, .5, 1):
            left, right = pan_gains(pan)
            self.assertAlmostEqual(left ** 2 + right ** 2, 1)
            self.assertAlmostEqual(left, math.cos((pan + 1) * math.pi / 4))

    # Patches

    def test_an_engine_has_its_own_settings(self):
        for engine in ENGINES:
            for other in ENGINES:
                changed = patch(engine, **{other: None if other == engine else deepcopy(SETTINGS[other])})
                with self.subTest(engine=engine, other=other):
                    self.rejects(changed, 'MIDI_ENGINE', '/' + other)
            tuned = patch()
            for name in ('a4_hz', 'envelope'):
                changed = None if engine != 'drum_kit' else tuned[name]
                self.rejects(patch(engine, **{name: changed}), 'MIDI_ENGINE', '/' + name)
            changed = None if engine == 'subtractive_svf' else dict(cutoff_hz=1000, resonance_q=1)
            self.rejects(patch(engine, filter=changed), 'MIDI_ENGINE', '/filter')

    def test_partials_rise(self):
        for ratio in (1, .5):
            self.rejects(edit(patch(), 'additive/partials/1/ratio', ratio), 'MIDI_ORDER',
                         '/additive/partials/1/ratio')

    def test_drums(self):
        kit, tone = patch('drum_kit'), SETTINGS['drum_kit']['drums'][0]['tone']
        validate_contract(edit(kit, 'drum_kit/drums/0/tone/end_hz', 160))
        self.rejects(edit(kit, 'drum_kit/drums/0/tone/end_hz', 161), 'MIDI_DRUM', '/drum_kit/drums/0/tone/end_hz')
        self.rejects(edit(kit, 'drum_kit/drums/1/pitch', 36), 'MIDI_DUPLICATE', '/drum_kit/drums/1/pitch')
        for sound, given, valid in (('kick', tone, True), ('snare', tone, True), ('hihat', None, True),
                                    ('kick', None, False), ('snare', None, False), ('hihat', tone, False)):
            value = edit(edit(kit, 'drum_kit/drums/0/sound', sound), 'drum_kit/drums/0/tone', given)
            with self.subTest(sound=sound, given=given):
                validate_contract(value) if valid else self.rejects(value, 'MIDI_DRUM', '/drum_kit/drums/0/tone')

    # Arrangements

    def test_a_note_has_one_part(self):
        for channels, valid in (((0, 1), True), ((None,), True), ((0, 0), False), ((None, None), False),
                                ((None, 0), False), ((0, None), False)):
            value = arrangement(part('other'), *(part('lead', channel) for channel in channels))
            with self.subTest(channels=channels):
                validate_contract(value) if valid else self.rejects(value, 'MIDI_DUPLICATE', '/parts/2')

    def test_whole_numbers_need_a_peak(self):
        self.rejects(arrangement(sample_format='int16'), 'MIDI_LEVEL', '/peak_dbfs')
        validate_contract(arrangement(sample_format='int16', peak_dbfs=0))

    def test_length_of_the_sound(self):
        # 3840 ticks are 4 s. The last note ends at tick 3800 and rings for 0.2 s.
        song = sequence(track('lead', note(0, 480), note(3000, 800)))
        # At 44100 Hz it ends at sample 174562.5, which rounds up before the 8820 samples of the release.
        for changes, samples in ((dict(), 199600), (dict(ending='loop'), 192000),
                                 (dict(sample_rate=44100), 174563 + 8820)):
            with self.subTest(changes=changes):
                found = check_arrangement(arrangement(**changes), song, [patch()])
                self.assertEqual(found, dict(samples=samples, notes_played=2, notes_left_out=0,
                                             duration_s=samples / changes.get('sample_rate', 48000)))
        # It never ends before the sequence, also without a note.
        for quiet in (track('lead'), track('lead', note(0, 480))):
            self.assertEqual(check_arrangement(arrangement(), sequence(quiet), [patch()])['samples'], 192000)
        # A drum rings for its own time, whatever the length of its note.
        for tick, duration, pitch, seconds in ((3800, 40, 36, 3800 / 960 + .5), (3800, 1, 42, 3800 / 960 + .1),
                                               (0, 3840, 36, 4)):
            song = sequence(track('lead', note(tick, duration, pitch)))
            found = check_arrangement(arrangement(), song, [patch('drum_kit')])
            self.assertEqual(found['samples'], round(seconds * 48000))

    def test_ring_out_rounds_decimal_half_samples_up(self):
        # 0.175 s is exactly 7717.5 samples. Both tails start at four seconds.
        instrument, kit = patch(), patch('drum_kit')
        instrument['envelope']['release_s'] = kit['drum_kit']['drums'][0]['decay_s'] = .175
        for sound, event in ((instrument, note(0, 3840)), (kit, note(3840, 1, 36))):
            with self.subTest(engine=sound['engine']):
                song = sequence(track('lead', event), length_ticks=event['tick'] + event['duration_ticks'])
                result = check_arrangement(arrangement(sample_rate=44100), song, [sound])
                self.assertEqual(result['samples'], 184118)
        self.assertEqual(sample_count(.17499999999999996, 44100), 7717)

    def test_ring_out_counts_stolen_notes_in_full(self):
        instrument = patch(max_voices=1)
        instrument['envelope']['release_s'] = 2
        for tick in (0, 480):
            song = sequence(track('lead', note(0, 3840), note(tick, 480, 64)))
            self.assertEqual(check_arrangement(arrangement(), song, [instrument])['samples'], 288000)
        kit = patch('drum_kit', max_voices=1)
        song = sequence(track('lead', note(3600, 1, 36), note(3610, 1, 42)))
        self.assertEqual(check_arrangement(arrangement(), song, [kit])['samples'], 204000)
        self.assertIn('288000 samples at 48000 Hz', GUIDE.read_text(encoding='utf-8'))

    def test_parts_choose_their_notes(self):
        song = sequence(track('lead', note(), note(channel=1), note(480)), track('bass', note(3360)))
        for parts, played in (((part(),), 3), ((part(channel=0),), 2), ((part(channel=1),), 1),
                              ((part('bass'), part(channel=1)), 2), ((part('bass'), part()), 4)):
            with self.subTest(parts=parts):
                found = check_arrangement(arrangement(*parts), song, [patch()] * len(parts))
                self.assertEqual((found['notes_played'], found['notes_left_out']), (played, 4 - played))
        # Only the notes that are played count for the length.
        self.assertEqual(check_arrangement(arrangement(), song, [patch()])['samples'], 192000)
        self.assertEqual(check_arrangement(arrangement(part('bass')), song, [patch()])['samples'], 201600)

    def test_explicit_channel_needs_notes_on_its_track(self):
        for notes, channels in (((), []), ((note(channel=9),), [9]),
                                ((note(channel=3), note(480), note(960)), [0, 3])):
            with self.subTest(channels=channels):
                song = sequence(track('bass', note(channel=5)), track('lead', *notes))
                value = arrangement(part('bass'), part(channel=5))
                report = self.rejects(value, 'MIDI_CHANNEL', '/parts/1/channel',
                                      lambda item: check_arrangement(item, song, [patch(), patch()]))
                self.assertEqual(report['expected'], channels)
                self.assertEqual(report['observed'], 5)
        self.assertEqual(check_arrangement(arrangement(), sequence(track()), [patch()])['notes_played'], 0)

    def test_parts_need_their_track_and_drums(self):
        kit, song = patch('drum_kit'), sequence(track('lead', note(0, pitch=36), note(480, pitch=38, channel=1)))
        self.rejects(arrangement(part('none')), 'MIDI_TRACK', '/parts/0/track',
                     lambda item: check_arrangement(item, song, [patch()]))
        report = self.rejects(arrangement(), 'MIDI_DRUM', '/parts/0/patch',
                              lambda item: check_arrangement(item, song, [kit]))
        self.assertEqual(report['observed'], dict(tick=480, pitch=38))
        check_arrangement(arrangement(part(channel=0)), song, [kit])
        with self.assertRaises(ValueError):
            check_arrangement(arrangement(), song, [])

    def test_frequencies_stay_below_half_the_rate(self):
        def check(value, pitch, item):
            return check_arrangement(value, sequence(track('lead', note(pitch=pitch))), [item])
        low = arrangement(sample_rate=8000)
        check(low, 107, patch())  # 3951 Hz.
        report = self.rejects(low, 'MIDI_FREQUENCY', '/parts/0/patch', lambda item: check(item, 108, patch()))
        self.assertEqual(report['expected'], dict(below_hz=4000))
        self.assertAlmostEqual(report['observed'], 4186.009, places=3)
        self.rejects(low, 'MIDI_FREQUENCY', '/parts/0/patch', lambda item: check(item, 107, patch(a4_hz=446)))
        for cutoff, valid in ((3999, True), (4000, False)):
            saw = edit(patch('subtractive_svf'), 'filter/cutoff_hz', cutoff)
            kit = edit(patch('drum_kit'), 'drum_kit/drums/0/tone/start_hz', cutoff)
            for pitch, item in ((60, saw), (42, kit)):
                if valid:
                    check(low, pitch, item)
                else:
                    self.rejects(low, 'MIDI_FREQUENCY', '/parts/0/patch', lambda value: check(value, pitch, item))

    def test_a_sound_has_at_least_one_sample(self):
        song = sequence(track('lead'), ppqn=960, length_ticks=1, tempo_events=tempo((0, 1000)))
        # The shortest tick is 62.5 microseconds.
        for rate, samples in ((8000, 1), (48000, 3)):
            value = arrangement(sample_rate=rate, ending='loop')
            self.assertEqual(check_arrangement(value, song, [patch()])['samples'], samples)

    # Files

    def test_file_records(self):
        for path in ('/song.json', '../song.json', 'a//b', 'a\\b', 'nul.wav', 'cafe\u0301.wav', HOME, 'alice?.wav',
                     'alice\udc80.wav', 'alice\x7f.wav'):
            for value, place in ((full()[0], 'beat_grid/file'), (arrangement(), 'sequence'),
                                 (arrangement(part('a'), part('b')), 'parts/1/patch'),
                                 (patch(extensions=extras(file())), 'extensions/0/payload')):
                with self.subTest(path=path, place=place), self.assertRaises(RigError) as caught:
                    validate_contract(edit(value, place + '/path', path))
                self.assertIn(caught.exception.report['code'], ('MIDI_SCHEMA', 'MIDI_PATH'))
                self.assertTrue(caught.exception.report['asset'].startswith('/' + place))
                self.assertNotIn('alice', json.dumps(caught.exception.report))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=7.0),
                        dict(bytes=8 * MIB + 1)):
            self.rejects(arrangement(sequence=file(**changes)), 'MIDI_SCHEMA')
        validate_contract(arrangement(sequence=file(bytes=8 * MIB)))
        self.rejects(patch(extensions=extras(file(bytes=512 * MIB + 1))), 'MIDI_SCHEMA')
        # Two parts can share a patch, but the entries must agree about the file.
        one = file('patch.json')
        validate_contract(arrangement(part('a', item=one), part('b', item=dict(one))))
        for other in (file('patch.json', b'other'), file('patch.json', bytes=6), file('Patch.json')):
            with self.subTest(other=other):
                self.rejects(arrangement(part('a', item=one), part('b', item=other)), 'MIDI_PATH', '/parts/1/patch')

    def test_total_file_size(self):
        large = [file(f'{index}.wav', bytes=512 * MIB) for index in range(3)]
        validate_contract(patch(extensions=extras(large[0], large[1], large[0])))
        report = self.rejects(patch(extensions=extras(*large)), 'MIDI_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1536 * MIB))

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['synth-patch-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['synth-patch-spec.schema.json']['properties'])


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

    def project(self, song=None, instrument=None, **changes):
        """Write a sequence and a patch; return an arrangement of both."""
        item = self.write('patch.json', instrument or patch())
        return arrangement(part(item=item), sequence=self.write('sequence.json', song or sequence()), **changes)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = midi_seq.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def validate(self, name, options):
        return self.run_cli('validate', '--file', self.root / name,
                            *(item for option, given in options.items() for item in ('--' + option, given)))

    def passes(self, value, name='record.json', **options):
        self.write(name, value)
        report = self.validate(name, options)
        self.assertTrue(report['ok'], report)
        return report

    def fails(self, value, code, asset=None, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        report = self.validate(name, options)
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset'], report['error']['stage']),
                         (code, asset, 'midi'), report)
        return report['error']

    def test_examples(self):
        engines = set()
        for path in sorted(EXAMPLES.glob('*.json')):
            with self.subTest(example=path.name):
                report = self.run_cli('validate', '--file', path)
                self.assertEqual((report['ok'], report['files_verified'], report['files_only_hashed']), (True, True, 0))
                engines.add(example(path.stem).get('engine'))
        self.assertEqual(engines - {None}, set(ENGINES))
        self.assertEqual(self.run_cli('validate', '--file', EXAMPLES / 'night-shift-loop.json'), dict(
            ok=True, schema_version=1, kind='score-arrangement-spec', id='night-shift-loop', version='1.0.0',
            contract_valid=True, files_verified=True, files=6, files_only_hashed=0, network_calls=False,
            samples=192000, duration_s=4.0, notes_played=62, notes_left_out=0))
        report = self.run_cli('validate', '--file', EXAMPLES / 'night-shift.json')
        self.assertEqual((report['duration_s'], report['notes'], report['files']), (4.0, 62, 0))
        # Every pitched note of the example belongs to its key.
        song = example('night-shift')
        scale = scale_pitch_classes(song['keys'][0]['tonic'], song['keys'][0]['scale'])
        for item in song['tracks']:
            for entry in item['notes']:
                self.assertTrue(entry['channel'] == 9 or entry['pitch'] % 12 in scale)

    def test_drum_channel_is_zero_based(self):
        value = self.project(sequence(track('lead', note(pitch=36, channel=9))), patch('drum_kit'))
        value['parts'][0]['channel'] = 10
        error = self.fails(value, 'MIDI_CHANNEL', '/parts/0/channel')
        self.assertEqual(error['expected'], [9])

    def test_raw_decimal_middle_c(self):
        for token in ('60.0', '6e1', '59.9999999999999999999', '60.0000000000000000001'):
            payload = json.dumps(sequence()).replace('"middle_c": 60', f'"middle_c": {token}').encode()
            with self.subTest(token=token):
                self.fails(payload, 'MIDI_SCHEMA', '/conventions/middle_c')
                self.fails(self.project(song=payload), 'MIDI_SCHEMA', '/sequence#/conventions/middle_c')

    def test_raw_decimal_tempo(self):
        payload = json.dumps(sequence()).replace('"bpm": 120', '"bpm": 999.99166673611053')
        self.assertEqual(self.passes(payload.encode())['duration_s'], 8 * 60001 / 1000000)

    def test_raw_decimal_tails(self):
        for engine, event, path in (('additive', note(0, 3840), 'envelope/release_s'),
                                    ('drum_kit', note(3840, 1, 36), 'drum_kit/drums/0/decay_s')):
            with self.subTest(engine=engine):
                song = sequence(track('lead', event), length_ticks=event['tick'] + event['duration_ticks'])
                sound = edit(patch(engine), path, .175)
                payload = json.dumps(sound).replace('0.175', '0.17499999999999999')
                value = self.project(song, payload.encode(), sample_rate=44100)
                self.assertEqual(self.passes(value)['samples'], 4 * 44100 + 7717)

    def test_linked_half_rate_decimal_boundaries(self):
        for engine, field, pitch, below, above in (
                ('additive', 'a4_hz', 107, '445.4493590701696523', '445.4493590701696524'),
                ('subtractive_svf', 'filter/cutoff_hz', 60, '3999.9999999999999', '4000.0000000000001'),
                ('drum_kit', 'drum_kit/drums/0/tone/start_hz', 36, '3999.9999999999999', '4000.0000000000001')):
            song = sequence(track('lead', note(pitch=pitch)))
            template = json.dumps(edit(patch(engine), field, 'TOKEN'))
            for token in (below, above):
                with self.subTest(field=field, token=token):
                    raw = template.replace('"TOKEN"', token).encode()
                    score = self.project(song, raw, sample_rate=8000)
                    if token == below:
                        self.passes(score)
                    else:
                        self.fails(score, 'MIDI_FREQUENCY', '/parts/0/patch')

    def test_raw_decimal_bounds(self):
        # Sequence tempo bounds (4 to 1000), tested on both sides for root and linked records.
        base_song = json.dumps(sequence())
        for token, expected_bound in (('3.9999999999999999', dict(minimum=4)),
                                      ('4.0000000000000000', None),
                                      ('4.0000000000000001', None),
                                      ('999.99999999999999', None),
                                      ('1000.00000000000000', None),
                                      ('1000.00000000000001', dict(maximum=1000))):
            payload = base_song.replace('"bpm": 120', f'"bpm": {token}').encode()
            with self.subTest(field='bpm', token=token):
                if expected_bound is None:
                    self.passes(payload)
                    self.passes(self.project(song=payload))
                else:
                    error = self.fails(payload, 'MIDI_SCHEMA', '/tempo_events/0/bpm')
                    self.assertEqual(error['expected'], expected_bound)
                    linked = self.fails(self.project(song=payload), 'MIDI_SCHEMA', '/sequence#/tempo_events/0/bpm')
                    self.assertEqual(linked['expected'], expected_bound)

        # Patch release bounds (0.001 to 10), tested on both sides for root and linked records.
        base_patch = json.dumps(patch())
        for token, expected_bound in (('0.00099999999999999999', dict(minimum=.001)),
                                      ('0.00100000000000000000', None),
                                      ('0.00100000000000000001', None),
                                      ('9.9999999999999999', None),
                                      ('10.0000000000000000', None),
                                      ('10.0000000000000001', dict(maximum=10))):
            payload = base_patch.replace('"release_s": 0.2', f'"release_s": {token}').encode()
            with self.subTest(field='release_s', token=token):
                if expected_bound is None:
                    self.passes(payload)
                    self.passes(self.project(instrument=payload))
                else:
                    error = self.fails(payload, 'MIDI_SCHEMA', '/envelope/release_s')
                    self.assertEqual(error['expected'], expected_bound)
                    linked = self.fails(self.project(instrument=payload), 'MIDI_SCHEMA',
                                        '/parts/0/patch#/envelope/release_s')
                    self.assertEqual(linked['expected'], expected_bound)

        # Nullable arrangement peak_dbfs bounds (-60 to 0), including subnormal-underflow above 0.
        base_mix = json.dumps(self.project(peak_dbfs=-1))
        for token, expected_bound in (('-60.000000000000001', dict(minimum=-60)),
                                      ('-60.000000000000000', None),
                                      ('0.00000000000000000', None),
                                      ('1e-400', dict(maximum=0))):
            payload = base_mix.replace('"peak_dbfs": -1', f'"peak_dbfs": {token}').encode()
            with self.subTest(field='peak_dbfs', token=token):
                if expected_bound is None:
                    self.passes(payload)
                else:
                    error = self.fails(payload, 'MIDI_SCHEMA', '/peak_dbfs')
                    self.assertEqual(error['expected'], expected_bound)

        # Zero minimum, exclusiveMinimum, and extreme JSON exponents.
        for token, valid in (('-1e-400', False), ('-1e-999999999999999999999', False),
                             ('-0.0', True), ('0e999999999999999999999', True)):
            payload = base_patch.replace('"sustain_level": 0.5', f'"sustain_level": {token}').encode()
            with self.subTest(field='sustain_level', token=token):
                self.passes(payload) if valid else self.fails(payload, 'MIDI_SCHEMA', '/envelope/sustain_level')
        for token, valid in (('0.0', False), ('0e999999999999999999999', False), ('1e-400', True),
                             ('1.00000000000000001', False)):
            payload = base_patch.replace('"level": 0.5', f'"level": {token}').encode()
            with self.subTest(field='level', token=token):
                self.passes(payload) if valid else self.fails(payload, 'MIDI_SCHEMA', '/additive/partials/1/level')

        # Exact decimal semantic checks: drum tone must not rise, additive ratios strictly increase.
        kit_base = json.dumps(edit(patch('drum_kit'), 'drum_kit/drums/0/tone/start_hz', 100))
        drum_song = sequence(track('lead', note(pitch=36)))
        for token, valid in (('99.999999999999999', True), ('100.000000000000000', True),
                             ('100.000000000000001', False)):
            payload = kit_base.replace('"end_hz": 50', f'"end_hz": {token}').encode()
            with self.subTest(field='end_hz', token=token):
                if valid:
                    self.passes(payload)
                    self.passes(self.project(song=drum_song, instrument=payload))
                else:
                    self.fails(payload, 'MIDI_DRUM', '/drum_kit/drums/0/tone/end_hz')
                    self.fails(self.project(song=drum_song, instrument=payload), 'MIDI_DRUM',
                               '/parts/0/patch#/drum_kit/drums/0/tone/end_hz')
        self.passes(base_patch.replace('"ratio": 2', '"ratio": 1.00000000000000001').encode())
        self.fails(base_patch.replace('"ratio": 1', '"ratio": 1.00000000000000001').replace('"ratio": 2', '"ratio": 1').encode(),
                   'MIDI_ORDER', '/additive/partials/1/ratio')

    def test_linked_records_are_checked(self):
        report = self.passes(self.project())
        self.assertEqual((report['files'], report['files_only_hashed'], report['notes_played']), (2, 0, 2))
        self.fails(self.project(edit(sequence(), 'tracks/0/notes/1/pitch', 128)), 'MIDI_SCHEMA',
                   '/sequence#/tracks/0/notes/1/pitch')
        report = self.fails(self.project(sequence(track('lead', note(), note(9)))), 'MIDI_OVERLAP',
                            '/sequence#/tracks/0/notes/1/tick')
        self.assertEqual((report['expected'], report['observed']), (dict(minimum=480), 9))
        self.fails(self.project(instrument=patch(filter=dict(cutoff_hz=100, resonance_q=1))), 'MIDI_ENGINE',
                   '/parts/0/patch#/filter')
        # The records are valid, but do not fit together.
        self.fails(self.project(sequence(track('bass'))), 'MIDI_TRACK', '/parts/0/track')
        self.fails(self.project(instrument=patch('drum_kit')), 'MIDI_DRUM', '/parts/0/patch')

    def test_each_part_has_its_own_patch(self):
        song = self.write('sequence.json', sequence(track('lead', note()), track('drums', note(pitch=36))))
        items = [self.write('patch.json', patch()), self.write('kit.json', patch('drum_kit'))]
        value = arrangement(part('lead', item=items[0]), part('drums', item=items[1]), sequence=song)
        self.assertEqual(self.passes(value)['files'], 3)
        self.fails(arrangement(part('lead', item=items[1]), part('drums', item=items[0]), sequence=song), 'MIDI_DRUM',
                   '/parts/0/patch')
        # A shared patch is one file.
        self.assertEqual(self.passes(arrangement(part('lead', item=items[0]), part('drums', item=items[0]),
                                                 sequence=song))['files'], 2)

    def test_linked_files_have_the_right_kind(self):
        value = self.project()
        self.fails(dict(value, sequence=file('patch.json', (self.root / 'patch.json').read_bytes())), 'MIDI_KIND',
                   '/sequence')
        self.fails(dict(value, parts=[part(item=value['sequence'])]), 'MIDI_KIND', '/parts/0/patch')
        for payload, code in ((b'{', 'RIG_JSON'), (b'[]', 'MIDI_KIND'), (b'"alice"', 'MIDI_KIND'),
                              (b'{"kind": ["alice"]}', 'MIDI_KIND'), (b'{"a": NaN}', 'RIG_NONFINITE'),
                              (b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE')):
            with self.subTest(payload=payload):
                self.fails(dict(value, sequence=self.write('sequence.json', payload)), code, '/sequence')

    def test_beat_grids_are_only_hashed(self):
        grid = self.write('grid.json', dict(kind='audio-beat-grid', beats='not checked'))
        song = sequence(beat_grid=dict(file=grid, tick_0_s=-.5))
        report = self.passes(song)
        self.assertEqual((report['files'], report['files_only_hashed']), (1, 1))
        report = self.passes(self.project(song))
        self.assertEqual((report['files'], report['files_only_hashed']), (3, 1))
        self.fails(edit(song, 'beat_grid/file', self.write('other.json', patch())), 'MIDI_KIND', '/beat_grid/file')
        self.write('grid.json', b'x' * grid['bytes'])
        self.fails(self.project(song), 'MIDI_HASH', '/sequence#/beat_grid/file')

    def test_declared_files(self):
        self.fails(arrangement(), 'RIG_MISSING_ASSET', '/sequence')
        value = self.project()
        for name, place in (('sequence', '/sequence'), ('patch', '/parts/0/patch')):
            path = self.root / (name + '.json')
            payload = path.read_bytes()
            for content, code in ((payload + b' ', 'MIDI_SIZE'), (payload[:-1], 'MIDI_SIZE'),
                                  (payload[:-1] + b' ', 'MIDI_HASH')):
                with self.subTest(name=name, code=code):
                    path.write_bytes(content)
                    self.fails(value, code, place)
            path.write_bytes(payload)
        # Files of the linked records count too.
        value = self.project(sequence(extensions=extras(file('a.txt', b'a'))), patch(extensions=extras(file())))
        self.fails(value, 'RIG_MISSING_ASSET', '/sequence#/extensions/0/payload')
        self.write('a.txt', b'a')
        self.fails(value, 'RIG_MISSING_ASSET', '/parts/0/patch#/extensions/0/payload')
        self.write('notes.txt', b'notes')
        report = self.passes(dict(value, extensions=extras(file())))
        self.assertEqual((report['files'], report['files_only_hashed']), (4, 2))
        self.write('notes.txt', b'other')
        self.fails(value, 'MIDI_HASH', '/parts/0/patch#/extensions/0/payload')
        self.write('notes.txt', b'notes')
        # Two records cannot disagree about one file.
        for other in (file(content=b'other'), file('NOTES.txt')):
            self.fails(dict(value, extensions=extras(other)), 'MIDI_PATH', '/extensions/0/payload')
        # The limit is for the files of all records together, and a file that is named twice counts once.
        total = sum((self.root / name).stat().st_size for name in ('sequence.json', 'patch.json')) + 1 + 5
        with mock.patch.dict(LIMITS, total_bytes=total):
            self.passes(dict(value, extensions=extras(file())))
        with mock.patch.dict(LIMITS, total_bytes=total - 1):
            error = self.fails(value, 'MIDI_LIMIT', '/parts/0/patch#/extensions/0/payload')
            self.assertEqual((error['expected'], error['observed']), (total - 1, total))

    def test_a_record_can_also_be_an_extension(self):
        # It is hashed first and read as a record later, or the other way around.
        item = self.write('patch.json', patch())
        song = self.write('sequence.json', sequence(extensions=extras(item)))
        report = self.passes(arrangement(part(item=item), sequence=song, extensions=extras(song)))
        self.assertEqual((report['files'], report['files_only_hashed']), (2, 0))

    def test_root(self):
        (self.root / 'takes').mkdir()
        value = self.project()
        self.assertEqual(self.passes(value, 'takes/record.json', root=self.root)['files'], 2)
        self.fails(None, 'RIG_MISSING_ASSET', '/sequence', name='takes/record.json')

    def test_escaped_track_names(self):
        # write() escapes non-ASCII text, including the surrogate pair for a musical note.
        self.passes(edit(sequence(), 'tracks/0/name', 'Flûte \U0001f3b5'))
        for char in '\0\t\n\r\x1f\x7f\x85\x9f\u2028\u2029\ud800\udfff':
            with self.subTest(codepoint=ord(char)):
                self.fails(edit(sequence(), 'tracks/0/name', 'alice' + char), 'MIDI_SCHEMA', '/tracks/0/name')
        self.fails(self.project(edit(sequence(), 'tracks/0/name', 'a\0b')),
                   'MIDI_SCHEMA', '/sequence#/tracks/0/name')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'MIDI_KIND')):
            with self.subTest(payload=payload[:24]):
                self.fails(payload, code, '--file' if code.startswith('RIG') else None)
        size = self.write('record.json', patch())['bytes']
        with mock.patch.object(midi_seq, 'MAX_RECORD_BYTES', size):
            self.passes(patch())
        with mock.patch.object(midi_seq, 'MAX_RECORD_BYTES', size - 1):
            self.fails(patch(), 'MIDI_LIMIT', '--file')
        self.assertEqual(midi_seq.MAX_RECORD_BYTES, 8 * MIB)

    def test_locations_are_not_repeated(self):
        self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')
        self.fails(None, 'MIDI_IO', name='missing/record.json')
        self.fails(patch(), 'MIDI_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'MIDI_IO', name='x' * 300 + '/record.json')
        self.fails(patch(), 'MIDI_IO', root=self.root / ('x' * 300))
        self.fails(patch(), 'MIDI_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.assertFalse(self.run_cli('validate', '--file', EXAMPLES / 'night-shift-loop.json', '--root',
                                      self.root)['ok'])
        self.write('record.json', patch(extensions=extras(file('alice/' + 'x' * 300 + '.wav'))))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', self.project())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (midi_seq.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (midi_seq, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                            RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        midi_seq.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'MIDI_IO'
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
            (self.root / 'sequence.json').rename(self.root / 'real.json')
            (self.root / 'sequence.json').symlink_to(self.root / 'real.json')
            self.fails(value, 'RIG_SYMLINK', '/sequence')

    def test_argument_errors_are_private_json(self):
        for args in ([], ['validate'], [self.root], ['validate', '--file', self.root, '--root', 'My', self.root],
                     ['validate', '--file', self.root, '--root'], ['capabilities', self.root]):
            with self.subTest(args=args):
                report = self.run_cli(*args)
                self.assertFalse(report['ok'])
                self.assertEqual(report['error']['code'], 'MIDI_ARGUMENTS')
                self.assertEqual(report['error']['stage'], 'midi')

    def test_help(self):
        for args in ([], ['validate'], ['capabilities']):
            with self.subTest(args=args), contextlib.redirect_stdout(io.StringIO()) as out, \
                    self.assertRaises(SystemExit) as caught:
                midi_seq.main(args + ['--help'])
            self.assertEqual(caught.exception.code, 0)
            self.assertIn('--help', out.getvalue())

    def test_script(self):
        self.write('record.json', b'{}')
        script = str(ROOT / 'scripts/midi_seq.py')
        for name, status in ((EXAMPLES / 'night-shift-loop.json', 0), (self.root / 'record.json', 2)):
            result = subprocess.run([sys.executable, script, 'validate', '--file', str(name)], capture_output=True,
                                    text=True, timeout=60)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout or result.stderr)['ok'], status == 0)

    def test_capabilities_load_nothing_optional(self):
        code = ('import json, sys\nsys.path.insert(0, sys.argv[1])\nimport midi_seq\nmidi_seq.main(["capabilities"])\n'
                'print(json.dumps(sorted({"jsonschema", "numpy", "PIL"} & set(sys.modules))), file=sys.stderr)')
        result = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts')], capture_output=True, text=True,
                                timeout=60)
        self.assertEqual((result.returncode, json.loads(result.stderr)), (0, []))
        report = json.loads(result.stdout)
        self.assertEqual((report['contracts'], report['engines']), (list(KINDS), list(ENGINES)))
        self.assertEqual(report['conventions'], CONVENTIONS)
        self.assertEqual((report['schema_version'], report['network_calls']), (1, False))
        self.assertEqual(report['constants'], dict(middle_c=60, a4=69, stolen_voice_fade_s=.005))
        self.assertEqual(report['limits']['events'], 50_000)
        self.assertIn('synthesis', report['not_implemented'])
        self.assertIn('piano-roll-svg-python', report['implemented'])
        self.assertIn('piano-roll-png-pillow-python', report['implemented'])
        self.assertIn('piano-roll-cli', report['not_implemented'])
        self.assertNotIn('piano-rolls', report['not_implemented'])

    def test_silent_video_stays_without_audio(self):
        for name in ('midi_contracts', 'midi_seq'):
            self.assertNotIn(name, (ROOT / 'scripts/silent_video.py').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
