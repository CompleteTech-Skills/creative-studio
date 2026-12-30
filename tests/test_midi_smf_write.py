import copy
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_smf
import midi_seq
from midi_contracts import CONVENTIONS, SEQUENCE, SCALES


def fixture():
    def track(name, notes):
        return dict(id=name, name=name, notes=notes, controls=[], programs=[])
    def note(t, d, ch, pitch, vel):
        return dict(tick=t, duration_ticks=d, channel=ch, pitch=pitch, velocity=vel)
    a = track('lead', [note(0, 24, 0, 60, 101), note(24, 12, 0, 60, 80)])
    a['controls'] = [dict(tick=0, channel=0, controller=7, value=80)]
    a['programs'] = [dict(tick=0, channel=0, program=4)]
    b = track('bass', [note(10, 15, 0, 48, 70)])
    return dict(schema_version=1, kind=SEQUENCE, id='song', version='1.0.0',
                conventions=copy.deepcopy(CONVENTIONS[SEQUENCE]), ppqn=50, length_ticks=200,
                tempo_events=[dict(tick=0, bpm=120), dict(tick=100, bpm=60)],
                time_signatures=[dict(tick=0, numerator=4, denominator=4)], keys=[],
                tracks=[a, b], beat_grid=None)


class WriterTests(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'test.mid'
            path.write_bytes(data)
            return midi_smf.read_smf(path)[0]

    def test_read_with_symlinked_temporary_root(self):
        data = midi_smf.write_smf(fixture())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            link = root / 'link'
            try:
                link.symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('directory symlinks unavailable')
            with tempfile.TemporaryDirectory(dir=link) as nested:
                with patch('tempfile.TemporaryDirectory') as temporary:
                    temporary.return_value.__enter__.return_value = nested
                    self.assertEqual(self.read(data)['ppqn'], 50)

    def test_type_one_roundtrip_and_stable(self):
        seq = fixture()
        before = copy.deepcopy(seq)
        data = midi_smf.write_smf(seq, 1)
        self.assertEqual(data, midi_smf.write_smf(seq, 1))
        result = self.read(data)
        for key in ('ppqn', 'length_ticks', 'tempo_events', 'time_signatures'):
            self.assertEqual(result[key], seq[key])
        for actual, original in zip(result['tracks'], seq['tracks']):
            for key in ('name', 'notes', 'controls', 'programs'):
                self.assertEqual(actual[key], original[key])
        self.assertEqual(seq, before)

    def test_type_zero_and_unrepresentable_overlap(self):
        seq = fixture()
        result = self.read(midi_smf.write_smf(seq, 0))
        self.assertEqual(len(result['tracks'][0]['notes']), 3)
        seq['tracks'][1]['notes'][0].update(pitch=60, tick=10)
        with self.assertRaises(ValueError):
            midi_smf.write_smf(seq, 0)

    def test_type_one_rejects_overlapping_notes_across_tracks(self):
        for tick, duration in ((10, 20), (5, 10), (0, 20), (10, 10)):
            with self.subTest(tick=tick, duration=duration):
                seq = fixture()
                lead, bass = seq['tracks']
                lead.update(notes=lead['notes'][:1], controls=[], programs=[])
                lead['notes'][0]['duration_ticks'] = 20
                bass['notes'][0].update(tick=tick, duration_ticks=duration, pitch=60)
                # Separate tracks are valid in a sequence, even for identical notes.
                midi_smf._sequence_for_output(seq)
                with self.assertRaisesRegex(ValueError, 'overlapping notes'):
                    midi_smf.write_smf(seq, 1)
                bass['notes'][0]['channel'] = 1
                result = self.read(midi_smf.write_smf(seq, 1))
                self.assertEqual([t['notes'] for t in result['tracks']],
                                 [lead['notes'], bass['notes']])

    def test_type_one_reuses_pitch_in_earlier_track_after_release(self):
        seq = fixture()
        lead, bass = seq['tracks']
        bass['notes'][0].update(tick=37, pitch=60)
        seq['tracks'].reverse()
        result = self.read(midi_smf.write_smf(seq))
        self.assertEqual([t['notes'] for t in result['tracks']], [bass['notes'], lead['notes']])

    def test_type_one_requires_ordered_events_in_one_track(self):
        def event(kind, value):
            if kind == 'control':
                return 'controls', dict(tick=10, channel=0, controller=0, value=value)
            if kind == 'program':
                return 'programs', dict(tick=10, channel=0, program=value)
            return 'notes', dict(tick=0 if kind == 'off' else 10, duration_ticks=10,
                                 channel=0, pitch=60, velocity=value)

        for first in ('off', 'control', 'program', 'on'):
            for second in ('off', 'control', 'program', 'on'):
                if first == second and first in ('off', 'on'):
                    continue
                with self.subTest(first=first, second=second):
                    seq = fixture()
                    for track, kind, value in zip(seq['tracks'], (first, second), (1, 2)):
                        track.update(notes=[], controls=[], programs=[])
                        key, item = event(kind, value)
                        track[key].append(item)
                    with self.assertRaisesRegex(ValueError, 'across tracks'):
                        midi_smf.write_smf(seq, 1)
                    midi_smf.write_smf(seq, 0)
                    item['channel'] = 1
                    midi_smf.write_smf(seq, 1)

    def test_type_one_parallel_notes(self):
        seq = fixture()
        lead, bass = seq['tracks']
        bass['notes'][0].update(tick=24, duration_ticks=12)
        lead['notes'] = lead['notes'][1:]
        result = self.read(midi_smf.write_smf(seq))
        self.assertEqual([t['notes'] for t in result['tracks']], [lead['notes'], bass['notes']])

    def test_bank_select_before_program(self):
        seq = fixture()
        lead, bass = seq['tracks']
        bass['controls'] = [dict(tick=0, channel=0, controller=0, value=2)]
        with self.assertRaisesRegex(ValueError, 'across tracks'):
            midi_smf.write_smf(seq)
        ordered = bytes((0xb0, 7, 80, 0, 0xb0, 0, 2, 0, 0xc0, 4, 0, 0x90, 60, 101))
        self.assertIn(ordered, midi_smf.write_smf(seq, 0))
        lead['controls'].extend(bass['controls'])
        bass['controls'] = []
        self.assertIn(ordered, midi_smf.write_smf(seq, 1))

    def test_output_limits(self):
        with patch.object(midi_smf, 'MAX_EVENTS', 2), self.assertRaises(ValueError):
            midi_smf.write_smf(fixture())
        with patch.object(midi_smf, 'MAX_BYTES', 20), self.assertRaises(ValueError):
            midi_smf.write_smf(fixture())

    def test_grid_fraction_swing_collision_and_copy(self):
        seq = fixture()
        seq['tracks'][0]['notes'] = [dict(tick=5, duration_ticks=2, channel=0, pitch=60, velocity=10),
                                     dict(tick=7, duration_ticks=3, channel=0, pitch=60, velocity=20)]
        before = copy.deepcopy(seq)
        result = midi_smf.quantize_starts(seq, 32, swing=0)
        notes = result['tracks'][0]['notes']
        self.assertEqual([n['tick'] for n in notes], [6, 7])
        self.assertTrue(all(n['duration_ticks'] >= 1 for n in notes))
        self.assertEqual(seq, before)
        swung = midi_smf.quantize_starts(fixture(), 8, swing=0.5)
        self.assertEqual(swung['tracks'][1]['notes'][0]['tick'], 0)

    def test_grid_shared_note_occurrences_are_independent(self):
        seq = fixture()
        def note(tick):
            return dict(tick=tick, duration_ticks=1, channel=0, pitch=60, velocity=70)
        shared = note(10)
        seq['tracks'][0]['notes'] = [shared, note(11)]
        seq['tracks'][1]['notes'] = [note(1), shared]
        before = copy.deepcopy(seq)
        result = midi_smf.quantize_starts(seq, 4)
        self.assertEqual([[n['tick'] for n in t['notes']] for t in result['tracks']],
                         [[0, 1], [0, 1]])
        midi_smf._sequence_for_output(result)
        # Both tracks now end and restart the same pitch at tick 1.
        with self.assertRaisesRegex(ValueError, 'across tracks'):
            midi_smf.write_smf(result)
        self.assertEqual(seq, before)


    def test_grid_ties_swing_and_exhaustion(self):
        seq = fixture()
        seq['tracks'][0]['notes'] = [dict(tick=25, duration_ticks=1, channel=0, pitch=60, velocity=70)]
        self.assertEqual(midi_smf.quantize_starts(seq, 4)['tracks'][0]['notes'][0]['tick'], 50)
        seq['tracks'][0]['notes'][0]['tick'] = 36
        self.assertEqual(midi_smf.quantize_starts(seq, 8, swing=1)['tracks'][0]['notes'][0]['tick'], 38)
        seq['length_ticks'] = 2
        seq['tempo_events'] = seq['tempo_events'][:1]
        seq['tracks'][0]['notes'] = [dict(tick=1, duration_ticks=1, channel=0, pitch=60, velocity=70)]
        seq['tracks'][1]['notes'] = []
        # A 50-tick grid rounds this start to zero, so it remains valid.
        self.assertEqual(midi_smf.quantize_starts(seq, 4)['tracks'][0]['notes'][0]['tick'], 0)
        seq['length_ticks'] = 51
        seq['tracks'][0]['notes'] = [dict(tick=49, duration_ticks=1, channel=0, pitch=60, velocity=70),
                                     dict(tick=50, duration_ticks=1, channel=0, pitch=60, velocity=70)]
        with self.assertRaisesRegex(ValueError, 'room'):
            midi_smf.quantize_starts(seq, 4)


    def test_key_and_optional_dependencies(self):
        seq = fixture()
        seq['keys'] = [dict(tick=0, tonic='D', scale='minor')]
        self.assertEqual(self.read(midi_smf.write_smf(seq))['keys'], seq['keys'])
        seq['keys'][0]['scale'] = 'dorian'
        with self.assertRaises(ValueError):
            midi_smf.write_smf(seq)
        code = "import sys;sys.path[:0]=['scripts','tests'];import midi_smf,test_midi_smf_write as t;midi_smf.write_smf(t.fixture());midi_smf.quantize_starts(t.fixture(),32)"
        subprocess.run([sys.executable, '-S', '-c', code], check=True)

    def test_all_key_modes(self):
        for scale in SCALES:
            with self.subTest(scale=scale):
                seq = fixture()
                seq['keys'] = [dict(tick=0, tonic='C', scale=scale)]
                if scale in ('major', 'minor'):
                    data = midi_smf.write_smf(seq)
                    mode = int(scale == 'minor')
                    self.assertIn(bytes((0xff, 0x59, 2, 0 if not mode else 0xfd, mode)), data)
                else:
                    with self.assertRaisesRegex(ValueError, 'key signatures'):
                        midi_smf.write_smf(seq)

    def test_decoded_decimal_tempos_and_bounds(self):
        def decoded(token):
            payload = json.dumps(fixture()).replace('"bpm": 120', '"bpm": ' + token, 1)
            return midi_seq._decode(payload.encode(), 'test')

        for token in ('120.5', '4.0000000000000000001', '999.9999999999999999999'):
            with self.subTest(token=token):
                seq = decoded(token)
                midi_smf.write_smf(seq)
                midi_smf.quantize_starts(seq, 8)
        for token in ('3.9999999999999999999', '1000.0000000000000001', 'true'):
            with self.subTest(token=token):
                seq = decoded(token)
                for operation in (midi_smf.write_smf, lambda s: midi_smf.quantize_starts(s, 8)):
                    with self.assertRaises(ValueError):
                        operation(seq)
        for value in (float('inf'), float('-inf'), float('nan')):
            seq = fixture()
            seq['tempo_events'][0]['bpm'] = value
            for operation in (midi_smf.write_smf, lambda s: midi_smf.quantize_starts(s, 8)):
                with self.assertRaises(ValueError):
                    operation(seq)


if __name__ == '__main__':
    unittest.main()
