import copy
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_smf
from midi_contracts import CONVENTIONS, SEQUENCE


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
            path = Path(directory) / 'test.mid'
            path.write_bytes(data)
            return midi_smf.read_smf(path)[0]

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


if __name__ == '__main__':
    unittest.main()
