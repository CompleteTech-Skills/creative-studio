"""Offline tests for generated MIDI sequence records."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_compose
from midi_contracts import bar_starts, scale_pitch_classes, validate_contract


class ComposeTest(unittest.TestCase):
    def test_scores_are_valid_in_key_and_end_at_barline(self):
        for tonic, mode, meter in [('C', 'major', (4, 4)), ('F#', 'minor', (3, 4)),
                                    ('D', 'dorian', (6, 8)), ('Bb', 'major_pentatonic', (5, 16)),
                                    ('A', 'minor_pentatonic', (7, 32))]:
            with self.subTest(tonic=tonic, mode=mode, meter=meter):
                score = midi_compose.compose(tonic, mode, 117, 5, 123, meter=meter)
                validate_contract(score)
                starts = list(bar_starts(score))
                self.assertEqual(len(starts), 5)
                self.assertEqual(score['length_ticks'], 5 * meter[0] * 4 * score['ppqn'] // meter[1])
                self.assertEqual([t['id'] for t in score['tracks']], ['chords', 'bass', 'arpeggio', 'drums'])
                scale = set(scale_pitch_classes(tonic, mode))
                for index, track in enumerate(score['tracks']):
                    notes = track['notes']
                    self.assertTrue(notes)
                    self.assertEqual(notes, sorted(notes, key=lambda n: (n['tick'], n['channel'], n['pitch'])))
                    for note in notes:
                        self.assertLessEqual(note['tick'] + note['duration_ticks'], score['length_ticks'])
                        self.assertEqual(note['channel'], (0, 1, 2, 9)[index])
                        if index < 3:
                            self.assertIn(note['pitch'] % 12, scale)
                self.assertEqual([n['tick'] for n in score['tracks'][1]['notes']], starts)

    def test_seed_grooves_and_validation(self):
        args = ('C', 'major', 120, 8, 42)
        self.assertEqual(midi_compose.compose(*args), midi_compose.compose(*args))
        self.assertNotEqual(midi_compose.compose(*args), midi_compose.compose(*args[:-1], 43))
        straight = midi_compose.compose(*args, groove='straight')
        offbeat = midi_compose.compose(*args, groove='offbeat')
        self.assertNotEqual(straight['tracks'][2]['notes'], offbeat['tracks'][2]['notes'])
        with patch.object(midi_compose, 'validate_contract', wraps=validate_contract) as validate:
            result = midi_compose.compose(*args)
            self.assertIs(validate.call_args.args[0], result)

    def test_bad_inputs_and_limits_rejected(self):
        for kwargs in ({'bars': 0}, {'bars': 10**9}, {'bpm': 0}, {'tonic': 'H'},
                       {'mode': 'unknown'}, {'mode': []}, {'bpm': 10**400},
                       {'tonic': 'Cb', 'mode': 'minor'},
                       {'meter': (4, 3)}, {'meter': (0, 4)}, {'seed': True},
                       {'groove': 'unknown'}):
            params = dict(tonic='C', mode='major', bpm=120, bars=4, seed=0)
            params.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                midi_compose.compose(**params)

    def test_event_limit_counts_each_groove(self):
        args = ('C', 'major', 200, 2500, 0)
        score = midi_compose.compose(*args, groove='offbeat')
        events = sum(len(track['notes']) for track in score['tracks'])
        events += len(score['tempo_events']) + len(score['time_signatures']) + len(score['keys'])
        self.assertEqual(events, 40003)
        with self.assertRaises(ValueError):
            midi_compose.compose(*args, groove='straight')

    def test_nearby_chord_voicings(self):
        score = midi_compose.compose('C', 'major', 120, 16, 7)
        starts = list(bar_starts(score))
        chords = [[n['pitch'] for n in score['tracks'][0]['notes'] if n['tick'] == tick] for tick in starts]
        self.assertTrue(all(len(chord) == 3 and chord == sorted(chord) for chord in chords))
        self.assertTrue(all(max(abs(a - b) for a, b in zip(first, second)) <= 7
                            for first, second in zip(chords, chords[1:])))


if __name__ == '__main__':
    unittest.main()
