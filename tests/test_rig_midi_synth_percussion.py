"""Offline tests for the deterministic MIDI pluck and drum voices."""
import math
import random
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_synth_percussion as synth
import midi_contracts


def pluck_patch(ring_s=1.0, brightness=.5):
    return {'a4_hz': 440, 'velocity_sensitivity': 1,
            'envelope': {'attack_s': .01, 'decay_s': .02,
                         'sustain_level': .5, 'release_s': .03},
            'karplus_strong': {'ring_s': ring_s, 'brightness': brightness}}


def drum_patch(drums, velocity_sensitivity=1):
    return {'drum_kit': {'drums': drums}, 'velocity_sensitivity': velocity_sensitivity}


def kick(pitch=36, decay_s=.1, gain_db=0):
    return {'pitch': pitch, 'sound': 'kick',
            'tone': {'start_hz': 160, 'end_hz': 50, 'sweep_s': .08},
            'decay_s': decay_s, 'gain_db': gain_db}


class MidiSynthPercussionTest(unittest.TestCase):
    @staticmethod
    def render_in_blocks(voice, total, block_size):
        result = []
        while len(result) < total:
            result.extend(voice.render(min(block_size, total - len(result))))
        return result

    def test_pluck_fundamental_tracks_tuning_across_octaves(self):
        rate = 16000
        for pitch in (36, 48, 60, 72, 84):
            with self.subTest(pitch=pitch):
                samples = np.asarray(synth.render_pluck(pluck_patch(), pitch, rate, rate * 2), dtype=float)
                self.assertEqual(len(samples), rate * 2)
                self.assertTrue(np.all(np.isfinite(samples)))
                self.assertAlmostEqual(float(np.mean(samples)), 0, delta=.02)
                analysis = samples[rate // 4:]
                analysis = (analysis - np.mean(analysis)) * np.hanning(len(analysis))
                spectrum = np.abs(np.fft.rfft(analysis))
                frequency = np.fft.rfftfreq(len(analysis), 1 / rate)
                expected = 440 * 2 ** ((pitch - 69) / 12)
                fundamental = (frequency >= expected - 3) & (frequency <= expected + 3)
                peak = frequency[fundamental][int(np.argmax(spectrum[fundamental]))]
                self.assertLessEqual(abs(peak - expected), 1.1)

    def test_pluck_loop_phase_tunes_pitches_above_quarter_sample_rate(self):
        rate = 16000
        for pitch in (108, 112):
            with self.subTest(pitch=pitch):
                voice = synth.PluckedString(pluck_patch(), pitch, rate)
                frequency = midi_contracts.note_frequency_hz(pitch, 440)
                omega = 2 * math.pi * frequency / rate
                z = complex(math.cos(omega), -math.sin(omega))
                response = (voice._allpass + z) / (1 + voice._allpass * z)
                phase = voice._delay * omega - math.atan2(response.imag, response.real)
                self.assertAlmostEqual(phase, 2 * math.pi, places=10)

    def test_high_strings_retain_fundamental_without_dc(self):
        patch = pluck_patch()
        patch['envelope'] = {'attack_s': .001, 'decay_s': .001,
                             'sustain_level': 1, 'release_s': .03}
        for rate in (16000, 44100):
            # MIDI 120 exceeds Nyquist at 16 kHz.
            for pitch in (96, 108, 119 if rate == 16000 else 120):
                for seed in (0, 17, 99):
                    with self.subTest(rate=rate, pitch=pitch, seed=seed):
                        wave = np.asarray(synth.render_pluck(patch, pitch, rate, rate // 2, seed=seed))
                        frequency = midi_contracts.note_frequency_hz(pitch, 440)
                        def fundamental(start, end):
                            segment = wave[int(start * rate):int(end * rate)]
                            t = np.arange(len(segment)) / rate
                            return abs(np.mean(segment * np.exp(-2j * np.pi * frequency * t))) * 2
                        early = fundamental(.05, .1)
                        late = fundamental(.25, .3)
                        self.assertGreater(early, .005)
                        self.assertGreater(late / early, .20)
                        self.assertLess(late / early, .30)
                        segment = wave[int(.1 * rate):int(.2 * rate)]
                        self.assertLess(abs(float(np.mean(segment))), .01)

    def test_pluck_ring_time_controls_decay(self):
        rate = 8000
        samples = np.asarray(synth.render_pluck(pluck_patch(ring_s=.2), 57, rate, rate), dtype=float)
        early = np.sqrt(np.mean(samples[rate // 10:rate // 5] ** 2))
        late = np.sqrt(np.mean(samples[rate // 2:rate * 3 // 4] ** 2))
        self.assertGreater(early, 0)
        self.assertLess(late, early)

    def test_pluck_velocity_uses_contract_sensitivity_after_envelopes(self):
        rate = 8000
        patch = pluck_patch(ring_s=.2)
        full = synth.render_pluck(patch, 57, rate, 800, seed=13)
        soft = synth.render_pluck(patch, 57, rate, 800, seed=13, velocity=64)
        expected_gain = midi_contracts.velocity_gain(64, 1)
        for actual, reference in zip(soft, full):
            self.assertAlmostEqual(actual, reference * expected_gain, places=15)

    def test_pluck_applies_patch_attack_decay_sustain_and_release(self):
        rate = 8000
        patch = pluck_patch(ring_s=.1)
        samples = synth.render_pluck(patch, 57, rate, 1200, seed=17)
        raw = synth.render_pluck({**patch, 'envelope': {
            'attack_s': .01, 'decay_s': .02, 'sustain_level': 1, 'release_s': .03
        }}, 57, rate, 1200, seed=17)
        # At the start of attack the patch envelope is zero; during release the
        # same deterministic string is attenuated relative to a held note.
        self.assertEqual(samples[0], 0)
        self.assertLess(abs(samples[840]), abs(raw[840]))

    def test_pluck_ideal_peak_stays_in_range_across_seeds_and_pitches(self):
        for pitch in (36, 57, 72):
            for seed in (0, 17, 99):
                with self.subTest(pitch=pitch, seed=seed):
                    samples = synth.render_pluck(pluck_patch(), pitch, 8000, 800, seed=seed)
                    self.assertLessEqual(max(abs(value) for value in samples), 1.0)

    def test_pluck_is_invariant_to_render_block_size(self):
        rate, total = 8000, 2400
        expected = synth.PluckedString(pluck_patch(), 57, rate, seed=17).render(total)
        for block_size in (1, 31, 256):
            with self.subTest(block_size=block_size):
                actual = self.render_in_blocks(synth.PluckedString(pluck_patch(), 57, rate, seed=17),
                                               total, block_size)
                self.assertEqual(actual, expected)

    def test_drum_is_repeatable_seeded_and_independent_of_note_length(self):
        rate = 8000
        patch = drum_patch([kick(decay_s=.1)])
        first = synth.render_drum(patch, 36, rate, rate, seed=22)
        self.assertEqual(first, synth.render_drum(patch, 36, rate, rate, seed=22))
        self.assertNotEqual(first, synth.render_drum(patch, 36, rate, rate, seed=23))
        self.assertEqual(len(first), rate)
        self.assertTrue(all(value == 0 for value in first[rate // 10:]))

    def test_drum_gain_db_scales_amplitude_independently(self):
        rate = 8000
        quiet = synth.render_drum(drum_patch([kick(gain_db=-6)]), 36, rate, 400, seed=13)
        full = synth.render_drum(drum_patch([kick(gain_db=0)]), 36, rate, 400, seed=13)
        index = next(i for i, value in enumerate(full) if value != 0)
        self.assertAlmostEqual(quiet[index] / full[index], 10 ** (-6 / 20), places=12)

    def test_drum_velocity_uses_contract_sensitivity_after_voice_envelope(self):
        rate = 8000
        patch = drum_patch([kick(decay_s=.1)], velocity_sensitivity=1)
        full = synth.render_drum(patch, 36, rate, 400, seed=13)
        soft = synth.render_drum(patch, 36, rate, 400, seed=13, velocity=64)
        expected_gain = midi_contracts.velocity_gain(64, 1)
        for actual, reference in zip(soft, full):
            self.assertAlmostEqual(actual, reference * expected_gain, places=15)

        insensitive = drum_patch([kick(decay_s=.1)], velocity_sensitivity=0)
        self.assertEqual(synth.render_drum(insensitive, 36, rate, 400, seed=13, velocity=64),
                         synth.render_drum(insensitive, 36, rate, 400, seed=13, velocity=127))

    def test_drum_tone_continues_at_end_frequency_after_fall_sweep(self):
        rate = 8000
        drum = kick(decay_s=.3)
        drum['tone']['sweep_s'] = .08
        seed = 1
        samples = synth.DrumVoice(drum, rate, seed=seed).render(rate // 8)
        index = int(drum['tone']['sweep_s'] * rate) + 30
        rng = random.Random(seed)
        noise = [rng.uniform(-1.0, 1.0) * .35 for _ in range(index + 1)]
        phase = sum(2 * math.pi * (drum['tone']['end_hz'] +
                     (drum['tone']['start_hz'] - drum['tone']['end_hz']) *
                     midi_contracts.fall(i / rate / drum['tone']['sweep_s'])) / rate
                    for i in range(index + 1))
        expected = (noise[index] + math.sin(phase)) / 1.35 * midi_contracts.fall(index / (rate * .3))
        self.assertAlmostEqual(samples[index], expected, places=12)

    def test_drum_uses_60_db_fall_and_keeps_ideal_peak_in_range(self):
        rate = 8000
        drum = kick(decay_s=.4)
        drum['tone']['sweep_s'] = .4
        samples = synth.DrumVoice(drum, rate, seed=23).render(rate // 2)
        self.assertLessEqual(max(abs(value) for value in samples), 1.0)
        # At half decay, both tone and noise are multiplied by the contract's fall.
        index = rate // 5
        rng = random.Random(23)
        raw_noise = [rng.uniform(-1.0, 1.0) * .35 for _ in range(index + 1)][index]
        phase = sum(2 * 3.141592653589793 * (drum['tone']['end_hz'] +
                     (drum['tone']['start_hz'] - drum['tone']['end_hz']) *
                     midi_contracts.fall(i / rate / drum['tone']['sweep_s'])) / rate
                    for i in range(index + 1))
        expected = (raw_noise + math.sin(phase)) / 1.35 * midi_contracts.fall(.5)
        self.assertAlmostEqual(samples[index], expected, places=12)

    def test_drum_pitch_assignment_is_exact(self):
        with self.assertRaises(ValueError):
            synth.render_drum(drum_patch([kick(36)]), 37, 8000, 800, seed=1)

    def test_drum_is_invariant_to_render_block_size(self):
        rate, total = 8000, 1600
        patch = drum_patch([kick(decay_s=.15)])
        expected = synth.DrumVoice(patch['drum_kit']['drums'][0], rate, seed=17).render(total)
        for block_size in (1, 31, 256):
            with self.subTest(block_size=block_size):
                actual = self.render_in_blocks(synth.DrumVoice(patch['drum_kit']['drums'][0], rate, seed=17),
                                               total, block_size)
                self.assertEqual(actual, expected)

    def test_hihat_is_seeded_noise_without_tone(self):
        rate = 8000
        hihat = {'pitch': 42, 'sound': 'hihat', 'tone': None, 'decay_s': .2, 'gain_db': -3}
        patch = drum_patch([hihat])
        first = synth.render_drum(patch, 42, rate, 800, seed=4)
        self.assertEqual(first, synth.render_drum(patch, 42, rate, 800, seed=4))
        self.assertNotEqual(first, synth.render_drum(patch, 42, rate, 800, seed=5))
        self.assertTrue(any(value != 0 for value in first))
        self.assertTrue(all(value == 0 for value in first[rate // 5:]))


if __name__ == '__main__':
    unittest.main()
