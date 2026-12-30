"""Focused tests for bounded additive and two-operator MIDI voice rendering."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from midi_synth_voices import render_voice


def patch(engine='additive', *, attack=.01, decay=.02, sustain=.5, release=.05, settings=None):
    return {
        'kind': 'synth-patch-spec',
        'engine': engine,
        'velocity_sensitivity': 0.0,
        'a4_hz': 440.0,
        'envelope': {
            'attack_s': attack, 'decay_s': decay,
            'sustain_level': sustain, 'release_s': release,
        },
        'additive': settings if engine == 'additive' else None,
        'two_op_fm': settings if engine == 'two_op_fm' else None,
    }


class MidiSynthVoiceTest(unittest.TestCase):
    def test_additive_voice_has_expected_fundamental(self):
        sample_rate = 8000
        samples, _ = render_voice(
            patch(settings={'partials': [{'ratio': 1, 'level': 1.0}]}),
            69, 127, sample_rate, 0, sample_rate,
        )
        # Ignore the attack transient, then find the isolated synthetic note's FFT peak.
        segment = samples[1000:7000]
        frequencies = np.fft.rfftfreq(len(segment), 1 / sample_rate)
        peak = frequencies[np.argmax(np.abs(np.fft.rfft(segment)))]
        self.assertAlmostEqual(peak, 440.0, delta=1.5)

    def test_additive_partials_at_or_above_nyquist_are_suppressed(self):
        samples, _ = render_voice(
            patch(settings={'partials': [
                {'ratio': 1, 'level': 1.0}, {'ratio': 20, 'level': 1.0},
            ]}),
            69, 127, 8000, 0, 4000,
        )
        clean, _ = render_voice(
            patch(settings={'partials': [{'ratio': 1, 'level': 1.0}]}),
            69, 127, 8000, 0, 4000,
        )
        np.testing.assert_allclose(samples, clean, atol=1e-12, rtol=0)

    def test_silence_before_note_and_after_release_boundary(self):
        samples, _ = render_voice(
            patch(settings={'partials': [{'ratio': 1, 'level': 1.0}]}),
            69, 127, 8000, 0, 2000, note_off_sample=800,
        )
        self.assertTrue(np.all(samples[:1] == 0))
        self.assertTrue(np.all(samples[1200:] == 0))

    def test_short_release_reaches_exact_silence(self):
        samples, _ = render_voice(
            patch(attack=.001, release=.002,
                  settings={'partials': [{'ratio': 1, 'level': 1.0}]}),
            69, 127, 8000, 0, 100, note_off_sample=80,
        )
        self.assertTrue(np.any(samples[80:96]))
        self.assertTrue(np.all(samples[96:] == 0))

    def test_release_during_attack_starts_from_current_envelope_level(self):
        settings = {'partials': [{'ratio': 1, 'level': 1.0}]}
        attack = .02
        release = .01
        sample_rate = 11025
        note_off = 55  # About 5 ms into a 20 ms attack.
        samples, _ = render_voice(
            patch(attack=attack, release=release, settings=settings),
            69, 127, sample_rate, 0, 160, note_off_sample=note_off,
        )
        # At note-off, the attack is only one quarter complete. The first released
        # sample must therefore be small and the short tail must not jump to full scale.
        self.assertLess(abs(samples[note_off]), .4)
        self.assertGreater(abs(samples[note_off]), 0.0)
        self.assertTrue(np.all(samples[note_off + 111:] == 0))

    def test_single_and_split_blocks_match_including_phase(self):
        settings = {'partials': [{'ratio': 1, 'level': 1.0}, {'ratio': 2, 'level': .2}]}
        spec = patch(settings=settings)
        whole, whole_phase = render_voice(spec, 64, 100, 11025, 0, 2000, note_off_sample=1300)
        first, phase = render_voice(spec, 64, 100, 11025, 0, 733, note_off_sample=1300)
        second, split_phase = render_voice(
            spec, 64, 100, 11025, 733, 1267, note_off_sample=1300, phase=phase,
        )
        np.testing.assert_allclose(np.concatenate((first, second)), whole, atol=1e-12, rtol=0)
        self.assertAlmostEqual(split_phase, whole_phase, places=12)

    def test_noninteger_additive_ratio_preserves_phase_across_blocks(self):
        spec = patch(settings={'partials': [{'ratio': 1.5, 'level': 1.0}]})
        whole, whole_phase = render_voice(spec, 69, 127, 8000, 0, 2000)
        first, phase = render_voice(spec, 69, 127, 8000, 0, 1150)
        second, split_phase = render_voice(spec, 69, 127, 8000, 1150, 850, phase=phase)
        np.testing.assert_allclose(np.concatenate((first, second)), whole, atol=1e-12, rtol=0)
        self.assertAlmostEqual(split_phase, whole_phase, places=12)

    def test_noninteger_fm_ratio_preserves_phase_across_blocks(self):
        spec = patch('two_op_fm', settings={'modulator_ratio': 1.5, 'modulation_index': .7})
        whole, whole_phase = render_voice(spec, 69, 127, 8000, 0, 2000)
        first, phase = render_voice(spec, 69, 127, 8000, 0, 1150)
        second, split_phase = render_voice(spec, 69, 127, 8000, 1150, 850, phase=phase)
        np.testing.assert_allclose(np.concatenate((first, second)), whole, atol=1e-12, rtol=0)
        self.assertAlmostEqual(split_phase, whole_phase, places=12)

    def test_fm_sidebands_are_bounded_and_finite(self):
        # The renderer documents a bounded sideband strategy; at an extreme index
        # it must still return finite, bounded samples without allocating per-sideband buffers.
        samples, _ = render_voice(
            patch('two_op_fm', settings={'modulator_ratio': 3, 'modulation_index': 20}),
            69, 127, 8000, 0, 2000,
        )
        self.assertEqual(samples.shape, (2000,))
        self.assertTrue(np.isfinite(samples).all())
        self.assertLessEqual(float(np.max(np.abs(samples))), 1.0)

    def test_fm_above_guard_carrier_disables_modulation(self):
        settings = {'modulator_ratio': 1, 'modulation_index': 2}
        modulated, _ = render_voice(
            patch('two_op_fm', settings=settings), 106, 127, 8000, 0, 2000,
        )
        unmodulated, _ = render_voice(
            patch('two_op_fm', settings={**settings, 'modulation_index': 0}),
            106, 127, 8000, 0, 2000,
        )
        np.testing.assert_allclose(modulated, unmodulated, atol=1e-12, rtol=0)

    def test_rejects_invalid_rates_and_excessive_allocations(self):
        spec = patch(settings={'partials': [{'ratio': 1, 'level': 1.0}]})
        for rate in (0, -1, 12345, 44100.5, True):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                render_voice(spec, 69, 100, rate, 0, 10)
        with self.assertRaises(ValueError):
            render_voice(spec, 69, 100, 8000, 0, 10_000_001)

    def test_rejects_negative_or_nonintegral_block_arguments(self):
        spec = patch(settings={'partials': [{'ratio': 1, 'level': 1.0}]})
        for start, count in ((-1, 10), (0, 0), (0, 1.5), (True, 10)):
            with self.subTest(start=start, count=count), self.assertRaises(ValueError):
                render_voice(spec, 69, 100, 8000, start, count)


if __name__ == '__main__':
    unittest.main()

