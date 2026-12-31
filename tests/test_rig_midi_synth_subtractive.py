"""Focused numerical tests for the subtractive MIDI voice."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_synth_subtractive as synth


def patch(*, waveform='saw', cutoff=18000, q=0.7071, a4=440, sensitivity=0,
          attack=0.01, decay=0.1, sustain=1, release=0.2, engine='subtractive_svf'):
    return dict(
        schema_version=1, kind='synth-patch-spec', id='voice-test', version='1.0.0',
        conventions={}, engine=engine, max_voices=1, velocity_sensitivity=sensitivity,
        a4_hz=a4, envelope=dict(attack_s=attack, decay_s=decay,
                                sustain_level=sustain, release_s=release),
        filter=dict(cutoff_hz=cutoff, resonance_q=q),
        additive=None, two_op_fm=None,
        subtractive_svf=dict(waveform=waveform), karplus_strong=None, drum_kit=None)


class SubtractiveVoiceTest(unittest.TestCase):
    def render(self, p=None, pitch=69, velocity=127, frames=48000, sample_rate=48000):
        voice = synth.SubtractiveVoice(p or patch(), pitch, velocity, sample_rate)
        return voice.render(frames)

    def test_tuning_and_pitch(self):
        samples = self.render(p=patch(a4=442), frames=44100, sample_rate=44100)
        spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
        frequency = np.fft.rfftfreq(len(samples), 1 / 44100)[np.argmax(spectrum[1:]) + 1]
        self.assertAlmostEqual(frequency, 442, delta=1.5)

    def test_saw_starts_at_zero_and_rises(self):
        values = synth.oscillator(np.array([0.0, 0.1, 0.2]), 100, 48000, 'saw')
        self.assertAlmostEqual(values[0], 0.0, delta=1e-12)
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])

    def test_polyblep_reduces_folded_harmonics_against_naive_saw(self):
        # At this pitch, the ideal saw's harmonics above Nyquist fold into
        # audible bins. Keep cutoff high so the oscillator difference remains visible.
        sample_rate, pitch, frames = 48000, 6900, 48000
        phase = (np.arange(frames) * pitch / sample_rate) % 1
        corrected = synth.oscillator(phase, pitch, sample_rate, 'saw')
        naive = 2 * phase - 1
        spectrum_corrected = np.abs(np.fft.rfft(corrected * np.hanning(frames)))
        spectrum_naive = np.abs(np.fft.rfft(naive * np.hanning(frames)))
        # Energy in the high band is dominated by folded partials; allow the
        # stable filter to shape both signals in the same direction.
        high = np.fft.rfftfreq(frames, 1 / sample_rate) > 12000
        self.assertLess(np.sum(spectrum_corrected[high] ** 2),
                        np.sum(spectrum_naive[high] ** 2) * 0.95)

    def test_lowpass_attenuates_tone_above_cutoff(self):
        frames = 48000
        low = self.render(p=patch(cutoff=600), pitch=69, frames=frames)
        high = self.render(p=patch(cutoff=600), pitch=93, frames=frames)
        low_rms = np.sqrt(np.mean(low[12000:] ** 2))
        high_rms = np.sqrt(np.mean(high[12000:] ** 2))
        self.assertLess(high_rms, low_rms * 0.2)

    def test_extreme_allowed_frequencies_remain_finite(self):
        for sample_rate, cutoff, pitch in ((8000, 20, 0), (8000, 3900, 127),
                                            (192000, 20000, 127)):
            with self.subTest(sample_rate=sample_rate, cutoff=cutoff, pitch=pitch):
                data = self.render(p=patch(cutoff=cutoff, q=20), pitch=pitch,
                                   frames=4096, sample_rate=sample_rate)
                self.assertTrue(np.all(np.isfinite(data)))

    def test_filter_and_oscillator_state_continue_across_blocks(self):
        p = patch(waveform='square', cutoff=3100, q=2)
        whole = synth.SubtractiveVoice(p, 62, 110, 48000).render(4096)
        split_voice = synth.SubtractiveVoice(p, 62, 110, 48000)
        split = np.concatenate((split_voice.render(777), split_voice.render(3319)))
        np.testing.assert_allclose(split, whole, rtol=0, atol=1e-12)

    def test_velocity_and_envelope_conventions(self):
        # A sensitivity of one gives 0.25 amplitude at velocity 63.5; choose
        # 64 to exercise the documented square curve within one-sample rounding.
        quiet = patch(sensitivity=1, attack=0.001, sustain=1)
        loud = patch(sensitivity=0, attack=0.001, sustain=1)
        a = self.render(p=quiet, velocity=64, frames=12000)
        b = self.render(p=loud, velocity=127, frames=12000)
        ratio = np.sqrt(np.mean(a[6000:] ** 2) / np.mean(b[6000:] ** 2))
        self.assertAlmostEqual(ratio, (64 / 127) ** 2, delta=0.015)

        ramp = self.render(p=patch(attack=0.05, sustain=1), frames=4800)
        self.assertLess(np.sqrt(np.mean(ramp[:400] ** 2)),
                        np.sqrt(np.mean(ramp[-400:] ** 2)))

    def test_invalid_patch_combinations_are_rejected(self):
        invalid = []
        other_engine = patch(engine='additive')
        invalid.append(other_engine)
        wrong_filter = patch()
        wrong_filter['filter'] = None
        invalid.append(wrong_filter)
        wrong_settings = patch()
        wrong_settings['additive'] = dict(partials=[])
        invalid.append(wrong_settings)
        bad_wave = patch()
        bad_wave['subtractive_svf']['waveform'] = 'triangle'
        invalid.append(bad_wave)
        bad_envelope = patch()
        bad_envelope['envelope']['attack_s'] = 0
        invalid.append(bad_envelope)
        for item in invalid:
            with self.subTest(patch=item), self.assertRaises(ValueError):
                synth.SubtractiveVoice(item, 69, 100, 48000)
        with self.assertRaises(ValueError):
            synth.SubtractiveVoice(patch(), 69, 100, 12345)


if __name__ == '__main__':
    unittest.main()
