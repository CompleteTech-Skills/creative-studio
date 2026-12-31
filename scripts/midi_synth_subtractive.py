"""Bounded NumPy voice for the ``subtractive_svf`` MIDI patch engine."""
import math

import numpy as np

from midi_contracts import SAMPLE_RATES, envelope_gain, note_frequency_hz, velocity_gain


def polyblep(phase, increment):
    """Return the PolyBLEP correction at a unit-phase discontinuity."""
    phase = np.asarray(phase, dtype=np.float64)
    out = np.zeros_like(phase)
    left = phase < increment
    if increment > 0:
        x = phase[left] / increment
        out[left] = 2 * x - x * x - 1
        right = phase > 1 - increment
        x = (phase[right] - 1) / increment
        out[right] = x * x + 2 * x + 1
    return out


def oscillator(phase, frequency, sample_rate, waveform):
    """Evaluate a band-limited, unit-amplitude saw or square at given phases."""
    inc = min(float(frequency) / sample_rate, .499999)
    phase = np.asarray(phase, dtype=np.float64)
    if waveform == 'saw':
        # Start at the zero crossing and rise before the wrap discontinuity.
        ramp_phase = (phase + .5) % 1.
        return 2 * ramp_phase - 1 - polyblep(ramp_phase, inc)
    if waveform == 'square':
        return np.where(phase < .5, 1., -1.) + polyblep(phase, inc) - polyblep((phase + .5) % 1., inc)
    raise ValueError('subtractive_svf waveform must be saw or square')


class SubtractiveVoice:
    """One stateful oscillator/filter voice; calls to render preserve both states."""

    def __init__(self, patch, pitch, velocity, sample_rate, held_s=None):
        if not isinstance(patch, dict) or patch.get('engine') != 'subtractive_svf':
            raise ValueError('patch engine must be subtractive_svf')
        if any(patch.get(name) is not None for name in ('additive', 'two_op_fm', 'karplus_strong', 'drum_kit')):
            raise ValueError('subtractive_svf patch cannot contain another engine settings')
        sub = patch.get('subtractive_svf')
        filt = patch.get('filter')
        env = patch.get('envelope')
        if not isinstance(sub, dict) or sub.get('waveform') not in ('saw', 'square'):
            raise ValueError('invalid subtractive_svf settings')
        if not isinstance(filt, dict):
            raise ValueError('invalid subtractive_svf filter settings')
        cutoff, resonance = filt.get('cutoff_hz'), filt.get('resonance_q')
        if (type(cutoff) not in (int, float) or not math.isfinite(cutoff) or
                type(resonance) not in (int, float) or not math.isfinite(resonance) or
                not 20 <= cutoff <= 20000 or not .5 <= resonance <= 20):
            raise ValueError('invalid subtractive_svf filter settings')
        if (not isinstance(env, dict) or
                any(type(env.get(key)) not in (int, float) or not math.isfinite(env[key])
                    for key in ('attack_s', 'decay_s', 'sustain_level', 'release_s')) or
                not .001 <= env['attack_s'] <= 4 or not .001 <= env['decay_s'] <= 20 or
                not 0 <= env['sustain_level'] <= 1 or not .001 <= env['release_s'] <= 10):
            raise ValueError('subtractive_svf patch requires an envelope')
        if type(sample_rate) is not int or sample_rate not in SAMPLE_RATES:
            raise ValueError('sample_rate is outside MIDI arrangement limits')
        if type(pitch) is not int or not 0 <= pitch <= 127 or type(velocity) is not int or not 1 <= velocity <= 127:
            raise ValueError('pitch and velocity are outside MIDI limits')
        if held_s is not None and (not isinstance(held_s, (int, float)) or not math.isfinite(held_s) or held_s < 0):
            raise ValueError('held_s must be finite and nonnegative')
        sensitivity = patch.get('velocity_sensitivity')
        a4 = patch.get('a4_hz')
        if (type(sensitivity) not in (int, float) or not math.isfinite(sensitivity) or
                not 0 <= sensitivity <= 1 or type(a4) not in (int, float) or
                not math.isfinite(a4) or not 380 <= a4 <= 480):
            raise ValueError('invalid tuning or velocity sensitivity')
        self.patch = patch
        self.sample_rate = sample_rate
        self.frequency = note_frequency_hz(pitch, a4)
        self.phase = 0.0
        self.ic1 = 0.0
        self.ic2 = 0.0
        self.elapsed = 0
        self.held_s = held_s
        self.level = velocity_gain(velocity, sensitivity)
        self.waveform = sub['waveform']

    def render(self, frames):
        """Render ``frames`` samples and advance oscillator, filter, and envelope state."""
        if type(frames) is not int or frames < 0 or frames > 10_000_000:
            raise ValueError('frames must be an integer from 0 to 10000000')
        if frames == 0:
            return np.empty(0, dtype=np.float64)
        sr = self.sample_rate
        freq = min(self.frequency, .499999 * sr)
        inc = freq / sr
        phases = (self.phase + inc * np.arange(frames, dtype=np.float64)) % 1.
        x = oscillator(phases, freq, sr, self.waveform)
        self.phase = (self.phase + inc * frames) % 1.

        # Trapezoidal-integrator topology-preserving SVF, with bounded tuning
        # and damping. Its low-pass output has 12 dB/octave asymptotically.
        cutoff = min(self.patch['filter']['cutoff_hz'], .499 * sr)
        g = math.tan(math.pi * cutoff / sr)
        k = 1. / self.patch['filter']['resonance_q']
        a1 = 1. / (1. + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        out = np.empty(frames, dtype=np.float64)
        ic1eq, ic2eq = self.ic1, self.ic2
        for i, sample in enumerate(x):
            v3 = sample - ic2eq
            v1 = a1 * ic1eq + a2 * v3
            v2 = ic2eq + a2 * ic1eq + a3 * v3
            ic1eq = 2 * v1 - ic1eq
            ic2eq = 2 * v2 - ic2eq
            out[i] = v2
        self.ic1, self.ic2 = ic1eq, ic2eq
        t = (self.elapsed + np.arange(frames, dtype=np.float64)) / sr
        if self.held_s is None:
            gains = np.fromiter((envelope_gain(self.patch['envelope'], float('inf'), ti) for ti in t),
                                dtype=np.float64, count=frames)
        else:
            gains = np.fromiter((envelope_gain(self.patch['envelope'], self.held_s, ti) for ti in t),
                                dtype=np.float64, count=frames)
        self.elapsed += frames
        return out * gains * self.level
