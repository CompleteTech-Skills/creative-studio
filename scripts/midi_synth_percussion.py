"""Small deterministic voices for MIDI strings and drum kits.

The classes here render one voice at a time. Call ``render`` repeatedly to
continue a voice; the same sequence of calls produces the same samples.
"""
from __future__ import annotations

import math
import random

from midi_contracts import (envelope_gain, fall, note_frequency_hz, sample_count,
                            velocity_gain)

MAX_DELAY_SAMPLES = 1_000_000
MAX_RENDER_SAMPLES = 10_000_000


def _bounded_count(count):
    if type(count) is not int or not 0 <= count <= MAX_RENDER_SAMPLES:
        raise ValueError('sample count is outside the render limit')
    return count


def _string_excitation(size, seed):
    """Shape one period of seeded noise around its fundamental."""
    rng = random.Random(seed)
    noise = [rng.uniform(-1.0, 1.0) for _ in range(size)]
    mean = sum(noise) / size
    cycle = [math.cos(math.tau * i / size) for i in range(size)]
    # Each non-DC Fourier bin of the noise has magnitude at most size.
    # A cosine of amplitude 2 adds at least that much to bin 1. Choose
    # its sign to reinforce the noise already there, avoiding cancellation.
    projection = sum(x * c for x, c in zip(noise, cycle))
    amplitude = math.copysign(2.0, projection)
    # Both terms are bounded by 2. A fixed scale caps the peak at .5
    # and preserves seed variation even in two-sample loops.
    return [(x - mean + amplitude * c) / 8 for x, c in zip(noise, cycle)]


class PluckedString:
    """A Karplus-Strong string with patch envelope, velocity and ring decay.

    ``ring_s`` controls natural decay. The patch envelope holds for ``held_s``,
    defaulting to ``ring_s``, and then releases. The string decay and patch
    envelope multiply before velocity is applied.
    """

    def __init__(self, patch, pitch, sample_rate, seed=0, velocity=127, held_s=None):
        settings = patch['karplus_strong']
        frequency = note_frequency_hz(pitch, patch['a4_hz'])
        brightness = settings['brightness']
        omega = 2 * math.pi * frequency / sample_rate
        period = sample_rate / frequency
        if not math.isfinite(period) or period < 2 or period > MAX_DELAY_SAMPLES:
            raise ValueError('string delay is outside the supported range')
        # The loop filter contributes phase as well as attenuation. Include its
        # phase when tuning the allpass so the complete loop is one period.
        d = (1 - brightness) / 2
        filter_phase = math.atan2(-d * math.sin(omega),
                                  (1 - d) + d * math.cos(omega))
        whole = math.floor(period + filter_phase / omega)
        phase = 2 * math.pi - whole * omega + filter_phase
        self._allpass = math.sin((omega - phase) / 2) / math.sin((omega + phase) / 2)
        self._delay = whole
        self._filter_new = 1 - d
        self._filter_previous = d
        self._loop_gain = 10 ** (-3 * period / (sample_rate * settings['ring_s']))
        self._previous_input = 0.0
        self._previous_output = 0.0
        self._buffer = _string_excitation(max(2, whole), seed)
        if whole == 1:
            # Store the other half of the zero-mean pair in the allpass.
            # Its initial input contributes 1 / (1 + a) at DC.
            self._previous_input = (1 + self._allpass) * self._buffer.pop()
        self._position = 0
        self._held_s = settings['ring_s'] if held_s is None else held_s
        self._sample_rate = sample_rate
        self._envelope = patch['envelope']
        self._velocity_gain = velocity_gain(velocity, patch['velocity_sensitivity'])
        self._age = 0

    def render(self, count):
        """Return the next ``count`` samples, retaining state for the next block."""
        count = _bounded_count(count)
        result = []
        size = len(self._buffer)
        for _ in range(count):
            delayed = self._buffer[self._position]
            next_value = (self._allpass * delayed + self._previous_input -
                          self._allpass * self._previous_output)
            filtered = (self._filter_new * next_value +
                        self._filter_previous * self._previous_output)
            self._previous_input = delayed
            self._previous_output = next_value
            self._buffer[self._position] = filtered * self._loop_gain
            self._position = (self._position + 1) % size
            patch_envelope = envelope_gain(self._envelope, self._held_s,
                                           self._age / self._sample_rate)
            result.append(next_value * patch_envelope * self._velocity_gain)
            self._age += 1
        return result


class DrumVoice:
    """A pitched falling drum tone plus deterministic decaying noise."""

    def __init__(self, drum, sample_rate, seed=0):
        self._drum = drum
        self._rate = sample_rate
        self._length = sample_count(drum['decay_s'], sample_rate)
        self._gain = 10 ** (drum['gain_db'] / 20)
        self._random = random.Random(seed)
        self._age = 0
        self._phase = 0.0

    def render(self, count):
        """Return the next block; output ends at the drum decay, regardless of note length."""
        count = _bounded_count(count)
        output = []
        for _ in range(count):
            if self._age >= self._length:
                output.append(0.0)
                continue
            t = self._age / self._rate
            decay = fall(self._age / max(1, self._length))
            tone_value = 0.0
            tone = self._drum['tone']
            if tone is not None:
                sweep = fall(t / tone['sweep_s'])
                hz = tone['end_hz'] + (tone['start_hz'] - tone['end_hz']) * sweep
                self._phase += 2 * math.pi * hz / self._rate
                tone_value = math.sin(self._phase)
            noise_level = .8 if self._drum['sound'] == 'hihat' else .35
            noise = self._random.uniform(-1.0, 1.0) * noise_level
            scale = 1.0 if tone is None else 1.0 / (1.0 + noise_level)
            value = (noise + tone_value) * scale * decay * self._gain
            output.append(value)
            self._age += 1
        return output


def resolve_drum(kit, pitch):
    """Resolve an exact MIDI pitch assignment or raise ``ValueError``."""
    for drum in kit['drums']:
        if drum['pitch'] == pitch:
            return drum
    raise ValueError(f'no drum is assigned to pitch {pitch}')


def render_pluck(patch, pitch, sample_rate, samples, seed=0, velocity=127):
    """Render a plucked string with envelope and velocity for the requested samples."""
    return PluckedString(patch, pitch, sample_rate, seed, velocity).render(samples)


def render_drum(patch, pitch, sample_rate, samples, seed=0, velocity=127):
    """Render a kit assignment; ``samples`` does not change its decay envelope."""
    drum = resolve_drum(patch['drum_kit'], pitch)
    wave = DrumVoice(drum, sample_rate, seed).render(samples)
    gain = velocity_gain(velocity, patch['velocity_sensitivity'])
    return [value * gain for value in wave]

