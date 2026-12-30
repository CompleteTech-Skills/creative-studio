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


class PluckedString:
    """A Karplus-Strong string with patch envelope, velocity and ring decay.

    ``ring_s`` is both the natural string decay time and the held duration for
    the patch envelope; the envelope's release then follows it. The string
    ring decay and patch envelope multiply before velocity is applied.
    """

    def __init__(self, patch, pitch, sample_rate, seed=0, velocity=127):
        settings = patch['karplus_strong']
        frequency = note_frequency_hz(pitch, patch['a4_hz'])
        brightness = settings['brightness']
        older_weight = .5 - .5 * brightness
        omega = 2 * math.pi * frequency / sample_rate
        phase_lag = math.atan2(older_weight * math.sin(omega),
                               (1 - older_weight) + older_weight * math.cos(omega))
        period = sample_rate / frequency

        # Linear interpolation has its own phase lag, which depends on the
        # fractional delay. Solve for a delay that includes both loop stages.
        def loop_phase_lag(delay):
            whole = math.floor(delay)
            fraction = delay - whole
            tap_real = (1 - fraction) + fraction * math.cos(omega)
            tap_imag = -fraction * math.sin(omega)
            interpolation_lag = omega * whole - math.atan2(tap_imag, tap_real)
            return interpolation_lag + phase_lag

        low, high = max(0.0, period - 2), period
        for _ in range(60):
            middle = (low + high) / 2
            if loop_phase_lag(middle) < 2 * math.pi:
                low = middle
            else:
                high = middle
        delay = (low + high) / 2
        if not math.isfinite(delay) or delay < 2 or delay > MAX_DELAY_SAMPLES:
            raise ValueError('string delay is outside the supported range')
        self._delay = delay
        rng = random.Random(seed)
        self._buffer = [rng.uniform(-1.0, 1.0) for _ in range(math.ceil(delay) + 1)]
        mean = sum(self._buffer) / len(self._buffer)
        self._buffer = [value - mean for value in self._buffer]
        peak = max(abs(value) for value in self._buffer)
        self._buffer = [value / peak for value in self._buffer]
        self._position = 0
        self._ring_samples = sample_count(settings['ring_s'], sample_rate)
        self._ring_s = settings['ring_s']
        self._sample_rate = sample_rate
        self._envelope = patch['envelope']
        self._velocity_gain = velocity_gain(velocity, patch['velocity_sensitivity'])
        self._brightness = brightness
        self._age = 0

    def render(self, count):
        """Return the next ``count`` samples, retaining state for the next block."""
        count = _bounded_count(count)
        result = []
        size = len(self._buffer)
        for _ in range(count):
            # Linear interpolation realizes the fractional-period tap.
            tap = (self._position - self._delay) % size
            left = math.floor(tap)
            fraction = tap - left
            a = self._buffer[left]
            b = self._buffer[(left + 1) % size]
            delayed = a + (b - a) * fraction
            older_tap = (self._position - self._delay - 1) % size
            older_left = math.floor(older_tap)
            older_fraction = older_tap - older_left
            older_a = self._buffer[older_left]
            older_b = self._buffer[(older_left + 1) % size]
            older = older_a + (older_b - older_a) * older_fraction
            next_value = (.5 + .5 * self._brightness) * delayed + (.5 - .5 * self._brightness) * older
            self._buffer[self._position] = next_value
            self._position = (self._position + 1) % size
            envelope = 10 ** (-3 * self._age / max(1, self._ring_samples))
            patch_envelope = envelope_gain(self._envelope, self._ring_s,
                                           self._age / self._sample_rate)
            result.append(next_value * envelope * patch_envelope * self._velocity_gain)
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

