"""Bounded, in-memory additive and two-operator FM MIDI voice rendering.

This module renders one note at a time and has no playback, file, or sound-bank
dependencies. ``start_sample`` and ``note_off_sample`` are relative to note-on.
The returned phase can be passed into the next block to preserve oscillator
continuity.
"""
from __future__ import annotations

import math

import numpy as np

from midi_contracts import SAMPLE_RATES, envelope_gain, note_frequency_hz, velocity_gain

MAX_BLOCK_SAMPLES = 10_000_000


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer of at least {minimum}')


def _finite(value, name, minimum, maximum):
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'{name} is outside its supported range')


def _envelope(patch):
    envelope = patch.get('envelope')
    if not isinstance(envelope, dict):
        raise ValueError('patch requires an ADSR envelope')
    for name, low, high in (('attack_s', .001, 4), ('decay_s', .001, 20),
                            ('sustain_level', 0, 1), ('release_s', .001, 10)):
        _finite(envelope.get(name), name, low, high)
    return envelope


def render_voice(patch, pitch, velocity, sample_rate, start_sample, count, *,
                 note_off_sample=None, phase=0.0):
    """Render a mono float64 block and return ``(samples, next_phase)``.

    ``start_sample`` counts from note-on. ``note_off_sample`` is the sample at
    which release begins, also relative to note-on. When splitting a note into
    blocks, pass the returned phase to the next call and advance start_sample
    by count. A block is limited to ten million samples before allocation.

    FM uses a bounded modulation strategy: its index is capped so the modulation
    contribution (index times modulator frequency) fits below a carrier ceiling
    of 45% of the sample rate. This intentionally softens extreme patches and
    leaves a guard band for sidebands. If the carrier itself is above that
    ceiling, the modulation index is zero and the output is an unmodulated
    carrier; the carrier frequency is not clamped.
    """
    if not isinstance(patch, dict) or patch.get('engine') not in ('additive', 'two_op_fm'):
        raise ValueError('patch engine must be additive or two_op_fm')
    _integer(pitch, 'pitch', 0)
    if pitch > 127:
        raise ValueError('pitch must not exceed 127')
    _integer(velocity, 'velocity', 1)
    if velocity > 127:
        raise ValueError('velocity must not exceed 127')
    _integer(sample_rate, 'sample_rate', 1)
    if sample_rate not in SAMPLE_RATES:
        raise ValueError('sample_rate is not supported by the MIDI contract')
    _integer(start_sample, 'start_sample', 0)
    _integer(count, 'count', 1)
    if count > MAX_BLOCK_SAMPLES:
        raise ValueError('block exceeds the voice allocation limit')
    if note_off_sample is not None:
        _integer(note_off_sample, 'note_off_sample', 0)
    _finite(phase, 'phase', -1e100, 1e100)
    tuning = patch.get('a4_hz', 440.0)
    _finite(tuning, 'a4_hz', 380, 480)
    sensitivity = patch.get('velocity_sensitivity', 0)
    _finite(sensitivity, 'velocity_sensitivity', 0, 1)
    adsr = _envelope(patch)

    time = (start_sample + np.arange(count, dtype=np.float64)) / sample_rate
    if note_off_sample is None:
        amp = np.fromiter((envelope_gain(adsr, math.inf, float(t)) for t in time),
                          dtype=np.float64, count=count)
    else:
        held = note_off_sample / sample_rate
        amp = np.fromiter((envelope_gain(adsr, held, float(t)) for t in time),
                          dtype=np.float64, count=count)
        # Decide the release endpoint in integer sample space. Float seconds can
        # round an exact endpoint just below 1 and leave a tiny residual.
        release_end = note_off_sample + math.ceil(adsr['release_s'] * sample_rate)
        amp[start_sample + np.arange(count, dtype=np.int64) >= release_end] = 0.0
    amp *= velocity_gain(velocity, sensitivity)

    fundamental = note_frequency_hz(pitch, tuning)
    base_phase = phase + (2 * math.pi * fundamental / sample_rate) * np.arange(count, dtype=np.float64)
    engine = patch['engine']
    if engine == 'additive':
        settings = patch.get('additive')
        partials = settings.get('partials') if isinstance(settings, dict) else None
        if not isinstance(partials, list) or not partials:
            raise ValueError('additive patch requires partials')
        wave = np.zeros(count, dtype=np.float64)
        total = 0.0
        for item in partials:
            if not isinstance(item, dict):
                raise ValueError('invalid additive partial')
            ratio, level = item.get('ratio'), item.get('level')
            _finite(ratio, 'partial ratio', .125, 64)
            _finite(level, 'partial level', 0, 1)
            if level == 0 or fundamental * ratio >= sample_rate / 2:
                continue
            wave += level * np.sin(base_phase * ratio)
            total += level
        if total:
            wave /= total
    else:
        settings = patch.get('two_op_fm')
        if not isinstance(settings, dict):
            raise ValueError('FM patch requires two_op_fm settings')
        ratio, index = settings.get('modulator_ratio'), settings.get('modulation_index')
        _finite(ratio, 'modulator_ratio', .125, 32)
        _finite(index, 'modulation_index', 0, 20)
        modulator_hz = fundamental * ratio
        allowed = max(0.0, (.45 * sample_rate - fundamental) / modulator_hz) if modulator_hz else 0.0
        bounded_index = min(index, allowed)
        wave = np.sin(base_phase + bounded_index * np.sin(base_phase * ratio))

    result = amp * wave
    next_phase = phase + (2 * math.pi * fundamental / sample_rate) * count
    return result, next_phase
