"""Compose deterministic, in-memory MIDI sequence records without rendering audio.

``compose`` accepts contract tonic and scale names, a quarter-note BPM, bar
count and integer seed. ``meter`` is (numerator, denominator); ``groove`` is
"straight" or "offbeat". The generated notes end at or before the last bar.
"""
from copy import deepcopy
from itertools import product
import math
import random

from midi_contracts import (CONVENTIONS, DENOMINATORS, LIMITS, MAX_EVENTS, SCALES, SEQUENCE,
                            TONICS, bar_starts, key_sharps, scale_pitch_classes,
                            tempo_microseconds, validate_contract)

PPQN = 480


def _voicing(classes, degree, previous):
    """Choose a close three-note inversion of a scale-stacked chord."""
    tones = [classes[(degree + offset) % len(classes)] for offset in (0, 2, 4)]
    choices = [[pitch for pitch in range(48, 77) if pitch % 12 == tone] for tone in tones]
    candidates = {tuple(sorted(pitches)) for pitches in product(*choices)}
    return min(candidates, key=lambda chord: (sum(abs(a - b) for a, b in zip(chord, previous)), chord))


def compose(tonic, mode, bpm, bars, seed, *, meter=(4, 4), groove='straight'):
    """Return a validated four-track midi-sequence-spec. Raises ValueError for bad inputs."""
    if tonic not in TONICS or not isinstance(mode, str) or mode not in SCALES or abs(key_sharps(tonic, mode)) > 7:
        raise ValueError('Unsupported tonic or mode, or key signature outside seven sharps/flats')
    if type(bpm) not in (int, float) or not 4 <= bpm <= 1000 or not math.isfinite(bpm):
        raise ValueError('BPM must be between 4 and 1000')
    if type(bars) is not int or bars < 1 or type(seed) is not int:
        raise ValueError('Bars must be a positive integer and seed an integer')
    if (not isinstance(meter, (tuple, list)) or len(meter) != 2 or
            type(meter[0]) is not int or type(meter[1]) is not int or
            not 1 <= meter[0] <= 64 or meter[1] not in DENOMINATORS):
        raise ValueError('Invalid time signature')
    if groove not in ('straight', 'offbeat'):
        raise ValueError('Unknown groove')
    numerator, denominator = meter
    beat = 4 * PPQN // denominator
    length = bars * numerator * beat
    # Bound work before allocating notes, including all metadata events.
    if (length > LIMITS['length_ticks'] or
            length * tempo_microseconds(bpm) > LIMITS['seconds'] * PPQN * 1_000_000 or
            3 + bars * (4 + (3 if groove == 'offbeat' else 4) * numerator) > MAX_EVENTS):
        raise ValueError('Score exceeds contract limits')

    tracks = [dict(id=name, name=name, notes=[], controls=[], programs=[])
              for name in ('chords', 'bass', 'arpeggio', 'drums')]
    score = dict(schema_version=1, kind=SEQUENCE, id='seeded-score', version='1.0.0',
                 conventions=deepcopy(CONVENTIONS[SEQUENCE]), ppqn=PPQN, length_ticks=length,
                 tempo_events=[dict(tick=0, bpm=bpm)],
                 time_signatures=[dict(tick=0, numerator=numerator, denominator=denominator)],
                 keys=[dict(tick=0, tonic=tonic, scale=mode)], tracks=tracks, beat_grid=None)
    classes = scale_pitch_classes(tonic, mode)
    rng = random.Random(seed)
    previous = (55, 60, 64)

    def add(track, tick, duration, channel, pitch, velocity):
        tracks[track]['notes'].append(dict(tick=tick, duration_ticks=duration, channel=channel,
                                           pitch=pitch, velocity=velocity))

    boundaries = [*bar_starts(score), length]
    for start, end in zip(boundaries, boundaries[1:]):
        degree = rng.randrange(len(classes))
        chord = _voicing(classes, degree, previous)
        previous = chord
        for pitch in chord:
            add(0, start, end - start, 0, pitch, 75)
        bass = next(p for p in range(36, 48) if p % 12 == classes[degree])
        add(1, start, end - start, 1, bass, 90)
        for i in range(numerator * 2):
            tick = start + i * (beat // 2)
            if groove == 'offbeat' and i % 2 == 0:
                continue
            pitch = chord[(i + rng.randrange(3)) % 3] + 12
            add(2, tick, beat // 2, 2, pitch, 82 if i % 2 == 0 else 68)
        for i in range(numerator):
            tick = start + i * beat
            add(3, tick, beat // 2, 9, 36 if i % 2 == 0 else 38, 95)
            hat_tick = tick if groove == 'straight' else tick + beat // 2
            add(3, hat_tick, beat // 2, 9, 42, 60)
    for track in tracks:
        track['notes'].sort(key=lambda note: (note['tick'], note['channel'], note['pitch']))
    return validate_contract(score)
