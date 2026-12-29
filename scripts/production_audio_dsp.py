#!/usr/bin/env python3
"""Measure 16-bit PCM loudness and, on request, normalize and limit a mix.

For normalized floating-point samples, measure(samples, sample_rate) and
process() use ungated whole-program loudness and sample peaks. PCM signals
and WAV files use gated loudness and 4x oversampling for true peaks.

Standard library only, so the ordinary 2D environment is enough. Only WAV
validation runs in a production render unless mastering is requested. Levels are
measurements of samples, never a claim that anyone listened to the result.
"""
from __future__ import annotations

import argparse
from array import array
from contextlib import ExitStack, contextmanager, suppress
from functools import wraps
import io
import json
import math
from operator import mul
import os
from pathlib import Path
import struct
import sys
import tempfile
import wave

if __package__:
    from .rig_errors import RigError, is_local_filename, open_local_file, require, sha256
else:
    from rig_errors import RigError, is_local_filename, open_local_file, require, sha256

VERSION = '1.0.0'
FULL_SCALE = 32768
# The same WAV bounds as production_render, which cannot be imported without Pillow.
MAX_BYTES = 512 * 1024 * 1024
MIN_RATE, MAX_RATE = 8000, 192000
MAX_DURATION_SECONDS = 60 * 60

TARGET_RANGE = (-40.0, -5.0)
CEILING_RANGE = (-20.0, 0.0)
DEFAULT_CEILING_DBFS = -1.0
# Raising quieter material further would mostly raise its 16-bit rounding noise.
MAX_GAIN_DB = 40.0
TOLERANCE_LU = 1.0
AIM_LU = 0.1
MAX_PASSES = 12

KNEE_DB = 3.0
ATTACK_BLOCKS = 10       # 5 ms at about 2,000 control blocks per second
RELEASE_SHIFT = 6        # exponential release over 2**6 blocks, about 32 ms
UNITY = 1 << 30          # limiter gains are integers, so smoothing cannot drift

HALF_TAPS = 12


def _need(condition, code, message, **details):
    require(condition, code, message, stage='production-audio', **details)


def _decibels(ratio):
    return 20 * math.log10(ratio) if ratio > 0 else None


def _rounded(value):
    return None if value is None else round(value, 3) + 0.0


def _check_duration(count, rate):
    _need(count <= rate * MAX_DURATION_SECONDS, 'AUDIO_LIMIT',
          f'Audio exceeds the {MAX_DURATION_SECONDS}-second DSP limit; split it into shorter files or renders.',
          expected=rate * MAX_DURATION_SECONDS, observed=count)


def check_mastering_work(count, rate, *, available_bytes=None):
    """Check the shared duration bound and the render workspace when supplied."""
    _check_duration(count, rate)
    if available_bytes is None:
        return
    blocks = -(-count // _control_block_size(rate))
    # Allow for input and written peaks, temporary sample maxima, two envelopes,
    # and array growth. The loudness gate stores one entry per 100 ms hop.
    work = 2 * 1024 * 1024 + 56 * blocks + 144 * (10 * count // rate)
    if 0 < 5 * count < 2 * rate:
        # Short clips can expand to just over four seconds of 32-bit stereo.
        work += 16 * (4 * rate + count)
    _need(work <= available_bytes, 'AUDIO_LIMIT',
          'Mastering work exceeds the render max_work_bytes budget; split the render or omit mastering.',
          expected=available_bytes, observed=work)


def _interpolators():
    """Hann-windowed sinc taps for the three points between neighbouring samples."""
    result = []
    for phase in (.25, .5, .75):
        offsets = [index - phase for index in range(1 - HALF_TAPS, HALF_TAPS + 1)]
        taps = [math.sin(math.pi * x) / (math.pi * x) * (.5 + .5 * math.cos(math.pi * x / HALF_TAPS))
                for x in offsets]
        total = math.fsum(taps)
        result.append([tap / total for tap in taps])
    return result


INTERPOLATORS = _interpolators()
# No interpolated value can exceed the neighbouring sample peak by more than this.
OVERSHOOT = max(math.fsum(map(abs, taps)) for taps in INTERPOLATORS)


def k_weighting(rate):
    """ITU-R BS.1770 shelf and high-pass sections, redesigned for this rate."""
    k = math.tan(math.pi * 1681.974450955533 / rate)
    q, high = 0.7071752369554196, 10 ** (3.999843853973347 / 20)
    band = high ** 0.4996667741545416
    scale = 1 + k / q + k * k
    shelf = ((high + band * k / q + k * k) / scale, 2 * (k * k - high) / scale,
             (high - band * k / q + k * k) / scale, 2 * (k * k - 1) / scale, (1 - k / q + k * k) / scale)
    k = math.tan(math.pi * 38.13547087602444 / rate)
    q = 0.5003270373238773
    scale = 1 + k / q + k * k
    return shelf, (2 * (k * k - 1) / scale, (1 - k / q + k * k) / scale)


class Signal:
    """Random access to interleaved integer PCM, with silence outside its range."""

    def __init__(self, fetch, typecode, channels, rate, count):
        self.fetch, self.typecode = fetch, typecode
        self.channels, self.rate, self.count = channels, rate, count

    def read(self, first, length):
        start, stop = max(0, first), min(first + length, self.count)
        size = array(self.typecode).itemsize * self.channels
        if start >= stop:
            return array(self.typecode, bytes(size * length))
        payload = self.fetch(start, stop - start)
        _need(len(payload) == (stop - start) * size, 'AUDIO_TRUNCATED',
              'The audio ends before its declared sample count.')
        values = array(self.typecode, payload)
        if stop - start != length:
            values = (array(self.typecode, bytes(size * (start - first))) + values
                      + array(self.typecode, bytes(size * (first + length - stop))))
        return values


def raw_signal(stream, typecode, channels, rate, count):
    """Read native-endian samples from a seekable binary file."""
    size = array(typecode).itemsize * channels

    def fetch(first, length):
        stream.seek(first * size)
        return stream.read(length * size)
    return Signal(fetch, typecode, channels, rate, count)


def _wave_signal(source):
    def fetch(first, length):
        source.setpos(first)
        return source.readframes(length)
    return Signal(fetch, 'h', source.getnchannels(), source.getframerate(), source.getnframes())


def _loudness(signal):
    """Integrated loudness over the gated 400 ms blocks of ITU-R BS.1770-4.

    The gate needs one whole block, so a shorter clip is measured as if it
    repeated for four seconds. Returns None when every block is below -70 LUFS.
    """
    rate, channels, count = signal.rate, signal.channels, signal.count
    if not count:
        return None
    if count * 5 < rate * 2:
        repeats = -(-4 * rate // count)
        whole = io.BytesIO(signal.read(0, count).tobytes() * repeats)
        count *= repeats
        signal = raw_signal(whole, signal.typecode, channels, rate, count)
    (b0, b1, b2, a1, a2), (c1, c2) = k_weighting(rate)
    states = [(0.0, 0.0, 0.0, 0.0)] * channels
    energies, lengths, start, hop = [], [], 0, 1
    while (stop := (hop * rate + 5) // 10) <= count:
        values, energy = signal.read(start, stop - start), 0.0
        for channel in range(channels):
            s1, s2, t1, t2 = states[channel]
            for x in values[channel::channels]:
                y = b0 * x + s1
                s1 = b1 * x - a1 * y + s2
                s2 = b2 * x - a2 * y
                z = y + t1
                t1 = t2 - 2 * y - c1 * z
                t2 = y - c2 * z
                energy += z * z
            states[channel] = s1, s2, t1, t2
        energies.append(energy / FULL_SCALE ** 2)
        lengths.append(stop - start)
        start, hop = stop, hop + 1
    blocks = [sum(energies[i:i + 4]) / sum(lengths[i:i + 4]) for i in range(len(energies) - 3)]

    def gated(limit):
        kept = [power for power in blocks if power > 0 and _lufs(power) > limit]
        return math.fsum(kept) / len(kept) if kept else None
    power = gated(-70.0)
    if power is None:
        return None
    return _lufs(gated(max(-70.0, _lufs(power) - 10)))


def _lufs(power):
    return -0.691 + 10 * math.log10(power)


def _control_block_size(rate):
    return max(1, rate // 2000)


class Peaks:
    """Linked true peaks per control block, computed only where they can matter."""

    def __init__(self, signal):
        self.signal = signal
        self.size = _control_block_size(signal.rate)
        self.blocks = -(-signal.count // self.size)
        channels, span = signal.channels, self.size * signal.channels
        loudest, self.square_sum = array('q'), 0
        for first in range(0, self.blocks, 256):
            length = min(256 * self.size, signal.count - first * self.size)
            values = signal.read(first * self.size, length)
            self.square_sum += sum(map(mul, values, values))
            for start in range(0, length * channels, span):
                part = values[start:start + span]
                loudest.append(max(max(part), -min(part)))
        self.sample_peak = max(loudest, default=0)
        reach = -(-HALF_TAPS // self.size)
        self.bounds = array('d', (max(loudest[max(0, i - reach):i + reach + 1]) * OVERSHOOT
                                  for i in range(self.blocks)))
        self.known = array('d', [-1.0]) * self.blocks

    def exact(self, block):
        """Largest value at 4x oversampling from the sample before to the one after."""
        if self.known[block] < 0:
            channels, peak = self.signal.channels, 0
            values = self.signal.read(block * self.size - HALF_TAPS, self.size + 2 * HALF_TAPS)
            for channel in range(channels):
                track = values[channel::channels]
                for index in range(self.size + 1):
                    window = track[index:index + 2 * HALF_TAPS]
                    peak = max(peak, abs(window[HALF_TAPS - 1]), abs(window[HALF_TAPS]),
                               *[abs(sum(map(mul, window, taps))) for taps in INTERPOLATORS])
            self.known[block] = peak
        return self.known[block]

    def highest(self):
        best = self.sample_peak
        for block, bound in enumerate(self.bounds):
            if bound > best:
                best = max(best, self.exact(block))
        return best


def _measure(signal, peaks=None):
    peaks = peaks or Peaks(signal)
    samples = signal.count * signal.channels
    return {'peak_dbfs': _decibels(peaks.sample_peak / FULL_SCALE),
            'true_peak_dbtp': _decibels(peaks.highest() / FULL_SCALE),
            'rms_dbfs': _decibels(math.sqrt(peaks.square_sum / samples) / FULL_SCALE) if samples else None,
            'lufs_approx': _loudness(signal)}


def _public(measurement):
    return {key: _rounded(value) for key, value in measurement.items()}


def _frames(samples, sample_rate):
    if type(sample_rate) is not int or not MIN_RATE <= sample_rate <= MAX_RATE:
        raise ValueError('sample_rate must be an integer between 8000 and 192000')
    frames = []
    channels = None
    scalar = None
    for item in samples:
        is_scalar = not isinstance(item, (tuple, list))
        values = (item,) if is_scalar else tuple(item)
        if scalar is None:
            scalar, channels = is_scalar, len(values)
        if is_scalar != scalar or len(values) != channels or channels not in (1, 2):
            raise ValueError('samples must have consistent mono or stereo frames')
        if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e6 for v in values):
            raise ValueError('samples must be finite and within the supported range')
        frames.append(tuple(float(v) for v in values))
    return frames, bool(scalar)


def _measure_frames(frames, rate):
    if not frames:
        return {'peak_dbfs': None, 'rms_dbfs': None, 'lufs_approx': None}
    channels = len(frames[0])
    peak = max(abs(v) for frame in frames for v in frame)
    rms = math.sqrt(math.fsum(v*v for frame in frames for v in frame) / (len(frames)*channels))
    shelf, highpass = k_weighting(rate)
    filters = (shelf, (1, -2, 1, *highpass))
    states = [[[0.0]*4 for _ in filters] for _ in range(channels)]
    energies = [0.0] * channels
    for frame in frames:
        for channel, value in enumerate(frame):
            for stage, (b0, b1, b2, a1, a2) in enumerate(filters):
                state = states[channel][stage]
                x1, x2, y1, y2 = state
                y = b0*value + b1*x1 + b2*x2 - a1*y1 - a2*y2
                state[:] = [value, x1, y, y1]
                value = y
            energies[channel] += value*value
    weighted = sum(energies) / len(frames)
    loudness = _lufs(weighted) if weighted > 0 else None
    return {'peak_dbfs': _decibels(peak), 'rms_dbfs': _decibels(rms), 'lufs_approx': loudness}


def measure(samples=None, sample_rate=None, *, signal=None):
    """Measure normalized samples at sample_rate, or a PCM Signal at its own rate.

    Floating-point levels use ungated loudness and sample peaks. A Signal
    returns rounded, gated levels including true peak. Silence yields None.
    """
    if isinstance(samples, Signal) and signal is None:
        signal, samples = samples, None
    if signal is None:
        frames, _ = _frames(samples, sample_rate)
        return _measure_frames(frames, sample_rate)
    if samples is not None or sample_rate is not None:
        raise TypeError('Pass either a Signal or samples and a sample rate')
    _check_duration(signal.count, signal.rate)
    return _public(_measure(signal))


def process(samples, sample_rate, *, enabled=False, target_lufs=-16.0, ceiling_dbfs=-1.0):
    """Return (samples, report); disabled processing is a lossless bypass.

    Use normalized mono samples or mono/stereo frames. With processing enabled,
    apply gain from ungated loudness followed by a stereo-linked
    soft knee with a final sample ceiling. Limiting can prevent reaching target.
    """
    if type(enabled) is not bool:
        raise ValueError('enabled must be a boolean')
    for name, value in (('target_lufs', target_lufs), ('ceiling_dbfs', ceiling_dbfs)):
        if type(value) not in (int, float) or not math.isfinite(value) or not -120 <= value <= 0:
            raise ValueError(name + ' must be finite and between -120 and 0 dB')
    frames, scalar = _frames(samples, sample_rate)
    before = _measure_frames(frames, sample_rate)
    gain = 1.0
    output = frames
    if enabled and before['lufs_approx'] is not None:
        gain = 10 ** ((target_lufs - before['lufs_approx']) / 20)
        ceiling = 10 ** (ceiling_dbfs / 20)
        knee = .8 * ceiling
        output = []
        for frame in frames:
            scaled = tuple(v * gain for v in frame)
            peak = max(abs(v) for v in scaled)
            if peak > knee:
                distance = min(peak - knee, 2 * (ceiling - knee))
                limited = knee + distance - distance*distance / (4 * (ceiling-knee))
                factor = min(ceiling, limited) / peak
                scaled = tuple(v * factor for v in scaled)
            output.append(scaled)
    after = _measure_frames(output, sample_rate) if enabled else before.copy()
    result = [frame[0] if scalar else tuple(frame) for frame in output]
    return result, {'enabled': enabled, 'gain_db': _decibels(gain), 'before': before, 'after': after}


def _reduction(level_db, ceiling_db):
    """Soft-knee limiting that never lets the level pass the ceiling."""
    over = level_db - ceiling_db
    if 2 * over <= -KNEE_DB:
        return 0.0
    return over if 2 * over >= KNEE_DB else (over + KNEE_DB / 2) ** 2 / (2 * KNEE_DB)


def _envelope(peaks, gain, ceiling_db):
    """Integer gains at control-block edges, each low enough for both neighbours."""
    start = FULL_SCALE * 10 ** ((ceiling_db - KNEE_DB / 2) / 20)
    last = peaks.blocks + ATTACK_BLOCKS
    edges = array('I', [UNITY]) * (last + 2)
    for block, bound in enumerate(peaks.bounds):
        if bound * gain > start and (level := peaks.exact(block) * gain) > start:
            reduction = _reduction(_decibels(level / FULL_SCALE), ceiling_db)
            edges[block + ATTACK_BLOCKS + 1] = int(UNITY * 10 ** (-reduction / 20))
    held = UNITY
    for index in range(ATTACK_BLOCKS, last + 1):
        held += (UNITY - held) >> RELEASE_SHIFT
        if UNITY - held < UNITY >> 14:
            held = UNITY
        held = edges[index] = min(held, edges[index], edges[index + 1])
    # Both passes look forward, so each can overwrite the current entry. The
    # prefix lets the first average include the look-ahead before sample zero.
    window = ATTACK_BLOCKS + 1
    del edges[last + 1:]
    for index in range(last + 1):
        edges[index] = min(edges[max(ATTACK_BLOCKS, index):index + window])
    for index in range(peaks.blocks + 1):
        edges[index] = sum(edges[index:index + window]) // window
    del edges[peaks.blocks + 1:]
    return edges


def _write(signal, path, gain, edges, size):
    """Write the scaled samples as an ordinary 16-bit WAV of the same shape."""
    channels = signal.channels
    with open(path, 'wb') as stream, wave.open(stream, 'wb') as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(signal.rate)
        target.setnframes(signal.count)
        for first in range(0, len(edges) - 1, 256):
            values = signal.read(first * size, min(256 * size, signal.count - first * size))
            result = array('h')
            for block in range(first, min(first + 256, len(edges) - 1)):
                start = (block - first) * size * channels
                part = values[start:start + size * channels]
                here, step = edges[block], edges[block + 1] - edges[block]
                if step:
                    result.extend(round(value * gain * (here + step * (index // channels) / size) / UNITY)
                                  for index, value in enumerate(part))
                else:
                    level = gain * here / UNITY
                    result.extend(round(value * level) for value in part)
            target.writeframesraw(result.tobytes())


def mastering_settings(target_lufs=None, ceiling_dbfs=None):
    """Validate the opt-in values; None means mastering was not requested."""
    if target_lufs is None and ceiling_dbfs is None:
        return None

    def number(value, limits, code, name):
        _need(type(value) in (int, float) and limits[0] <= value <= limits[1], code,
              f'{name} must be a number from {limits[0]:g} to {limits[1]:g}.')
        return float(value)
    return {'target_lufs': None if target_lufs is None else
            number(target_lufs, TARGET_RANGE, 'AUDIO_TARGET', 'The loudness target'),
            'ceiling_dbfs': number(DEFAULT_CEILING_DBFS if ceiling_dbfs is None else ceiling_dbfs,
                                   CEILING_RANGE, 'AUDIO_CEILING', 'The peak ceiling')}


def processor_sha256():
    """Read the currently installed processor for review and restore checks."""
    try:
        return sha256(__file__)
    except OSError as error:
        # Review and restore include this diagnostic in their reports.
        reason = os.strerror(error.errno) if type(error.errno) is int else 'OSError'
    raise ValueError('The audio mastering processor cannot be read: ' + reason)


# Receipts identify the code loaded here even if the file changes during a render.
_LOADED_PROCESSOR_SHA256 = processor_sha256()


def master(signal, path, settings):
    """Normalize and limit into a WAV at path, then check the written samples.

    The source may hold wider integers than 16 bits, such as an unclipped mix.
    Each pass measures the file it wrote: limiting lowers loudness and rounding
    moves peaks, so only a file inside both limits is ever accepted.
    """
    _check_duration(signal.count, signal.rate)
    target, ceiling = settings['target_lufs'], settings['ceiling_dbfs']
    peaks = Peaks(signal)
    before = _measure(signal, peaks)
    if target is not None and before['lufs_approx'] is None:
        _need(peaks.sample_peak == 0, 'AUDIO_TARGET_UNREACHABLE',
              'The mix cannot reach the loudness target because its loudness is undefined. '
              'Supply audio with measurable loudness or use a peak ceiling alone.', expected=target)
        target = None

    def attempt(gain_db, margin):
        gain = 10 ** (gain_db / 20)
        edges = _envelope(peaks, gain, ceiling - margin)
        _write(signal, path, gain, edges, peaks.size)
        with open(path, 'rb') as stream, wave.open(stream, 'rb') as written:
            after = _measure(_wave_signal(written))
        level, loudness = after['true_peak_dbtp'], after['lufs_approx']
        safe = level is None or level <= ceiling
        error = 0.0 if target is None else math.inf if loudness is None else target - loudness
        return min(edges), after, level, loudness, safe, error

    gain_db = 0.0 if target is None else target - before['lufs_approx']
    # Start a little lower: other meters interpolate peaks slightly differently.
    margin, tried = .1, None
    lower = upper = best = drop = None
    for passes in range(1, MAX_PASSES + 1):
        gain_db = round(min(gain_db, MAX_GAIN_DB), 2)
        min_edge, after, level, loudness, safe, error = attempt(gain_db, margin)
        if safe and abs(error) <= TOLERANCE_LU and (best is None or abs(error) < best[0]):
            best = abs(error), gain_db, margin
        if passes == MAX_PASSES:
            break
        if not safe:
            margin += level - ceiling + .01
            # Changing the limiter invalidates the previous gain measurements.
            lower = upper = tried = drop = None
            continue
        # Keep an interval to revisit if the upward search fails. Even the
        # first gain can admit quiet blocks. A loss beyond the largest gain
        # reduction suggests the gate has already moved on that first pass.
        if error > TOLERANCE_LU and loudness is not None:
            if tried is None:
                predicted = before['lufs_approx'] + gain_db
                if predicted - loudness > -_decibels(min_edge / UNITY) + AIM_LU:
                    drop = target - before['lufs_approx'] - TOLERANCE_LU, gain_db, loudness
            elif tried[0] < gain_db and tried[1] > loudness:
                drop = tried[0], gain_db, loudness
        if abs(error) <= AIM_LU or gain_db == MAX_GAIN_DB and error > 0:
            break

        if error > 0:
            lower = gain_db
        else:
            upper = gain_db
        if lower is not None and upper is not None:
            # Refine a crossing without extrapolating back out of the interval.
            gain_db = (lower + upper) / 2
            continue

        # Limiting gives back part of each gain step. A quiet passage entering
        # the gate can even lower the reading, so probe beyond a stalled step.
        slope = 1.0
        if tried is not None and gain_db != tried[0] and loudness is not None:
            slope = (loudness - tried[1]) / (gain_db - tried[0])
        tried = None if loudness is None else (gain_db, loudness)
        if error > 0 and slope < .05:
            if error <= TOLERANCE_LU:
                break
            gain_db += max(10.0, (MAX_GAIN_DB - gain_db) / 2)
        else:
            gain_db += error / min(1.0, max(.2, slope))
    if best is None and safe and error > TOLERANCE_LU and drop is not None:
        # Approach the drop from below, within the same pass budget. Keep
        # the original failure diagnostic unless a measured pass succeeds.
        left, right, low_level = drop
        while passes < MAX_PASSES and right - left > .01:
            mid = round((left + right) / 2, 2)
            if not left < mid < right:
                break
            probe = attempt(mid, margin)
            passes += 1
            _, _, _, probe_loudness, probe_safe, probe_error = probe
            if probe_safe and abs(probe_error) <= TOLERANCE_LU:
                gain_db = mid
                min_edge, after, level, loudness, safe, error = probe
                break
            if probe_loudness is not None and probe_loudness > low_level:
                left = mid
            else:
                right = mid
    if best is not None and (not safe or abs(error) > best[0]):
        _, gain_db, margin = best
        min_edge, after, level, loudness, safe, error = attempt(gain_db, margin)
        passes += 1
    _need(safe, 'AUDIO_CEILING_UNREACHABLE', 'The limiter could not hold the requested peak ceiling.',
          expected=ceiling, observed=_rounded(level))
    message = ('The mix cannot reach the loudness target below the peak ceiling. '
               'Choose a lower target or a higher ceiling.')
    if gain_db == MAX_GAIN_DB and error > TOLERANCE_LU:
        if min_edge == UNITY:
            message = (f'The mix cannot reach the loudness target within the {MAX_GAIN_DB:g} dB gain limit. '
                       'Choose a lower target.')
        elif before['lufs_approx'] + MAX_GAIN_DB < target - TOLERANCE_LU:
            message = (f'The mix cannot reach the loudness target below the peak ceiling and within '
                       f'the {MAX_GAIN_DB:g} dB gain limit. Choose a lower target.')
    _need(abs(error) <= TOLERANCE_LU, 'AUDIO_TARGET_UNREACHABLE',
          message, expected=target, observed=_rounded(loudness))
    return {'version': VERSION, 'processor_sha256': _LOADED_PROCESSOR_SHA256,
            **settings, 'normalized': target is not None, 'gain_db': gain_db,
            'max_reduction_db': _rounded(-_decibels(min_edge / UNITY)), 'passes': passes,
            'before': _public(before), 'after': _public(after)}


def check_pcm_layout(stream, source):
    """Check fields that wave rounds to whole bytes and whole frames."""
    # wave.open has already located the first data chunk. Walk just its
    # header, skipping metadata (including RIFF padding) without loading it.
    data_start = stream.tell()
    frame_size = 2 * source.getnchannels()
    stream.seek(12)
    while stream.tell() + 8 <= data_start:
        header = stream.read(8)
        if len(header) != 8:
            break
        kind, size = struct.unpack('<4sI', header)
        if kind == b'data':
            if stream.tell() != data_start or size != source.getnframes() * frame_size:
                raise wave.Error('Incomplete PCM frame')
            return
        end = stream.tell() + size + (size & 1)
        if kind == b'fmt ':
            fmt = stream.read(min(size, 20))
            if len(fmt) < 16:
                raise wave.Error('Incomplete PCM format')
            tag, channels, alignment, bits = struct.unpack_from('<HH8xHH', fmt)
            if bits != 16 or alignment != 2 * channels:
                raise wave.Error('Expected aligned 16-bit PCM')
            if tag == 0xfffe and int.from_bytes(fmt[18:20], 'little') != 16:
                raise wave.Error('Expected 16 valid bits in extensible PCM')
        stream.seek(end)
    raise wave.Error('Missing PCM data')


def check_wav_path(raw, *, destination=False):
    """Check the final component before Path drops a trailing separator or dot."""
    _need(isinstance(raw, str) and is_local_filename(os.path.basename(raw)),
          'AUDIO_DESTINATION' if destination else 'AUDIO_INPUT',
          'The destination must name a file.' if destination else 'The input must name a file.')
    return raw


def _wav_path(value, *, destination=False):
    try:
        raw = os.fspath(value)
    except Exception:
        # A path provider's diagnostic can include the private filename.
        raw = None
    path = Path(check_wav_path(raw, destination=destination))
    if destination:
        if __package__:
            from .atomic_publish import _validate_publication_path
        else:
            from atomic_publish import _validate_publication_path
        try:
            _validate_publication_path(path)
        except ValueError:
            valid = False
        else:
            valid = True
        _need(valid, 'AUDIO_DESTINATION', 'The destination path cannot be encoded or contains a null byte.')
    return path


def _path_free_wav_errors(function):
    """Keep only the audio diagnostic, even inside a caller's fallback handler."""
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except RigError as error:
            error.__context__ = error.__cause__ = None
            raise
    return guarded


def _with_wave(path, use):
    """Open one local WAV without following links and pass its signal to use()."""
    path = _wav_path(path)
    failure = 'The input is missing, linked, not a regular file or cannot be read.'
    try:
        # Resolving a missing or non-directory component followed by ".."
        # can otherwise turn an invalid request into a different, valid input.
        _need(path.parent.is_dir(), 'AUDIO_INPUT', failure)
        root = path.parent.resolve(strict=True)
        with open_local_file(root, path.name) as (stream, info):
            _need(info.st_size <= MAX_BYTES, 'AUDIO_LIMIT', 'The input exceeds the WAV size limit.',
                  expected=MAX_BYTES, observed=info.st_size)
            try:
                with wave.open(stream, 'rb') as source:
                    _need(source.getsampwidth() == 2 and source.getnchannels() in (1, 2), 'AUDIO_FORMAT',
                          'The input must be uncompressed signed 16-bit mono or stereo PCM.')
                    _need(MIN_RATE <= source.getframerate() <= MAX_RATE, 'AUDIO_FORMAT',
                          f'The sample rate must be from {MIN_RATE} to {MAX_RATE} Hz.')
                    check_pcm_layout(stream, source)
                    signal = _wave_signal(source)
                    if signal.count > signal.rate * MAX_DURATION_SECONDS:
                        # A false length in the header is still a truncated WAV.
                        try:
                            signal.read(signal.count - 1, 1)
                        except (EOFError, RuntimeError):
                            raise RigError('AUDIO_TRUNCATED', 'The audio ends before its declared sample count.',
                                           stage='production-audio') from None
                        _check_duration(signal.count, signal.rate)
                    return use(signal)
            except (wave.Error, EOFError):
                problem = 'AUDIO_FORMAT', 'The input is not a complete PCM WAV file.'
            raise RigError(*problem, stage='production-audio')
    except RigError as exc:
        if exc.report['code'].startswith('AUDIO_'):
            raise
    except (OSError, RuntimeError, ValueError):
        pass
    raise RigError('AUDIO_INPUT', failure, stage='production-audio')


def _shape(signal):
    return {'channels': signal.channels, 'sample_rate': signal.rate, 'sample_width': 2,
            'sample_count': signal.count}


@_path_free_wav_errors
def measure_wav(path):
    """Read-only levels of one 16-bit PCM WAV."""
    return _with_wave(path, lambda signal: {'ok': True, 'version': VERSION, **_shape(signal),
                                            'levels': measure(signal), 'listened': False})


@contextmanager
def audio_stage(parent):
    """Stage a private WAV under the resolved publication parent."""
    directory = tempfile.TemporaryDirectory(prefix='.audio-', dir=parent)
    try:
        yield Path(directory.name) / 'mix.wav'
    finally:
        # A failed cleanup cannot undo a rename or replace a processing error.
        with suppress(OSError):
            directory.cleanup()


@_path_free_wav_errors
def master_wav(path, destination, *, target_lufs=None, ceiling_dbfs=None):
    """Write a mastered copy to a new file; the input is never changed."""
    if __package__:
        from .atomic_publish import _rename_no_replace
    else:
        from atomic_publish import _rename_no_replace
    settings = mastering_settings(target_lufs, ceiling_dbfs)
    _need(settings is not None, 'AUDIO_SETTINGS', 'Give a loudness target, a peak ceiling or both.')
    destination = _wav_path(destination, destination=True)

    def output_error():
        return RigError('AUDIO_OUTPUT', 'The mastered file could not be written; nothing was published.',
                        stage='production-audio', correction='Choose a new path on a writable local disk.')

    def use(signal):
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Resolve before tempfile can collapse '..' across a symlink.
            output = destination.parent.resolve(strict=True) / destination.name
            _need(not os.path.lexists(output), 'AUDIO_DESTINATION',
                  'The destination already exists; choose a new path.')
            stage = stack.enter_context(audio_stage(output.parent))
            receipt = master(signal, stage, settings)
            return stage, output, {'ok': True, **_shape(signal), 'sha256': sha256(stage),
                                   'mastering': receipt, 'listened': False}
        except (OSError, RuntimeError):
            pass
        raise output_error()

    try:
        with ExitStack() as stack:
            stage, output, result = _with_wave(path, use)
            # open_local_file checks the source again as _with_wave exits.
            _rename_no_replace(stage, output)
            return result
    except (OSError, RuntimeError):
        pass
    raise output_error()


class _AudioArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse can include local paths in its diagnostic.
        raise RigError('AUDIO_USAGE', 'Invalid audio arguments. Run with --help for usage.',
                       stage='production-audio')


def main(argv=None):
    parser = _AudioArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    levels = commands.add_parser('measure', help='Report the levels of a 16-bit PCM WAV.')
    levels.add_argument('--input', required=True)
    copy = commands.add_parser('master', help='Write a normalized and/or limited copy to a new file.')
    copy.add_argument('--input', required=True)
    copy.add_argument('--destination', required=True, help='New WAV file; an existing one is never replaced.')
    add_mastering_arguments(copy)
    try:
        args = parser.parse_args(argv)
        if args.command == 'measure':
            result = measure_wav(args.input)
        else:
            result = master_wav(args.input, args.destination, target_lufs=args.target_lufs,
                                ceiling_dbfs=args.ceiling_dbfs)
    except RigError as exc:
        print(json.dumps({'ok': False, 'error': exc.report}, indent=2, allow_nan=False), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def add_mastering_arguments(parser):
    def level(value):
        try:
            return float(value)
        except ValueError:
            raise argparse.ArgumentTypeError('expected a numeric audio level') from None

    parser.add_argument('--target-lufs', type=level,
                        help='Normalize to this integrated loudness, for example -16.0.')
    parser.add_argument('--ceiling-dbfs', type=level,
                        help='Limit 4x-oversampled peaks to this level '
                             f'(default {DEFAULT_CEILING_DBFS} when a target is given).')


if __name__ == '__main__':
    raise SystemExit(main())
