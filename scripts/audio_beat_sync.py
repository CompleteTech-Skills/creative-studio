"""Offline, bounded PCM WAV beat estimation using NumPy spectral flux.

``estimate_beats(path)`` returns a status, BPM and beat times in seconds from
sample zero. This is a beat estimate, not a musical bar/downbeat classifier.
Inputs are uncompressed 8/16/24/32-bit mono or stereo PCM, up to 60 seconds
and 192 kHz. Tempo search is limited to 60–200 BPM.
"""

from bisect import bisect_left
from fractions import Fraction
import math
import wave

import numpy as np

MAX_DURATION_SECONDS = 60
MAX_SAMPLE_RATE = 192000
_FRAME = 2048
_HOP = 256
_BATCH = 128


def _read_pcm(path):
    with wave.open(str(path), 'rb') as wav:
        channels, width, rate, count = (wav.getnchannels(), wav.getsampwidth(),
                                         wav.getframerate(), wav.getnframes())
        if (wav.getcomptype() != 'NONE' or channels not in (1, 2)
                or width not in (1, 2, 3, 4) or not 8000 <= rate <= MAX_SAMPLE_RATE
                or count > rate * MAX_DURATION_SECONDS):
            raise ValueError('unsupported or oversized PCM WAV')
        data = wav.readframes(count)
        if len(data) != count * channels * width:
            raise ValueError('truncated PCM WAV')
    if width == 1:
        pcm = np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128
    elif width == 3:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        pcm = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        pcm = ((pcm ^ 0x800000) - 0x800000).astype(np.float32)
    else:
        pcm = np.frombuffer(data, dtype={2: '<i2', 4: '<i4'}[width]).astype(np.float32)
    return pcm.reshape(-1, channels) / float(2 ** (width * 8 - 1)), rate


def estimate_beats(path):
    """Estimate a regular beat grid from a WAV; silence has no BPM or beats."""
    signal, rate = _read_pcm(path)
    empty = {'status': 'insufficient_signal', 'bpm': None, 'beat_times_s': []}
    if len(signal) < _FRAME or np.max(np.abs(signal), initial=0) < 1e-6:
        return empty
    # Remove channel offsets so padding edges cannot mask quiet onsets.
    signal -= signal.mean(axis=0, dtype=np.float64)
    # Average channel magnitudes, not waveforms: opposite-polarity stereo must
    # not cancel. Batches keep the temporary STFT matrix bounded.
    padded = np.pad(signal, ((_FRAME, _FRAME), (0, 0)))
    nframes = 1 + (len(padded) - _FRAME) // _HOP
    window = np.hanning(_FRAME).astype(np.float32)
    flux = np.zeros(nframes, dtype=np.float64)
    previous = np.zeros((_FRAME // 2 + 1, signal.shape[1]))
    for start in range(0, nframes, _BATCH):
        indices = np.arange(start, min(start + _BATCH, nframes))[:, None] * _HOP + np.arange(_FRAME)
        frames = padded[indices] * window[None, :, None]
        magnitude = np.abs(np.fft.rfft(frames, axis=1))
        diff = np.diff(magnitude, axis=0, prepend=previous[None, :, :])
        flux[start:start + len(frames)] = np.maximum(diff, 0).mean(axis=(1, 2))
        previous = magnitude[-1]
    if np.max(flux) <= 1e-10:
        return empty
    # FFT autocorrelation avoids quadratic work on the bounded envelope.
    centered = flux - flux.mean()
    size = 1 << (2 * len(flux) - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=size)
    corr = np.fft.irfft(spectrum * spectrum.conj(), n=size)[:len(flux)]
    low = max(1, int(rate * 60 / (200 * _HOP)))
    high = min(len(corr) - 1, int(rate * 60 / (60 * _HOP)))
    if high <= low:
        return empty
    lag = low + int(np.argmax(corr[low:high + 1]))
    if corr[lag] <= 0:
        return empty
    # Preserve onsets at half the strongest period so a two-beat correlation
    # peak cannot suppress the beats needed to disambiguate the tempo.
    separation_lag = lag / 2 if lag / 2 >= low else lag
    # Find strong local onsets, enforcing separation relative to the tempo.
    candidates = np.flatnonzero((flux[1:-1] >= flux[:-2]) & (flux[1:-1] > flux[2:])
                                & (flux[1:-1] >= flux.max() * 0.08)) + 1
    chosen = []
    for idx in candidates[np.argsort(flux[candidates])[::-1]]:
        if all(abs(int(idx) - other) >= separation_lag * 0.45 for other in chosen):
            chosen.append(int(idx))
    # Refine to the first significant sample in the local transient, using the
    # original origin (the STFT was padded by one frame).
    times = []
    centers = [idx * _HOP - _FRAME + _FRAME // 2 for idx in sorted(chosen)]
    for i, center in enumerate(centers):
        left, right = max(0, center - _FRAME), min(len(signal), center + _FRAME)
        if i:
            left = max(left, (centers[i - 1] + center) // 2)
        if i + 1 < len(centers):
            right = min(right, (center + centers[i + 1]) // 2)
        segment = signal[left:right]
        if not len(segment):
            continue
        # Remove each channel’s local DC offset before combining magnitudes.
        baseline = np.median(segment, axis=0)
        amplitude = np.max(np.abs(segment - baseline), axis=1)
        threshold = max(amplitude.max() * 0.05, 1e-6)
        above = np.flatnonzero(amplitude >= threshold)
        if len(above):
            times.append((left + int(above[0])) / rate)
    if len(times) < 3:
        return empty
    intervals = np.diff(times)
    # Compare positive local correlation peaks with the observed intervals.
    # Break ties by correlation strength, retaining the original preference.
    lags = [candidate for candidate in range(low, high + 1)
            if corr[candidate] > 0
            and (candidate == low or corr[candidate] >= corr[candidate - 1])
            and (candidate == high or corr[candidate] >= corr[candidate + 1])]
    # Include both rounding choices for half the strongest lag, even when
    # neither is itself a local maximum of a noisy correlation envelope.
    lags = sorted(set(lags) | {candidate for candidate in (lag // 2, (lag + 1) // 2)
                               if low <= candidate <= high and corr[candidate] > 0})
    best = []
    best_score = (0, 0.0)
    for candidate in lags:
        expected = candidate * _HOP / rate
        good = intervals[(intervals > expected * 0.8) & (intervals < expected * 1.2)]
        if len(good) < 2:
            continue
        period = float(np.median(good))
        # Two rounded sample positions can shift an interval by one sample.
        if not 60 / 200 - 1 / rate <= period <= 60 / 60 + 1 / rate:
            continue
        score = (len(good), corr[candidate])
        if score > best_score:
            best, best_score = good, score
    if len(best) < 2:
        return empty
    good = best
    period = min(60 / 60, max(60 / 200, float(np.median(good))))
    return {'status': 'ok', 'bpm': 60.0 / period, 'beat_times_s': times}


def _as_fraction(value, name):
    """Convert a time or rate to a finite exact rational value."""
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a finite number')
    try:
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError
            return Fraction(str(value))
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError
            return Fraction(value[0], value[1])
        return Fraction(value)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        raise ValueError(f'{name} must be a finite number') from None


def snap_timeline_to_beats(cut_times_s, beat_times_s, fps, event_ids=None):
    """Propose frame-aligned positions for cuts near an existing beat grid.

    ``cut_times_s`` and ``beat_times_s`` are sequences of nonnegative seconds.
    ``fps`` is a positive frame rate and may be an integer, ``Fraction``,
    rational string, or ``(numerator, denominator)`` pair. Each cut is matched
    to its nearest beat (an exact tie selects the earlier beat), then rounded
    to the nearest frame (a half-frame tie selects the earlier frame). The
    input cuts are never changed. Results retain one entry per input position,
    including repeated events, identified by their ``index`` and optional
    ``event_id``.

    The result includes original and proposed positions in seconds and frames,
    the signed seconds offset from original to proposed, and adjacent snapped
    intervals that collapse or reverse input order. Beat lookup uses binary
    search, so work is O(cuts * log beats) for a sorted grid.

    The result status is ``ok`` when a grid is available and ``no_beats`` for
    an empty grid; in the latter case each proposed time is its unchanged
    original time.
    """
    rate = _as_fraction(fps, 'fps')
    if rate <= 0:
        raise ValueError('fps must be positive')
    try:
        raw_cuts = list(cut_times_s)
        raw_beats = list(beat_times_s)
    except TypeError:
        raise ValueError('cuts and beats must be iterable') from None
    cuts = [_as_fraction(value, f'cut_times_s[{i}]') for i, value in enumerate(raw_cuts)]
    beats = [_as_fraction(value, f'beat_times_s[{i}]') for i, value in enumerate(raw_beats)]
    if any(value < 0 for value in cuts + beats):
        raise ValueError('times must be nonnegative')
    if any(a >= b for a, b in zip(beats, beats[1:])):
        raise ValueError('beat_times_s must be strictly increasing')
    if event_ids is not None:
        try:
            event_ids = list(event_ids)
        except TypeError:
            raise ValueError('event_ids must be iterable') from None
        if len(event_ids) != len(cuts):
            raise ValueError('event_ids must have one value per cut')

    def nearest_frame(time_s):
        frame = time_s * rate
        lower = frame.numerator // frame.denominator
        # Half-frame ties go to the lower frame deterministically.
        return lower + (1 if frame - lower > Fraction(1, 2) else 0)

    entries = []
    if not beats:
        for index, original in enumerate(cuts):
            entry = {
                'index': index,
                'original_time_s': float(original),
                'proposed_time_s': float(original),
                'offset_s': 0.0,
                'original_frame': float(original * rate),
                'proposed_frame': None,
            }
            if event_ids is not None:
                entry['event_id'] = event_ids[index]
            entries.append(entry)
        return {'status': 'no_beats', 'fps': str(rate), 'events': entries,
                'interval_issues': []}

    for index, original in enumerate(cuts):
        at = bisect_left(beats, original)
        if at == 0:
            beat = beats[0]
        elif at == len(beats):
            beat = beats[-1]
        elif original - beats[at - 1] <= beats[at] - original:
            beat = beats[at - 1]
        else:
            beat = beats[at]
        frame = nearest_frame(beat)
        proposed = Fraction(frame, 1) / rate
        entry = {
            'index': index,
            'original_time_s': float(original),
            'proposed_time_s': float(proposed),
            'offset_s': float(proposed - original),
            'original_frame': float(original * rate),
            'proposed_frame': frame,
        }
        if event_ids is not None:
            entry['event_id'] = event_ids[index]
        entries.append(entry)

    intervals = []
    for index in range(1, len(entries)):
        previous, current = entries[index - 1], entries[index]
        if current['proposed_frame'] == previous['proposed_frame']:
            kind = 'collapsed'
        elif current['proposed_frame'] < previous['proposed_frame']:
            kind = 'reordered'
        else:
            continue
        intervals.append({'kind': kind, 'from_index': index - 1, 'to_index': index,
                          'from_frame': previous['proposed_frame'],
                          'to_frame': current['proposed_frame']})
    return {'status': 'ok', 'fps': str(rate), 'events': entries,
            'interval_issues': intervals}
