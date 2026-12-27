"""Offline, bounded PCM WAV beat estimation using NumPy spectral flux.

``estimate_beats(path)`` returns a status, BPM and beat times in seconds from
sample zero. This is a beat estimate, not a musical bar/downbeat classifier.
Inputs are uncompressed 8/16/24/32-bit mono or stereo PCM, up to 60 seconds
and 192 kHz. Tempo search is limited to 60–200 BPM.
"""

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
    # Find strong local onsets, enforcing separation relative to the tempo.
    candidates = np.flatnonzero((flux[1:-1] >= flux[:-2]) & (flux[1:-1] > flux[2:])
                                & (flux[1:-1] >= flux.max() * 0.08)) + 1
    chosen = []
    for idx in candidates[np.argsort(flux[candidates])[::-1]]:
        if all(abs(int(idx) - other) >= lag * 0.45 for other in chosen):
            chosen.append(int(idx))
    # Refine to the first significant sample in the local transient, using the
    # original origin (the STFT was padded by one frame).
    amplitude = np.max(np.abs(signal), axis=1)
    times = []
    for idx in sorted(chosen):
        center = idx * _HOP - _FRAME + _FRAME // 2
        left, right = max(0, center - _FRAME), min(len(signal), center + _FRAME)
        segment = amplitude[left:right]
        if not len(segment):
            continue
        threshold = max(segment.max() * 0.05, 1e-6)
        above = np.flatnonzero(segment >= threshold)
        if len(above):
            times.append((left + int(above[0])) / rate)
    if len(times) < 3:
        return empty
    intervals = np.diff(times)
    expected = lag * _HOP / rate
    good = intervals[(intervals > expected * 0.8) & (intervals < expected * 1.2)]
    if len(good) < 2:
        return empty
    return {'status': 'ok', 'bpm': 60.0 / float(np.median(good)), 'beat_times_s': times}
