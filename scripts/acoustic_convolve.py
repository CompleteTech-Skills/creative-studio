"""Uniform partitioned overlap-save convolution of finite audio arrays.

Mono arrays have shapes (samples,) and (taps,). Stereo arrays have shapes
(samples, 2) and (2, 2, taps); impulse axes are output, input, and time.
The result contains the complete linear convolution, without gain processing.
"""
import operator

import numpy as np


# Bound frequency-domain history and impulse storage, including working arrays.
_MAX_PARTITIONS = 4096
_MAX_WORK_BYTES = 256 * 1024 * 1024


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive integer')
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a positive integer') from exc
    if value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _real_array(value, name):
    try:
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf':
            raise ValueError(f'{name} must contain real numeric samples')
        array = np.asarray(array, dtype=np.float64)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must contain real numeric samples') from exc
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must contain finite samples')
    return array


def convolve(dry, impulse, *, block_size=1024, max_partitions=_MAX_PARTITIONS):
    """Return full mono or explicit two-input/two-output stereo convolution.

    The partition limit may be lowered by callers, but cannot exceed the hard
    cap. Frequency-domain working storage is also capped at 256 MiB. Inputs
    and the returned output are separate from that working-storage bound.
    Invalid shapes, non-finite values, excessive storage, and numerical overflow
    raise ValueError. No normalization, limiting, or file I/O is performed.
    """
    block = _positive_integer(block_size, 'block_size')
    limit = _positive_integer(max_partitions, 'max_partitions')
    if limit > _MAX_PARTITIONS:
        raise ValueError('max_partitions exceeds the hard limit')
    dry = _real_array(dry, 'dry')
    impulse = _real_array(impulse, 'impulse')
    mono = dry.ndim == 1 and impulse.ndim == 1
    if mono:
        dry = dry[:, None]
        impulse = impulse[None, None, :]
    elif not (dry.ndim == 2 and dry.shape[1] == 2 and
              impulse.ndim == 3 and impulse.shape[:2] == (2, 2)):
        raise ValueError('expected mono arrays or stereo (samples, 2) and (2, 2, taps)')
    if dry.shape[0] == 0 or impulse.shape[-1] == 0:
        raise ValueError('audio and impulse must not be empty')
    channels = dry.shape[1]
    partitions = (impulse.shape[-1] + block - 1) // block
    if partitions > limit:
        raise ValueError('impulse exceeds partition limit')
    bins = block + 1
    # Spectra, ring, accumulator, FFT temporaries and time-domain scratch.
    estimated = 16 * bins * (partitions * (channels * channels + channels)
                             + 4 * channels + channels * channels) + 64 * block * channels
    # PocketFFT may use Bluestein even for a real transform. Bound its complex
    # chirp and padded convolution workspace using a power of two, which is an
    # upper bound on the backend's choice of fast length >= 2*n-1. Reserve
    # extra complex buffers and allow for all impulse paths to be active.
    n = 2 * block
    padded = 1 << (2 * n - 2).bit_length()
    estimated += 16 * (2 * n + 3 * padded) * channels * channels
    if estimated > _MAX_WORK_BYTES:
        raise ValueError('partition working storage exceeds limit')

    spectra = np.empty((partitions, channels, channels, bins), dtype=np.complex128)
    history = np.zeros((partitions, channels, bins), dtype=np.complex128)
    scratch = np.zeros((channels, 2 * block), dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        for p in range(partitions):
            segment = impulse[..., p * block:(p + 1) * block]
            spectra[p] = np.fft.rfft(segment, n=2 * block, axis=-1)
        length = dry.shape[0] + impulse.shape[-1] - 1
        output = np.empty((length, channels), dtype=np.float64)
        for step in range((length + block - 1) // block):
            scratch[:, :block] = scratch[:, block:]
            scratch[:, block:] = 0
            chunk = dry[step * block:(step + 1) * block]
            scratch[:, block:block + len(chunk)] = chunk.T
            history[step % partitions] = np.fft.rfft(scratch, axis=-1)
            total = np.zeros((channels, bins), dtype=np.complex128)
            for p in range(min(step + 1, partitions)):
                total += np.einsum('oif,if->of', spectra[p],
                                   history[(step - p) % partitions])
            samples = np.fft.irfft(total, n=2 * block, axis=-1)[:, block:].T
            end = min((step + 1) * block, length)
            output[step * block:end] = samples[:end - step * block]
    if not np.isfinite(output).all():
        raise ValueError('convolution produced non-finite samples')
    return output[:, 0] if mono else output
