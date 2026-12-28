"""Encode displacement at corresponding samples; no sampling or image IO.

Frames have shape (N, 3, 3), with tangent, bitangent, normal as rows.
They must be orthonormal; either handedness is accepted. Coordinates share
one Cartesian space and unit. Encoded values have shape (N, 1) for height
or (N, 3) for vectors. For uint16, decoded = values * scale + bias, with
per-channel float64 metadata; a constant channel has scale zero.
"""
import numpy as np

MAX_SAMPLES = 1_000_000
SOURCE_LIMIT = 1e100
# Projection can move a position outside the source bounds. Even a supplied
# record with three float32 maxima scaled by SOURCE_LIMIT has vector length
# below 6e138, leaving room for bias, frame tolerance and the low position.
RECONSTRUCTED_LIMIT = 1e139


def _array(value, name, limit=SOURCE_LIMIT):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in 'iuf':
            raise ValueError
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must contain real numbers') from exc
    if not np.all(np.isfinite(result)) or np.any(np.abs(result) > limit):
        raise ValueError(f'{name} contains nonfinite or excessive values')
    return result


def _points(value, name, *, limit=SOURCE_LIMIT):
    result = _array(value, name, limit=limit)
    if result.ndim != 2 or result.shape[1] != 3 or not 1 <= len(result) <= MAX_SAMPLES:
        raise ValueError(f'{name} must have between 1 and {MAX_SAMPLES} three-component samples')
    return result


def _frames(value, count):
    result = _array(value, 'frames')
    if result.shape != (count, 3, 3):
        raise ValueError('frames must contain one 3x3 frame per sample')
    gram = result @ np.swapaxes(result, 1, 2)
    if not np.allclose(gram, np.eye(3), rtol=0, atol=1e-6):
        raise ValueError('frames must be orthonormal')
    return result


def _encode(values, encoding):
    if encoding == 'float32':
        with np.errstate(over='ignore', invalid='ignore'):
            data = values.astype(np.float32)
        if not np.all(np.isfinite(data)):
            raise ValueError('displacement cannot be represented as float32')
        return {'encoding': encoding, 'values': data,
                'scale': np.ones(values.shape[1]), 'bias': np.zeros(values.shape[1])}
    if encoding == 'uint16':
        bias = values.min(axis=0)
        span = values.max(axis=0) - bias
        # Round subnormal steps up when rounding down would clip the
        # maximum or collapse a varying channel to a zero step.
        with np.errstate(under='ignore'):
            scale = span / 65535.0
            short = (scale < np.finfo(np.float64).tiny) & (scale * 65535.0 < span)
            scale[short] = np.nextafter(scale[short], np.inf)
        safe_scale = np.where(scale == 0, 1, scale)
        data = np.rint((values - bias) / safe_scale).clip(0, 65535).astype(np.uint16)
        return {'encoding': encoding, 'values': data, 'scale': scale, 'bias': bias}
    raise ValueError('encoding must be float32 or uint16')


def bake(low, high, frames, encoding='float32'):
    """Encode signed normal heights and full tangent-space vectors."""
    low = _points(low, 'low')
    high = _points(high, 'high')
    if low.shape != high.shape:
        raise ValueError('low and high sample counts must match')
    frames = _frames(frames, len(low))
    vector = np.einsum('nij,nj->ni', frames, high - low)
    return {'height': _encode(vector[:, 2:3], encoding),
            'vector': _encode(vector, encoding)}


def reconstruct(low, frames, encoded):
    """Reconstruct positions from one encoded height or vector record."""
    low = _points(low, 'low')
    frames = _frames(frames, len(low))
    if not isinstance(encoded, dict) or encoded.get('encoding') not in ('float32', 'uint16'):
        raise ValueError('invalid encoded record')
    values = np.asarray(encoded.get('values'))
    expected = np.dtype(encoded['encoding'])
    if values.ndim != 2 or values.shape[0] != len(low) or values.shape[1] not in (1, 3) or values.dtype != expected:
        raise ValueError('encoded values have an invalid shape or dtype')
    scale = _array(encoded.get('scale'), 'scale')
    # A projected difference of bounded 3D coordinates can approach
    # 2 * sqrt(3) times the coordinate limit (plus frame tolerance).
    bias = _array(encoded.get('bias'), 'bias', limit=4e100)
    if scale.shape != (values.shape[1],) or bias.shape != scale.shape or np.any(scale < 0):
        raise ValueError('invalid scale or bias')
    values = _array(values, 'values') * scale + bias
    if values.shape[1] == 1:
        return low + values * frames[:, 2, :]
    return low + np.einsum('nij,ni->nj', frames, values)


def error_report(expected, actual, frames):
    """Report pointwise Euclidean and normal/tangential RMS and maximum errors.

    This is correspondence error, not a surface Hausdorff measurement.
    """
    expected = _points(expected, 'expected')
    actual = _points(actual, 'actual', limit=RECONSTRUCTED_LIMIT)
    if expected.shape != actual.shape:
        raise ValueError('sample counts must match')
    frames = _frames(frames, len(expected))
    delta = actual - expected
    local = np.einsum('nij,nj->ni', frames, delta)
    lengths = np.hypot.reduce(local, axis=1)
    tangential = np.hypot.reduce(local[:, :2], axis=1)
    normal = np.abs(local[:, 2])

    def rms(values):
        scale = np.max(values)
        if scale == 0:
            return 0.0
        return float(scale * np.sqrt(np.mean((values / scale) ** 2)))
    return {'rms': rms(lengths), 'maximum': float(np.max(lengths)),
            'normal_rms': rms(normal), 'normal_maximum': float(np.max(normal)),
            'tangential_rms': rms(tangential), 'tangential_maximum': float(np.max(tangential))}
