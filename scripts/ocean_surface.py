"""Deterministic, periodic Gerstner waves on a Y-up grid in metres.

``evaluate_gerstner`` accepts equally shaped X and Z sample arrays, tile
lengths (Lx, Lz), a loop period in seconds, time in seconds and a list of
wave dictionaries. Each wave has nonnegative ``amplitude`` in metres,
integer ``direction`` (tile mode numbers), positive ``angular_frequency``
in radians/second, and optional nonnegative ``steepness`` (default 1) and
``phase`` in radians (default 0). The mode numbers define the periodic wave
vector (2*pi*nx/Lx, 2*pi*nz/Lz); the angular frequency is rounded to the
nearest positive loop harmonic, with half harmonics rounded up.

The result contains positions and analytic tangent_x, tangent_z and upward
unit normals, each with a final XYZ axis, and the horizontal jacobian. The
Jacobian is signed: callers can use nonpositive values to identify folds.
This is a diagnostic, not an automatic nonbreaking-wave constraint.
NumPy is only required when evaluating a surface.
"""
import math

MAX_POINTS = 1_000_000
MAX_WAVES = 256
MAX_WORK = 16_000_000
_MAX_VALUE = 1e6
_MIN_PERIOD = 1e-6
_MAX_MODE = 4096


def _number(value, name, low=-_MAX_VALUE, high=_MAX_VALUE):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} is outside the supported range')
    return value


def evaluate_gerstner(x, z, tile_size, period, time, waves):
    """Evaluate the specified waves; invalid or excessive work raises ValueError."""
    import numpy as np

    try:
        if len(tile_size) != 2:
            raise ValueError('tile_size must contain two lengths')
        lx, lz = (_number(v, 'tile length', _MIN_PERIOD) for v in tile_size)
        if not isinstance(waves, (list, tuple)) or len(waves) > MAX_WAVES:
            raise ValueError('waves must be a bounded list or tuple')
        x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
    except (TypeError, OverflowError) as exc:
        raise ValueError('invalid surface inputs') from exc
    if (x.shape != z.shape or x.size == 0 or x.size > MAX_POINTS
            or x.size * len(waves) > MAX_WORK):
        raise ValueError('grid shape or work exceeds the supported bounds')
    if (not np.isfinite(x).all() or not np.isfinite(z).all()
            or np.any(np.abs(x) > _MAX_VALUE) or np.any(np.abs(z) > _MAX_VALUE)):
        raise ValueError('grid coordinates must be finite and bounded')
    period = _number(period, 'period', _MIN_PERIOD)
    time = _number(time, 'time')
    loop_time = (time % period) / period
    positions = np.stack((x, np.zeros_like(x), z), axis=-1)
    tx = np.zeros_like(positions)
    tz = np.zeros_like(positions)
    tx[..., 0] = 1
    tz[..., 2] = 1

    for wave in waves:
        if not isinstance(wave, dict):
            raise ValueError('each wave must be a dictionary')
        try:
            direction = wave['direction']
            if len(direction) != 2:
                raise ValueError('direction must contain two integer modes')
            modes = tuple(_number(v, 'direction mode', -_MAX_MODE, _MAX_MODE) for v in direction)
            if any(not v.is_integer() for v in modes) or modes == (0, 0):
                raise ValueError('direction must contain nonzero integer modes')
            amplitude = _number(wave['amplitude'], 'amplitude', 0)
            frequency = _number(wave['angular_frequency'], 'angular frequency', _MIN_PERIOD)
            steepness = _number(wave.get('steepness', 1), 'steepness', 0)
            phase = _number(wave.get('phase', 0), 'phase')
        except (KeyError, TypeError) as exc:
            raise ValueError('invalid wave') from exc
        kx, kz = 2 * math.pi * modes[0] / lx, 2 * math.pi * modes[1] / lz
        k = math.hypot(kx, kz)
        dx, dz = kx / k, kz / k
        harmonic = max(1, math.floor(frequency * period / (2 * math.pi) + .5))
        angle = 2 * math.pi * (modes[0] * (x % lx) / lx + modes[1] * (z % lz) / lz - harmonic * loop_time) + phase
        sine, cosine = np.sin(angle), np.cos(angle)
        horizontal = amplitude * steepness
        positions[..., 0] += horizontal * dx * cosine
        positions[..., 1] += amplitude * sine
        positions[..., 2] += horizontal * dz * cosine
        for tangent, component in ((tx, kx), (tz, kz)):
            tangent[..., 0] -= horizontal * dx * component * sine
            tangent[..., 1] += amplitude * component * cosine
            tangent[..., 2] -= horizontal * dz * component * sine

    jacobian = tx[..., 0] * tz[..., 2] - tx[..., 2] * tz[..., 0]
    normals = np.cross(tz, tx)
    length = np.linalg.norm(normals, axis=-1)
    if not np.isfinite(length).all() or np.any(length == 0):
        raise ValueError('surface has undefined normals')
    normals /= length[..., None]
    normals = np.where((normals[..., 1] < 0)[..., None], -normals, normals)
    return dict(positions=positions, tangent_x=tx, tangent_z=tz,
                normals=normals, jacobian=jacobian)
