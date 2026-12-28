"""Standalone world-space wind velocity sampling, in metres and seconds.

``sample_wind`` returns a three-component velocity in m/s. Direction is the
flow direction, or the right-hand-rule axis for a vortex. ``center`` is the
falloff origin and vortex axis origin; ``falloff`` is inverse metres and gives
an attenuation of 1/(1 + falloff * distance). Vortex distance is measured
from its axis, with zero velocity on the axis (and within floating-point
roundoff of it, measured at the scale of the relative offset). Supplied
coordinates are treated as exact floats. Other fields use distance from center.
``period`` controls the characteristic time in seconds; the seeded
incommensurate harmonics do not repeat after one period. ``amplitude`` is in
m/s and the spatial harmonic scale is one metre. These are kinematic samples,
not forces or a solver integration.
"""
from fractions import Fraction
import hashlib
import math


# Python's smallest configurable decimal conversion limit is 640 digits.
_DECIMAL_SEED_LIMIT = 10**640


def _number(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return value


def _vector(value, name):
    try:
        parts = tuple(value)
    except TypeError as exc:
        raise ValueError(f'{name} must have three components') from exc
    if len(parts) != 3:
        raise ValueError(f'{name} must have three components')
    return tuple(_number(v, name) for v in parts)


def _phase(seed, channel, harmonic):
    # Keep existing decimal keys where always safe. The 0x prefix keeps
    # larger signed seeds distinct regardless of the interpreter's limit.
    seed_key = str(seed) if abs(seed) < _DECIMAL_SEED_LIMIT else hex(seed)
    key = f'{seed_key}:{channel}:{harmonic}'.encode('ascii')
    bits = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') >> 11
    return math.tau * (bits / (1 << 53))


def _angles(position, time, period):
    rates = (1.0, math.sqrt(2), math.sqrt(3))
    # Distinct spatial wave vectors give smooth, coherent variation in 3D.
    waves = ((0.7, 0.2, -0.3), (-0.4, 0.8, 0.1), (0.2, -0.5, 0.6))
    # Reduce exact products before rounding so large whole cycles cannot
    # swallow fractional cycles, other coordinates or the seeded phase.
    elapsed = Fraction(time) / Fraction(period)
    coordinates = tuple(map(Fraction, position))
    angles = []
    for rate, wave in zip(rates, waves):
        cycles = (elapsed * Fraction(rate)) % 1
        cycles += sum((x * Fraction(k)) % 1 for x, k in zip(coordinates, wave))
        angles.append(math.tau * float(cycles % 1))
    return angles


def _harmonic(seed, channel, angles):
    weights = (0.5, 0.3, 0.2)
    return sum(weight * math.sin(angle + _phase(seed, channel, index))
               for index, (weight, angle) in enumerate(zip(weights, angles)))


def _norm(vector):
    """Return the length of a Fraction vector without limiting its range."""
    # Use scaled floats only for hypot. A component that underflows here
    # can still contribute to velocity when multiplied by a large speed.
    scale = max(map(abs, vector))
    if not scale:
        return Fraction(0)
    return scale * Fraction(math.hypot(*(float(v / scale) for v in vector)))


def _vortex_velocity(axis, norm, position, center, speed, falloff):
    # A half-ulp of a normalized ratio can miss rounding in the original
    # direction. Use the binary64 relative bound at every axis scale.
    axis_error = tuple(abs(d) / (1 << 53) for d in axis)
    # Subtraction and normalization can both lose the small transverse
    # displacement. Form the determinants exactly from the supplied floats.
    offset = tuple(Fraction(p) - Fraction(c) for p, c in zip(position, center))
    # Treat the supplied coordinates as exact: uncertainty in their common
    # translation cannot change the resolved displacement. Estimate rounding
    # at the scale of each relative component instead.
    def relative_error(value):
        try:
            return Fraction(math.ulp(float(value))) / 2
        except OverflowError:
            # A difference of two finite floats is less than 2**1025.
            return Fraction(2) ** 971

    offset_error = tuple(relative_error(v) for v in offset)
    tangent = []
    on_axis = True
    for i, j in ((1, 2), (2, 0), (0, 1)):
        left, right = axis[i] * offset[j], axis[j] * offset[i]
        component = left - right
        tangent.append(component)
        if not component or not on_axis:
            continue
        # Rounding an on-axis point can leave a coordinate unchanged, but
        # cannot move a fixed coordinate or give the products opposite signs.
        if not axis[i] or not axis[j] or left < 0 < right or right < 0 < left:
            on_axis = False
            continue
        bound = abs(axis[i]) * offset_error[j] + abs(axis[j]) * offset_error[i]
        # Rescaling preserves equal magnitudes (including opposite signs).
        # Otherwise each direction error projects onto the other coordinate.
        if abs(axis[i]) != abs(axis[j]):
            bound += axis_error[i] * (abs(offset[j]) + offset_error[j])
            bound += axis_error[j] * (abs(offset[i]) + offset_error[i])
        if abs(component) > bound:
            on_axis = False
    if on_axis:
        return (0.0, 0.0, 0.0)

    length = _norm(tangent)
    if falloff:
        distance = length / norm
        speed /= 1 + Fraction(falloff) * distance
    return tuple(float(speed * v / length) for v in tangent)


def sample_wind(preset, *, position, time, direction, speed, center=(0, 0, 0),
                falloff=0, amplitude=1, period=1, seed=0):
    """Sample one of steady_breeze, gusting_wind, radial_vortex, turbulence_noise.

    Speeds, amplitude and falloff must be nonnegative, period positive, and
    seed an integer. Gusts can slow the flow to a stop but cannot reverse it.
    Turbulence adds three independently phased harmonic components to the
    directed base velocity.
    """
    if preset not in ('steady_breeze', 'gusting_wind', 'radial_vortex', 'turbulence_noise'):
        raise ValueError('unknown wind preset')
    p = _vector(position, 'position')
    origin = _vector(center, 'center')
    direction = tuple(map(Fraction, _vector(direction, 'direction')))
    norm = _norm(direction)
    if not norm:
        raise ValueError('direction must be finite and nonzero')
    time = _number(time, 'time')
    speed = Fraction(_number(speed, 'speed'))
    amplitude = _number(amplitude, 'amplitude')
    period = _number(period, 'period')
    falloff = _number(falloff, 'falloff')
    if speed < 0 or amplitude < 0 or falloff < 0 or period <= 0:
        raise ValueError('speed, amplitude and falloff must be nonnegative and period positive')
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError('seed must be an integer')
    if preset == 'radial_vortex':
        return _vortex_velocity(direction, norm, p, origin, speed, falloff)

    axis = tuple(x / norm for x in direction)
    if falloff:
        offsets = tuple(Fraction(x) - Fraction(c) for x, c in zip(p, origin))
        attenuation = 1 / (1 + Fraction(falloff) * _norm(offsets))
    else:
        attenuation = Fraction(1)

    # Keep each contribution wide through attenuation and addition. Even an
    # attenuation too small for a float may yield a representable velocity.
    if preset == 'gusting_wind':
        gust = _harmonic(seed, 0, _angles(p, time, period))
        speed = max(0, speed + Fraction(amplitude) * Fraction(gust))
    base = tuple(speed * v for v in axis)
    if preset == 'turbulence_noise':
        angles = _angles(p, time, period)
        velocity = tuple((b + Fraction(amplitude) * Fraction(_harmonic(seed, i, angles)))
                         * attenuation for i, b in enumerate(base))
    else:
        velocity = tuple(b * attenuation for b in base)
    def as_float(value):
        try:
            return float(value)
        except OverflowError:
            return -math.inf if value < 0 else math.inf
    return tuple(as_float(v) for v in velocity)
