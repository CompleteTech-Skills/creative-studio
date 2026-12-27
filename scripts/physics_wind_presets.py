"""Standalone world-space wind velocity sampling, in metres and seconds.

``sample_wind`` returns a three-component velocity in m/s. Direction is the
flow direction, or the right-hand-rule axis for a vortex. ``center`` is the
falloff origin and vortex axis origin; ``falloff`` is inverse metres and gives
an attenuation of 1/(1 + falloff * distance). Vortex distance is measured
from its axis, with zero velocity on the axis (and within floating-point
roundoff of it). Other fields use distance from
center. ``period`` controls the characteristic time in seconds; the seeded
incommensurate harmonics do not repeat after one period. ``amplitude`` is in
m/s and the spatial harmonic scale is one metre. These are kinematic samples,
not forces or a solver integration.
"""
from fractions import Fraction
import hashlib
import math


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
    # Stable byte encoding, independent of Python hash randomization and RNG state.
    key = f'{seed}:{channel}:{harmonic}'.encode('ascii')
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


def _vortex_velocity(direction, norm, position, center, speed, falloff):
    # Subtraction and normalization can both lose the small transverse
    # displacement. Form the determinants exactly from the supplied floats.
    axis = tuple(map(Fraction, direction))
    # Subnormal ulps are disproportionately large relative to the supplied
    # value. Rescaling such an axis must preserve its exact component ratios.
    axis_error = tuple(min(Fraction(math.ulp(d)) / 2,
                           abs(Fraction(d)) / (1 << 53)) if d else 0
                       for d in direction)
    offset = tuple(Fraction(p) - Fraction(c) for p, c in zip(position, center))
    offset_error = tuple((Fraction(math.ulp(p)) + Fraction(math.ulp(c))) / 2
                         for p, c in zip(position, center))
    tangent = []
    on_axis = True
    for i, j in ((1, 2), (2, 0), (0, 1)):
        component = axis[i] * offset[j] - axis[j] * offset[i]
        tangent.append(component)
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

    # Scale before converting back to floats so the raw products need not fit.
    scale = max(map(abs, tangent))
    scaled = tuple(float(v / scale) for v in tangent)
    length = math.hypot(*scaled)
    if falloff:
        distance = scale * Fraction(length) / norm
        speed = float(Fraction(speed) / (1 + Fraction(falloff) * distance))
    return tuple(speed * (v / length) for v in scaled)


def sample_wind(preset, *, position, time, direction, speed, center=(0, 0, 0),
                falloff=0, amplitude=1, period=1, seed=0):
    """Sample one of steady_breeze, gusting_wind, radial_vortex, turbulence_noise.

    Speeds, amplitude and falloff must be nonnegative, period positive, and
    seed an integer. Gusts modulate the directed speed; turbulence adds three
    independently phased harmonic components to the directed base velocity.
    """
    if preset not in ('steady_breeze', 'gusting_wind', 'radial_vortex', 'turbulence_noise'):
        raise ValueError('unknown wind preset')
    p = _vector(position, 'position')
    origin = _vector(center, 'center')
    direction = _vector(direction, 'direction')
    scale = max(map(abs, direction))
    if scale == 0:
        raise ValueError('direction must be finite and nonzero')
    scaled = tuple(x / scale for x in direction)
    scaled_norm = math.hypot(*scaled)
    time = _number(time, 'time')
    speed = _number(speed, 'speed')
    amplitude = _number(amplitude, 'amplitude')
    period = _number(period, 'period')
    falloff = _number(falloff, 'falloff')
    if speed < 0 or amplitude < 0 or falloff < 0 or period <= 0:
        raise ValueError('speed, amplitude and falloff must be nonnegative and period positive')
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError('seed must be an integer')
    if preset == 'radial_vortex':
        norm = Fraction(scale) * Fraction(scaled_norm)
        return _vortex_velocity(direction, norm, p, origin, speed, falloff)

    axis = tuple(x / scaled_norm for x in scaled)
    if falloff:
        offsets = tuple(Fraction(x) - Fraction(c) for x, c in zip(p, origin))
        distance_scale = max(map(abs, offsets))
        if distance_scale:
            distance = distance_scale * Fraction(math.hypot(
                *(float(x / distance_scale) for x in offsets)))
        else:
            distance = 0
        attenuation = 1 / (1 + Fraction(falloff) * distance)
    else:
        attenuation = Fraction(1)

    # Keep each contribution wide through attenuation and addition. Even an
    # attenuation too small for a float may yield a representable velocity.
    base = tuple(Fraction(speed) * Fraction(v) for v in axis)
    if preset == 'gusting_wind':
        gust = Fraction(amplitude) * Fraction(_harmonic(seed, 0, _angles(p, time, period)))
        velocity = tuple((b + gust * Fraction(v)) * attenuation for b, v in zip(base, axis))
    elif preset == 'turbulence_noise':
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
