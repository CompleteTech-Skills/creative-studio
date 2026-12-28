"""Analytical photographic exposure and direct point-light illuminance.

Coordinates are world-space metres. Each light is a mapping with
``position_world`` (three coordinates) and ``candela`` (a nonnegative,
constant luminous intensity). This model excludes occlusion, area sources,
directional photometry, environment light and indirect illumination.
"""
import math


def _number(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(value) or (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f'Invalid {name}')
    return value


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'{name} must have three finite coordinates')
    return tuple(_number(item, name) for item in value)


def ev100_from_camera(f_stop, shutter_s, iso):
    """Return log2(N² / t * 100 / ISO), without rounding camera inputs."""
    aperture = _number(f_stop, 'f_stop', positive=True)
    shutter = _number(shutter_s, 'shutter_s', positive=True)
    sensitivity = _number(iso, 'iso', positive=True)
    return 2 * math.log2(aperture) - math.log2(shutter) + math.log2(100) - math.log2(sensitivity)


def exposure_compensation_factor(ev100):
    """Return the linear multiplier 2**(-EV100), not exposure in stops."""
    ev = _number(ev100, 'ev100')
    try:
        result = 2.0 ** -ev
    except OverflowError as exc:
        raise ValueError('exposure multiplier is out of range') from exc
    if result == 0:
        raise ValueError('exposure multiplier is out of range')
    return result


def incident_lux_meter(lights, point_world, normal_world):
    """Return direct illuminance in lux at a point with a nonzero normal.

    Each contribution is candela * max(0, cos(theta)) / distance_m**2.
    The normal need not be unit length. Inputs are validated even for lights
    behind the surface; a light at the measured point is undefined.
    """
    point = _vector(point_world, 'point_world')
    normal = _vector(normal_world, 'normal_world')
    length = math.hypot(*normal)
    if not math.isfinite(length) or length == 0:
        raise ValueError('normal_world must be finite and nonzero')
    normal = tuple(component / length for component in normal)
    contributions = []
    for light in lights:
        if not isinstance(light, dict) or 'position_world' not in light or 'candela' not in light:
            raise ValueError('each light needs position_world and candela')
        position = _vector(light['position_world'], 'position_world')
        intensity = _number(light['candela'], 'candela', nonnegative=True)
        direction = tuple(a - b for a, b in zip(position, point))
        distance = math.hypot(*direction)
        if not math.isfinite(distance) or distance == 0:
            raise ValueError('light distance must be finite and nonzero')
        cosine = max(0.0, math.fsum(n * (d / distance) for n, d in zip(normal, direction)))
        try:
            contribution = (intensity / distance) / distance * cosine
        except OverflowError as exc:
            raise ValueError('light contribution is out of range') from exc
        if not math.isfinite(contribution):
            raise ValueError('light contribution is out of range')
        contributions.append(contribution)
    try:
        return math.fsum(sorted(contributions))
    except OverflowError as exc:
        raise ValueError('total illuminance is out of range') from exc
