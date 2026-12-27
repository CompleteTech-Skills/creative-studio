"""Deterministic, approximate Kelvin wake height on a world-space XZ grid.

This is a stylized steady-state interference model, not a hydrodynamic solver.
Each sample describes a stern position (x, z) in meters, heading in radians
from +X toward +Z, speed in m/s and time in seconds. Multiple samples are
combined with time-normalized trapezoidal weights; they are not advected or
propagated in time. A single sample represents one steady wake. The result is
a height offset in meters, with no periodic boundary conditions.
"""
import math

import numpy as np

_GRAVITY = 9.81
_KELVIN_ANGLE = math.asin(1.0 / 3.0)


def wake_height(x, z, samples):
    """Return wake offsets at broadcastable finite X and Z coordinates.

    Samples are mappings with ``time``, ``position``, ``heading`` and ``speed``.
    Times must be finite and strictly increasing; speeds must be nonnegative.
    Translated and rotated coordinates, sample spacing and wake lengths
    must be representable.
    Empty samples produce a zero field. Inputs are never modified.
    """
    x, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(z, dtype=float))
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(z)):
        raise ValueError('Grid coordinates must be finite')
    track = []
    for sample in samples:
        try:
            t = float(sample['time'])
            px, pz = (float(v) for v in sample['position'])
            heading = float(sample['heading'])
            speed = float(sample['speed'])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid wake sample') from exc
        if not all(math.isfinite(v) for v in (t, px, pz, heading, speed)) or speed < 0:
            raise ValueError('Wake sample values must be finite and speed nonnegative')
        if track and t <= track[-1][0]:
            raise ValueError('Sample times must be strictly increasing')
        track.append((t, px, pz, heading, speed))

    result = np.zeros(x.shape, dtype=float)
    if not track:
        return result
    if len(track) == 1:
        weights = [1.0]
    else:
        times = np.array([row[0] for row in track])
        with np.errstate(over='ignore'):
            intervals = np.diff(times)
            duration = times[-1] - times[0]
        if not np.all(np.isfinite(intervals)) or not math.isfinite(duration):
            raise ValueError('Sample spacing must be finite')
        weights = np.empty(len(track))
        weights[0], weights[-1] = intervals[0] / duration / 2, intervals[-1] / duration / 2
        weights[1:-1] = (intervals[:-1] / duration + intervals[1:] / duration) / 2

    for weight, (_, px, pz, heading, speed) in zip(weights, track):
        if speed == 0:
            continue
        with np.errstate(over='ignore', invalid='ignore'):
            dx, dz = x - px, z - pz
            c, s = math.cos(heading), math.sin(heading)
            aft = -(dx * c + dz * s)
            lateral = -dx * s + dz * c
        if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dz))
                and np.all(np.isfinite(aft)) and np.all(np.isfinite(lateral))):
            raise ValueError('Translated and rotated coordinates must be finite')
        angle = np.arctan2(np.abs(lateral), np.maximum(aft, 0))
        # Smoothstep to zero at the Kelvin angle and at the stern.
        u = np.clip((_KELVIN_ANGLE - angle) / math.radians(3), 0, 1)
        envelope = u * u * (3 - 2 * u) * (aft > 0)
        length = max((speed / _GRAVITY) * speed, 1e-6)
        if not math.isfinite(length):
            raise ValueError('Wake length must be finite')
        # An unrepresentably large distance in wavelengths means complete decay.
        with np.errstate(over='ignore', under='ignore'):
            scaled_distance = np.maximum(aft, 0) / length
            envelope *= -np.expm1(-scaled_distance)
            envelope *= np.exp(-scaled_distance / 80)

        active = envelope > 0
        if not np.any(active):
            continue
        phase = aft[active] / length
        # Distinct transverse and oblique components, symmetric about the track.
        waves = np.cos(phase) + 0.65 * np.cos(0.8 * phase + 1.4 * np.abs(lateral[active]) / length)
        result[active] += weight * min(0.04 * length, 1.0) * envelope[active] * waves
    return result
