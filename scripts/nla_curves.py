"""Scalar cubic F-curves over explicit (time, value) points.

These functions operate on numeric points, independent of timeline documents.
They do not extrapolate. Handles are returned as (left, right) pairs per key.
"""
import math

import numpy as np

from animation3d_math import _bounded, bezier
from rig_errors import RigError, require


def _points(value, count=None):
    try:
        points = _bounded(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RigError('ANIMATION_CURVE', 'Expected finite numeric (time, value) points.') from exc
    require(points.ndim == 2 and points.shape[1] == 2 and
            (len(points) == count if count is not None else len(points) >= 2),
            'ANIMATION_CURVE', 'Expected (time, value) points.')
    return points


def evaluate_bezier(points, time):
    """Evaluate a single cubic at time within its strictly increasing span.

    Time controls may cross if the cubic time derivative is still nonnegative;
    a genuinely reversed portion is rejected. Endpoints are returned exactly.
    """
    p = _points(points, 4)
    try:
        t = _bounded(time)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RigError('ANIMATION_CURVE', 'Expected a finite scalar time.') from exc
    require(t.ndim == 0, 'ANIMATION_CURVE', 'Expected a finite scalar time.')
    t = float(t)
    start, end = p[0, 0], p[3, 0]
    require(start < end and start <= t <= end, 'ANIMATION_CURVE',
            'Time must lie within a positive curve span.')
    # The derivative / 3 is a quadratic Bezier with these three controls.
    d0, d1, d2 = np.diff(p[:, 0])
    a, b = d0 - 2*d1 + d2, 2*(d1-d0)
    minimum = min(d0, d2)
    if a > 0:
        vertex = -b/(2*a)
        if 0 < vertex < 1:
            minimum = min(minimum, (a*vertex+b)*vertex+d0)
    require(minimum >= 0, 'ANIMATION_CURVE', 'Bezier time reverses direction.')
    if t == start:
        return float(p[0, 1])
    if t == end:
        return float(p[3, 1])
    # Translate time before evaluating to avoid losing small offsets at large times.
    x1, x2 = (p[1, 0]-start)/(end-start), (p[2, 0]-start)/(end-start)
    target = (t-start)/(end-start)
    low, high, u = 0.0, 1.0, target
    for _ in range(100):
        v = 1-u
        x = 3*v*v*u*x1 + 3*v*u*u*x2 + u*u*u
        if x == target:
            break
        if x < target:
            low = u
        else:
            high = u
        derivative = 3*(v*v*x1 + 2*v*u*(x2-x1) + u*u*(1-x2))
        candidate = u - (x-target)/derivative if derivative > 0 else math.nan
        # A bisection step guarantees progress even when Newton hugs a boundary.
        if not low + (high-low)*0.05 < candidate < high - (high-low)*0.05:
            candidate = (low+high)/2
        if candidate == u:
            break
        u = candidate
    return float(bezier(p[0, 1], p[1, 1], p[2, 1], p[3, 1], u))


def compute_auto_clamped_handles(keys):
    """Return left/right cubic handles for strictly ordered scalar keys.

    Interior Catmull-Rom slopes use the secant over both neighboring keys,
    capped at three times each adjacent secant. Flat segments and extrema
    have horizontal tangents. Endpoints use their adjacent secants.
    """
    p = _points(keys)
    times, values = p[:, 0], p[:, 1]
    widths = np.diff(times)
    require((widths > 0).all(), 'ANIMATION_CURVE', 'Key times must strictly increase.')
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        slopes = np.diff(values)/widths
        require(np.isfinite(slopes).all(), 'ANIMATION_CURVE', 'Key slopes must be finite.')
        tangents = [float(slopes[0])]
        for i in range(1, len(p)-1):
            before, after = float(slopes[i-1]), float(slopes[i])
            if before == 0 or after == 0 or (before < 0) != (after < 0):
                tangents.append(0.0)
            else:
                # Weighted form avoids overflow in the two-key difference.
                ratio = widths[i-1]/(widths[i-1]+widths[i])
                slope = before*ratio + after*(1-ratio)
                tangents.append(math.copysign(min(abs(slope), 3*abs(before), 3*abs(after)), slope))
        tangents.append(float(slopes[-1]))
        result = []
        for i, (time, value) in enumerate(p):
            left_width = widths[i-1]/3 if i else 0.0
            right_width = widths[i]/3 if i < len(widths) else 0.0
            result.append(((float(time-left_width), float(value-tangents[i]*left_width)),
                           (float(time+right_width), float(value+tangents[i]*right_width))))
    return result
