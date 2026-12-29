"""Offline cable centerline sampling in canonical Y-up meters.

This is a numerical reference, not a Geometry Nodes graph or a mesh.
"""
import math

MAX_SAMPLES = 4097
MAX_COORDINATE = 1e9
MIN_SPAN = 1e-9
MAX_SAG_RATIO = 1000
MIN_SAG_RATIO = 1e-15


def _number(value, name):
    try:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError
        return float(value)
    except (ValueError, OverflowError):
        raise ValueError(f'{name} must be a finite number') from None


def _anchor(value):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError('anchor must contain three coordinates')
    result = [_number(v, 'coordinate') for v in value]
    if any(abs(v) > MAX_COORDINATE for v in result):
        raise ValueError('coordinate exceeds bounds')
    return result


def cable_sweep(start, end, sag, samples):
    """Return (positions, u) for an equal-height span with midpoint sag.

    Positions are lists of XYZ floats, evenly spaced horizontally from start
    to end. u is normalized cumulative *polyline* distance, not analytic arc
    length. Both anchors are retained exactly. Samples include the endpoints.
    Inputs are finite, coordinates bounded by 1e9 meters, horizontal span at
    least 1e-9 meters, and 2..4097 samples. Positive sag/span must be between
    1e-15 and 1000 inclusive and representable at the anchor height. Requests
    whose horizontal steps or normalized distances collapse are rejected.
    """
    start, end = _anchor(start), _anchor(end)
    sag = _number(sag, 'sag')
    if type(samples) is not int or not 2 <= samples <= MAX_SAMPLES:
        raise ValueError('samples must be an integer from 2 to 4097')
    dx, dz = end[0] - start[0], end[2] - start[2]
    span = math.hypot(dx, dz)
    if start[1] != end[1] or span < MIN_SPAN:
        raise ValueError('anchors must have equal height and a nonzero horizontal span')
    if sag < 0:
        raise ValueError('sag must be nonnegative')
    ratio = sag / span
    if sag and (ratio < MIN_SAG_RATIO or ratio > MAX_SAG_RATIO or start[1] - sag == start[1]):
        raise ValueError('sag is outside representable bounds')

    if sag:
        # q = span/(2a); sag/span = sinh(q/2)^2/q. This is
        # monotonic for q > 0. Bisection is bounded and avoids cancellation
        # in cosh(q)-1 for shallow sags.
        low, high = 0.0, 16.0
        for _ in range(128):
            q = (low + high) / 2
            if math.sinh(q / 2) ** 2 / q < ratio:
                low = q
            else:
                high = q
        q = (low + high) / 2
        denominator = math.sinh(q / 2)

    points = [start]
    for i in range(1, samples - 1):
        t = i / (samples - 1)
        if sag:
            relative = math.sinh(q * (t - .5)) / denominator
            y = start[1] - sag * (1 - relative * relative)
        else:
            y = start[1]
        points.append([start[0] + dx * t, y, start[2] + dz * t])
    points.append(end)
    if any(a[0] == b[0] and a[2] == b[2] for a, b in zip(points, points[1:])):
        raise ValueError('sampled horizontal steps collapse at this precision')
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    if any(length == 0 for length in lengths):
        raise ValueError('sampled points collapse at this precision')
    total = math.fsum(lengths)
    cumulative = 0.0
    u = [0.0]
    for length in lengths[:-1]:
        cumulative += length
        u.append(cumulative / total)
    u.append(1.0)
    if any(a >= b for a, b in zip(u, u[1:])):
        raise ValueError('sampled distances collapse at this precision')
    return points, u
