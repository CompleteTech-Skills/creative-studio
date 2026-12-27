"""Linear receiver-plane caustics from already traced rays.

Coordinates and bounds use the same caller-selected length unit. The receiver
axes are orthonormal, and bounds give (u_min, u_max, v_min, v_max). Rows run
from v_min to v_max and columns from u_min to u_max. Intensities are flux per
unit receiver area; no display scaling is performed.
"""
import math

MAX_SAMPLES = 1_000_000
MAX_DIMENSION = 2048
MAX_PIXELS = 1_048_576


def _vector(value, size, name):
    try:
        result = tuple(float(x) for x in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must contain finite numbers') from exc
    if len(result) != size or not all(math.isfinite(x) for x in result):
        raise ValueError(f'{name} must contain {size} finite numbers')
    return result


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def caustic_map(origins, directions, weights, *, plane_origin, axis_u, axis_v,
                bounds, resolution, wrap=False):
    """Splat forward ray flux with bilinear weights onto a rectangular plane.

    Inputs are equally sized sequences of 3D origins, nonzero 3D directions,
    and nonnegative flux weights. The rectangular receiver includes its edges.
    With wrap=True, hits anywhere on the infinite plane wrap periodically in
    both axes; otherwise off-rectangle hits are counted as outside. A ray with
    t=0 is a hit. Parallel, backward and outside flux are reported separately.
    Edge splats clamp without wrapping, preserving the entire hit flux.
    Return a dict with intensity (rows), hit_flux, missed_flux and texel_area.
    Reject invalid or unrepresentable numerical inputs with ValueError.
    """
    try:
        count = len(origins)
        if count > MAX_SAMPLES or len(directions) != count or len(weights) != count:
            raise ValueError('ray counts must match and stay within the sample limit')
        width, height = resolution
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid ray counts or resolution') from exc
    if (type(width) is not int or type(height) is not int or
            not 1 <= width <= MAX_DIMENSION or not 1 <= height <= MAX_DIMENSION or
            width * height > MAX_PIXELS or type(wrap) is not bool):
        raise ValueError('invalid resolution or wrap')
    origin = _vector(plane_origin, 3, 'plane_origin')
    u = _vector(axis_u, 3, 'axis_u')
    v = _vector(axis_v, 3, 'axis_v')
    if not (math.isclose(_dot(u, u), 1, rel_tol=0, abs_tol=1e-12) and
            math.isclose(_dot(v, v), 1, rel_tol=0, abs_tol=1e-12) and
            math.isclose(_dot(u, v), 0, abs_tol=1e-12)):
        raise ValueError('receiver axes must be orthonormal')
    normal = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    u0, u1, v0, v1 = _vector(bounds, 4, 'bounds')
    du, dv = u1-u0, v1-v0
    area = (du / width) * (dv / height)
    if not (math.isfinite(du) and math.isfinite(dv) and du > 0 and dv > 0 and
            math.isfinite(area) and area > 0):
        raise ValueError('receiver area must be finite and positive')
    grid = [[0.0] * width for _ in range(height)]
    missed = {'parallel': 0.0, 'backward': 0.0, 'outside': 0.0}
    hit = 0.0
    for raw_o, raw_d, raw_w in zip(origins, directions, weights):
        o = _vector(raw_o, 3, 'origin')
        d = _vector(raw_d, 3, 'direction')
        try:
            weight = float(raw_w)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('weight must be finite and nonnegative') from exc
        if not math.isfinite(weight) or weight < 0 or not any(d):
            raise ValueError('invalid ray direction or weight')
        denom = _dot(d, normal)
        delta = tuple(a-b for a, b in zip(origin, o))
        numer = _dot(delta, normal)
        if not math.isfinite(denom) or not math.isfinite(numer):
            raise ValueError('unrepresentable intersection')
        if denom == 0:
            missed['parallel'] += weight
            continue
        t = numer / denom
        if not math.isfinite(t):
            raise ValueError('unrepresentable intersection')
        if t < 0:
            missed['backward'] += weight
            continue
        point = tuple(o[i] + t*d[i] - origin[i] for i in range(3))
        x, y = _dot(point, u), _dot(point, v)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError('unrepresentable intersection')
        if not wrap and not (u0 <= x <= u1 and v0 <= y <= v1):
            missed['outside'] += weight
            continue
        if wrap:
            x, y = x - u0, y - v0
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError('unrepresentable wrapped coordinate')
            x %= du
            y %= dv
        else:
            x -= u0
            y -= v0
        sx, sy = x / du * width - .5, y / dv * height - .5
        ix, iy = math.floor(sx), math.floor(sy)
        fx, fy = sx-ix, sy-iy
        for row, wy in ((iy, 1-fy), (iy+1, fy)):
            for col, wx in ((ix, 1-fx), (ix+1, fx)):
                rr = row % height if wrap else min(max(row, 0), height-1)
                cc = col % width if wrap else min(max(col, 0), width-1)
                grid[rr][cc] += weight * wx * wy / area
        hit += weight
    if not all(math.isfinite(x) for row in grid for x in row) or not all(
            math.isfinite(x) for x in (hit, *missed.values())):
        raise ValueError('flux or intensity exceeds numeric range')
    return {'intensity': grid, 'hit_flux': hit, 'missed_flux': missed, 'texel_area': area}
