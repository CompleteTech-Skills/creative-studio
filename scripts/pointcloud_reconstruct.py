"""Bounded moving-least-squares signed distance field for oriented points.

``evaluate_mls_field`` samples an inclusive, axis-aligned uniform grid in
input coordinates. Normals are normalized; their direction determines the
sign. A compact radius query selects points and a Gaussian weights their
signed tangent-plane distances. Samples without neighbors are NaN, including
outside the scanned surface; zero is reserved for an actual field value.
This stage neither estimates normals nor produces a mesh.
"""
from collections import Counter
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from itertools import product
import math
import operator

import numpy as np

MAX_POINTS = 200_000
MAX_AXIS = 128
MAX_WORK = 10_000_000
# The computed bin coordinates can round across a boundary. At the 1e12
# coordinate/radius limit their error is well below one bin, so two bins in
# each direction conservatively include every point within the radius.
_OFFSETS = tuple(product(range(-2, 3), repeat=3))


def _matrix_shape(value, rows=None):
    """Validate bounded materialized matrices before allocating a float copy."""
    if isinstance(value, np.ndarray):
        if (value.ndim != 2 or value.shape[1:] != (3,)
                or not 1 <= value.shape[0] <= MAX_POINTS
                or (rows is not None and value.shape[0] != rows)
                or value.dtype.kind not in 'fiu'):
            raise ValueError('invalid matrix shape or type')
        return value.shape[0]
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= MAX_POINTS:
        raise ValueError('invalid matrix shape or type')
    if rows is not None and len(value) != rows:
        raise ValueError('invalid matrix shape or type')
    for row in value:
        if isinstance(row, np.ndarray):
            if row.shape != (3,) or row.dtype.kind not in 'fiu':
                raise ValueError('invalid matrix shape or type')
        elif not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError('invalid matrix shape or type')
        for item in row:
            if not (type(item) in (int, float) or
                    isinstance(item, np.generic) and item.dtype.kind in 'fiu'):
                raise ValueError('invalid matrix shape or type')
    return len(value)


def _as_float64(value):
    # Preserve mixed sequence elements until after the precision check.
    source = np.asarray(value, dtype=None if isinstance(value, np.ndarray) else object)
    converted = np.asarray(source, dtype=np.float64)
    if source.dtype.kind in 'iu':
        # NumPy comparisons can round the integer operand to float64 too.
        large = source[np.abs(converted) >= 2**53]
        lossy = any(int(x) != float(x) for x in large)
    elif source.dtype.kind == 'O':
        lossy = any(
            (isinstance(x, (int, np.integer)) and int(x) != float(y))
            or (isinstance(x, np.longdouble) and x != y)
            for x, y in zip(source.flat, converted.flat)
        )
    else:
        lossy = source.dtype.itemsize > 8 and not np.array_equal(source, converted)
    if lossy:
        raise ValueError('input cannot be represented exactly as float64')
    return converted


def _integer_grid(values):
    # Float denominators are powers of two, so the largest is a common multiple.
    ratios = [x.as_integer_ratio() for x in values]
    scale = max(d for _, d in ratios)
    return scale, tuple(n * (scale // d) for n, d in ratios)


def _grid_axis(lower, upper, count):
    if count == 1:
        return np.array([lower])
    # Rounding the step first can overshoot the endpoint for subnormal
    # spacing. Interpolate in integers and round each coordinate only once.
    scale, (lo, hi) = _integer_grid((lower, upper))
    intervals = count - 1
    denominator = scale * intervals
    return np.array([((intervals - i) * lo + i * hi) / denominator
                     for i in range(count)])


def _bin_coordinates(values, lower, radius):
    """Compute (values - lower) / radius even when the span exceeds float64."""
    with np.errstate(over='ignore'):
        offsets = values - lower
        overflow = np.isinf(offsets)
        offsets /= radius
        if overflow.any():
            # Opposite large coordinates can be halved exactly. Restore the
            # factor only after division so the intermediate span fits.
            origins = np.broadcast_to(lower, values.shape)
            half_span = values[overflow] * .5 - origins[overflow] * .5
            offsets[overflow] = (half_span / radius) * 2
    return offsets


def _offset(position, point, radius):
    scale, (x, y, z, px, py, pz, r) = _integer_grid((*position, *point, radius))
    return scale, (x - px, y - py, z - pz), r


def _within_radius(position, point, radius):
    _, (x, y, z), r = _offset(position, point, radius)
    return x**2 + y**2 + z**2 <= r**2


def _projection_parts(scale, offset, normal):
    """Return integers a, b for a signed projection of a / sqrt(b)."""
    # The normal's common denominator cancels when dividing by its length.
    _, (nx, ny, nz) = _integer_grid(normal)
    x, y, z = offset
    dot = x*nx + y*ny + z*nz
    return dot, scale**2 * (nx**2 + ny**2 + nz**2)


def _common_rational_mean(groups):
    """Return the exact mean if every distance has the same rational mean."""
    by_distance = {}
    for (distance2, r, divisor2), (dot, count) in groups.items():
        # A zero subtotal is rational even for an irrational normal length.
        root = math.isqrt(divisor2)
        if dot and root**2 != divisor2:
            return None
        # Each offset can use a different integer scale. Dividing by r²
        # cancels that scale without rounding distinct distances together.
        key = Fraction(distance2, r**2)
        total, size = by_distance.get(key, (Fraction(), 0))
        by_distance[key] = (total + Fraction(dot, root), size + count)

    means = (total / size for total, size in by_distance.values())
    common = next(means)
    return common if all(mean == common for mean in means) else None


def _precise_mean(position, points, normals, selected, radius):
    """Recompute the weighted mean before rounding any contribution to float."""
    # Combine equal factors in integers. Symmetric pairs cancel exactly, but
    # their weights still count in the denominator of the mean.
    groups = {}
    for j in selected:
        scale, offset, r = _offset(position, points[j], radius)
        dot, divisor2 = _projection_parts(scale, offset, normals[j])
        x, y, z = offset
        key = (x**2 + y**2 + z**2, r, divisor2)
        subtotal, count = groups.get(key, (0, 0))
        groups[key] = (subtotal + dot, count + 1)

    # Gaussian weights cancel when all distance groups have the same mean.
    # Round it once, since an interval cannot resolve an exact midpoint.
    common = _common_rational_mean(groups)
    if common is not None:
        return float(common)

    # Bound every operation outward. Decimal exp and sqrt round to nearest,
    # so their neighboring representable values enclose the exact result.
    # Only stop when both ends of the interval round to the same float.
    for precision in (48, 96, 192, 384, 672, 1344, 2688):
        floor = Context(prec=precision, rounding=ROUND_FLOOR)
        ceil = Context(prec=precision, rounding=ROUND_CEILING)
        with localcontext(floor):
            lo = den_lo = Decimal(0)
            for (distance2, r, divisor2), (dot, count) in groups.items():
                exponent_lo = Decimal(-4 * distance2) / Decimal(r**2)
                weight_lo = exponent_lo.exp().next_minus()
                root_hi = Decimal(divisor2).sqrt().next_plus()
                with localcontext(ceil):
                    exponent_hi = Decimal(-4 * distance2) / Decimal(r**2)
                    weight_hi = exponent_hi.exp().next_plus()
                    root_lo = Decimal(divisor2).sqrt().next_minus()
                if dot >= 0:
                    term_lo = weight_lo * dot / root_hi
                else:
                    term_lo = weight_hi * dot / root_lo
                lo += term_lo
                den_lo += weight_lo * count
        with localcontext(ceil):
            hi = den_hi = Decimal(0)
            for (distance2, r, divisor2), (dot, count) in groups.items():
                exponent_hi = Decimal(-4 * distance2) / Decimal(r**2)
                weight_hi = exponent_hi.exp().next_plus()
                root_lo = Decimal(divisor2).sqrt().next_minus()
                with localcontext(floor):
                    exponent_lo = Decimal(-4 * distance2) / Decimal(r**2)
                    weight_lo = exponent_lo.exp().next_minus()
                    root_hi = Decimal(divisor2).sqrt().next_plus()
                if dot >= 0:
                    term_hi = weight_hi * dot / root_lo
                else:
                    term_hi = weight_lo * dot / root_hi
                hi += term_hi
                den_hi += weight_hi * count
        with localcontext(floor):
            lower = lo / (den_hi if lo >= 0 else den_lo)
        with localcontext(ceil):
            upper = hi / (den_lo if hi >= 0 else den_hi)
        if float(lower) == float(upper):
            return float(lower)
    # Inputs can produce exact midpoint ties outside the rational case above.
    # At the precision limit use the center of the enclosing interval.
    with localcontext(Context(prec=2688)):
        return float((lower + upper) / 2)


def evaluate_mls_field(points, normals, bounds, shape, radius, *, max_work=MAX_WORK):
    """Return float64 values indexed [x, y, z]; unsupported values are NaN.

    ``bounds`` is (minimum, maximum), each a 3-vector; ``shape`` contains
    three counts, each 1..128. A singleton axis samples its minimum. Radius is
    positive, in the same units as points. Integer and extended precision
    inputs must be exactly representable as float64.

    The work limit charges one visit
    and 125 bin lookups per distinct grid bin in preflight and per sample
    in evaluation. Each candidate per sample costs one additional unit,
    even outside the spherical cutoff. The limit cannot exceed MAX_WORK.
    """
    try:
        x, y, z = shape
        shape = tuple(operator.index(axis) for axis in (x, y, z))
        max_work = operator.index(max_work)
    except (TypeError, ValueError):
        raise ValueError('shape and max_work must be integers') from None
    if (len(shape) != 3 or any(x < 1 or x > MAX_AXIS for x in shape)
            or max_work < 1 or max_work > MAX_WORK):
        raise ValueError('grid shape or work limit out of bounds')
    count = _matrix_shape(points)
    _matrix_shape(normals, count)
    _matrix_shape(bounds, 2)
    if isinstance(radius, np.ndarray) and radius.ndim == 0:
        radius = radius[()]
    if not isinstance(radius, (int, float, np.integer, np.floating)):
        raise ValueError('expected a real scalar radius')
    try:
        radius = float(_as_float64(radius))
        points = _as_float64(points)
        normals = _as_float64(normals)
        bounds = _as_float64(bounds)
    except (TypeError, OverflowError):
        raise ValueError('expected numeric points, normals, bounds and radius') from None
    if (not math.isfinite(radius) or radius <= 0 or points.ndim != 2
            or points.shape[1:] != (3,) or not 1 <= len(points) <= MAX_POINTS
            or normals.shape != points.shape or bounds.shape != (2, 3)
            or not np.isfinite(points).all() or not np.isfinite(normals).all()
            or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0])):
        raise ValueError('invalid oriented points, bounds or radius')
    # Scaling first avoids overflow and underflow when normalizing normals.
    scale = np.max(np.abs(normals), axis=1)
    if np.any(scale == 0):
        raise ValueError('normals must be nonzero')
    original_normals = normals
    normals = normals / scale[:, None]
    scaled_norms = np.linalg.norm(normals, axis=1)
    normals /= scaled_norms[:, None]
    tiny = np.finfo(float).tiny
    imprecise = np.any((original_normals != 0) & (np.abs(normals) < tiny), axis=1)

    # Binning relative to the lower grid corner avoids huge absolute keys.
    # Reject unrepresentable coordinate/radius ratios before integer conversion.
    point_bins = _bin_coordinates(points, bounds[0], radius)
    grid_extent = _bin_coordinates(bounds[1], bounds[0], radius)
    if (not np.isfinite(point_bins).all() or not np.isfinite(grid_extent).all()
            or np.any(np.abs(point_bins) > 1e12) or np.any(grid_extent > 1e12)):
        raise ValueError('coordinate range is too large relative to radius')
    bins = {}
    for i, key in enumerate(np.floor(point_bins).astype(np.int64)):
        bins.setdefault(tuple(key), []).append(i)
    axes = [_grid_axis(bounds[0, i], bounds[1, i], shape[i]) for i in range(3)]
    # Generate bin keys using the exact coordinates that evaluation will use.
    axis_bins = [np.floor(_bin_coordinates(axis, bounds[0, i], radius)).astype(np.int64)
                 for i, axis in enumerate(axes)]
    axis_counts = [Counter(axis) for axis in axis_bins]
    # Reserve both traversals before searching even the first neighborhood.
    distinct_bins = math.prod(len(counts) for counts in axis_counts)
    work = (distinct_bins + math.prod(shape)) * (1 + len(_OFFSETS))
    if work > max_work:
        raise ValueError('field evaluation exceeds work budget')
    for (x, nx), (y, ny), (z, nz) in product(*(c.items() for c in axis_counts)):
        candidates = sum(len(bins.get((x+dx, y+dy, z+dz), ())) for dx, dy, dz in _OFFSETS)
        work += nx * ny * nz * candidates
        if work > max_work:
            raise ValueError('field evaluation exceeds work budget')

    field = np.full(shape, np.nan, dtype=np.float64)
    for index in np.ndindex(shape):
        key = tuple(axis_bins[i][index[i]] for i in range(3))
        candidates = []
        for dx, dy, dz in _OFFSETS:
            candidates.extend(bins.get((key[0]+dx, key[1]+dy, key[2]+dz), ()))
        if not candidates:
            continue
        position = np.array([axes[i][index[i]] for i in range(3)])
        # An overflowing displacement exceeds every finite radius, so its
        # infinite distance safely excludes the candidate before projection.
        with np.errstate(over='ignore'):
            displacement = position - points[candidates]
        delta = displacement / radius
        distance2 = np.einsum('ij,ij->i', delta, delta)
        inside = distance2 <= 1.0
        # Resolve rounding on either side of the inclusive cutoff in input units.
        near = np.flatnonzero(np.abs(distance2 - 1.0) <= 8 * np.finfo(float).eps)
        for i in near:
            inside[i] = _within_radius(position, points[candidates[i]], radius)
        if not np.any(inside):
            continue
        selected = np.asarray(candidates)[inside]
        selected_displacement = displacement[inside]
        # Keep three-term sums below overflow and avoid rounding tiny
        # products individually when several contribute to one distance.
        unit = normals[selected]
        fallback = imprecise[selected]
        if radius > np.finfo(float).max / 4:
            fallback |= np.any(np.abs(selected_displacement) > np.finfo(float).max / 4, axis=1)
        with np.errstate(under='ignore'):
            products = selected_displacement * unit
        fallback |= np.any((selected_displacement != 0) & (unit != 0)
                           & (np.abs(products) < tiny), axis=1)
        # Opposing terms can hide rounding in either the subtraction or the
        # products, even when every individual value is in the normal range.
        fallback |= np.any(products > 0, axis=1) & np.any(products < 0, axis=1)
        products[fallback] = 0.
        signed = products.sum(axis=1)
        rounded_to_zero = False
        if fallback.any():
            with localcontext(Context(prec=48)):
                for i in np.flatnonzero(fallback):
                    j = selected[i]
                    factor, offset, _ = _offset(position, points[j], radius)
                    dot, divisor2 = _projection_parts(factor, offset, original_normals[j])
                    signed[i] = float(Decimal(dot) / Decimal(divisor2).sqrt())
                    # A finite-precision quotient can miss a rounding midpoint.
                    if dot and signed[i] == 0:
                        rounded_to_zero = True
                        break
        magnitude = np.max(np.abs(signed))
        if magnitude == 0 and not rounded_to_zero:
            field[index] = 0.0
            continue
        if (not rounded_to_zero and magnitude > tiny
                and not (np.any(signed > 0) and np.any(signed < 0))):
            weights = np.exp(-4.0 * distance2[inside])
            scaled = signed / magnitude
            mean = np.dot(weights / weights.sum(), scaled)
            value = np.clip(mean, scaled.min(), scaled.max()) * magnitude
            # Even a normal maximum can yield a subnormal weighted mean.
            if abs(value) > tiny:
                field[index] = value
                continue
        field[index] = _precise_mean(position, points, original_normals, selected, radius)
    return field


def extract_mls_surface(field, bounds, *, max_triangles=2_000_000):
    """Extract a validated indexed closed surface from an MLS grid.

    ``field`` is the [x, y, z] array returned by :func:`evaluate_mls_field`;
    unsupported samples remain NaN and are rejected when they touch the
    extracted surface. ``bounds`` are the inclusive grid-coordinate minimum
    and maximum passed to the field evaluator. The returned arrays contain
    world-coordinate vertices and consistently wound triangle indices.

    Color transfer is intentionally separate from geometry extraction.
    """
    from mesh_isosurface import extract_isosurface

    return extract_isosurface(field, bounds, level=0.0, max_triangles=max_triangles)
