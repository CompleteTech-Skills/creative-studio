"""Bounded moving-least-squares signed distance field for oriented points.

``evaluate_mls_field`` samples an inclusive, axis-aligned uniform grid in
input coordinates. Normals are normalized; their direction determines the
sign. A compact radius query selects points and a Gaussian weights their
signed tangent-plane distances. Samples without neighbors are NaN, including
outside the scanned surface; zero is reserved for an actual field value.
This stage neither estimates normals nor produces a mesh.
"""
from collections import Counter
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


def _within_radius(position, point, radius):
    # Float denominators are powers of two. Scale to a common integer grid
    # before subtraction so even a tiny offset survives cancellation or rounding.
    ratios = [x.as_integer_ratio() for x in (*position, *point, radius)]
    scale = max(d for _, d in ratios)
    x, y, z, px, py, pz, r = (n * (scale // d) for n, d in ratios)
    return (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2 <= r ** 2


def _range_safe_projection(position, point, normal, scale, scaled_norm, radius):
    """Project using product exponents before dividing by the normal's norm."""
    products = []
    for x, p, n in zip(position, point, normal):
        if n:
            xn, xd = float(x).as_integer_ratio()
            pn, pd = float(p).as_integer_ratio()
            dd = max(xd, pd)
            dn = xn * (dd // xd) - pn * (dd // pd)
            nn, nd = float(n).as_integer_ratio()
            products.append((dn * nn, -(dd.bit_length() + nd.bit_length() - 2)))
    if not products:
        return 0.0
    exponent = min(e for _, e in products)
    total = sum(m << (e - exponent) for m, e in products)
    if total == 0:
        return 0.0
    bits = abs(total).bit_length()
    mantissa = total / (1 << bits)
    sm, se = math.frexp(scale)
    fraction, shift = math.frexp(mantissa / (sm * scaled_norm))
    power = exponent + bits - se + shift
    # The exact projection cannot exceed the accepted radius. Compare before
    # restoring the exponent, since rounding the norm can overflow ldexp.
    limit_fraction, limit_power = math.frexp(radius)
    if (power, abs(fraction)) > (limit_power, limit_fraction):
        return math.copysign(radius, fraction)
    return math.ldexp(fraction, power)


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
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        point_bins = (points - bounds[0]) / radius
        grid_extent = (bounds[1] - bounds[0]) / radius
    if (not np.isfinite(point_bins).all() or not np.isfinite(grid_extent).all()
            or np.any(np.abs(point_bins) > 1e12) or np.any(grid_extent > 1e12)):
        raise ValueError('coordinate range is too large relative to radius')
    bins = {}
    for i, key in enumerate(np.floor(point_bins).astype(np.int64)):
        bins.setdefault(tuple(key), []).append(i)
    axes = [np.linspace(bounds[0, i], bounds[1, i], shape[i]) for i in range(3)]
    # Generate bin keys using the exact coordinates that evaluation will use.
    axis_bins = [np.floor((axis - bounds[0, i]) / radius).astype(np.int64)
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
        weights = np.exp(-4.0 * distance2[inside])
        selected = np.asarray(candidates)[inside]
        selected_displacement = displacement[inside]
        # Keep three-term sums well below overflow. For extreme rows, align
        # product exponents before summing, also avoiding premature rounding
        # when several subnormal products contribute to a distance.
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
        for i in np.flatnonzero(fallback):
            j = selected[i]
            signed[i] = _range_safe_projection(position, points[j], original_normals[j],
                                               scale[j], scaled_norms[j], radius)
        magnitude = np.max(np.abs(signed))
        if magnitude == 0:
            field[index] = 0.0
        elif np.any(signed > 0) and np.any(signed < 0):
            # Exact products and accumulation keep small terms when large
            # weighted distances cancel, including across the float range.
            exact_weights = [Fraction.from_float(float(w)) for w in weights]
            total = sum((w * Fraction.from_float(float(d))
                         for w, d in zip(exact_weights, signed)), Fraction())
            field[index] = float(total / sum(exact_weights, Fraction()))
        else:
            scaled = signed / magnitude
            mean = np.dot(weights / weights.sum(), scaled)
            field[index] = np.clip(mean, scaled.min(), scaled.max()) * magnitude
    return field
