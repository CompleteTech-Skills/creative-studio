"""Seeded plane fitting for point positions already expressed in meters.

Pass ``model3d_ply.read_ply(...).mesh.positions`` and, optionally, its
``attributes.get('NORMAL')``. PLY does not record units; callers must convert
them first. The plane equation is ``normal @ position + offset = 0``.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PlaneFit:
    normal: np.ndarray
    offset: float
    inlier_mask: np.ndarray
    residuals: dict[str, float]


def _real_array(value, message):
    try:
        # Type inference on mixed sequences can round integers before we
        # even request float64. Keep the original scalars for validation.
        array = np.asarray(value, dtype=None if isinstance(value, np.ndarray) else object)
        if np.iscomplexobj(array):
            raise ValueError(message)
        if array.dtype.kind == 'O':
            # Unbox scalar arrays before both conversion and validation.
            # Do not let NumPy coerce nested or nonscalar cells to floats.
            array = array.copy()
            for index, item in enumerate(array.flat):
                if isinstance(item, np.ndarray) and item.ndim == 0:
                    item = item[()]
                    array.flat[index] = item
                if isinstance(item, np.ndarray) or np.iscomplexobj(item):
                    raise ValueError(message)
        converted = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None

    # NumPy mixed comparisons round the integer too. Compare Python ints
    # and floats instead, including at the signed and unsigned limits.
    if array.dtype.kind in 'iu' and array.dtype.itemsize >= 8:
        large = array[np.abs(converted) >= 2**53]
        lossy = any(int(item) != float(item) for item in large)
    elif array.dtype.kind == 'O':
        lossy = any(
            (isinstance(item, (int, np.integer)) and int(item) != float(stored))
            or (isinstance(item, np.longdouble) and item != stored)
            for item, stored in zip(array.flat, converted.flat)
        )
    else:
        lossy = array.dtype.kind == 'f' and array.dtype.itemsize > 8 and not np.array_equal(array, converted)
    if lossy:
        raise ValueError('insufficient precision to represent input as float64')
    return converted


def _working_coordinates(points_m):
    # A difference projected onto a unit normal is bounded by 2*sqrt(3)
    # times the largest coordinate. Reserve three bits for the sum of two
    # such projections and enough for reductions over the whole cloud.
    exponent = math.frexp(np.abs(points_m).max())[1]
    headroom = 3 + len(points_m).bit_length()
    shift = exponent + headroom - np.finfo(float).maxexp
    if shift <= 0:
        return points_m, 1.

    # A common power of two preserves angles and singular value ratios.
    meters_per_unit = math.ldexp(1., shift)
    points = points_m / meters_per_unit
    if not np.array_equal(points * meters_per_unit, points_m):
        raise ValueError('insufficient precision to scale positions')
    return points, meters_per_unit


def _rms(distances):
    # Scale before squaring so even the sum of squares stays in range.
    peak = distances.max()
    if peak == 0:
        return 0.
    return float(peak * np.sqrt(np.mean((distances / peak) ** 2)))


def fit_plane(positions, *, threshold_m=0.01, iterations=500, seed=0, normals=None):
    """Fit one plane using bounded RANSAC followed by orthogonal least squares.

    Each of ``iterations`` samples is attempted once, including degenerate
    samples. Discard candidates whose membership or inlier distances
    disagree when checked from the median of their provisional inliers.
    Maximize inlier count, breaking ties by squared distance. The
    returned mask and absolute-distance statistics describe the refined plane.
    Normals orient the result by their inlier sum; if absent or inconclusive,
    the largest-magnitude component of the normal is made positive.
    Integer and extended floating-point values in positions, normals and
    threshold_m must be exactly representable as float64.
    Raises ValueError for invalid inputs, a degenerate fit, or loss of
    precision when scaling positions or restoring the global equation.
    The equation's mask must match exactly and its distances must agree
    within 1e-12 relative plus the smaller of 1e-10 m and 1e-7 times the
    threshold.
    """
    points_m = _real_array(positions, 'positions must be a finite N x 3 array with N >= 3')
    if (points_m.ndim != 2 or points_m.shape[1:] != (3,) or len(points_m) < 3
            or not np.isfinite(points_m).all()):
        raise ValueError('positions must be a finite N x 3 array with N >= 3')
    if isinstance(threshold_m, (bool, np.bool_)) or not np.isscalar(threshold_m):
        raise ValueError('threshold_m must be finite and positive')
    threshold_m = float(_real_array(threshold_m, 'threshold_m must be finite and positive'))
    if not math.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError('threshold_m must be finite and positive')
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= 100000:
        raise ValueError('iterations must be an integer from 1 to 100000')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if normals is not None:
        normals = _real_array(normals, 'normals must be a finite N x 3 array')
        if normals.shape != points_m.shape or not np.isfinite(normals).all():
            raise ValueError('normals must be a finite N x 3 array')

    points, meters_per_unit = _working_coordinates(points_m)
    threshold = threshold_m / meters_per_unit
    distance_atol = min(1e-10, threshold_m * 1e-7) / meters_per_unit
    rng = np.random.default_rng(seed)
    best_mask = None
    best_score = (0, -math.inf)
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        u, v = b - a, c - a
        # Scale each edge by a power of two to keep the cross product
        # in range without rounding away differences between directions.
        u = np.ldexp(u, -math.frexp(np.abs(u).max())[1])
        v = np.ldexp(v, -math.frexp(np.abs(v).max())[1])
        cross = np.cross(u, v)
        length = math.hypot(*cross)
        if not math.isfinite(length) or length <= math.hypot(*u) * math.hypot(*v) * 1e-12:
            continue
        normal = cross / length
        distances = np.abs((points - a) @ normal)
        mask = distances <= threshold
        count = int(mask.sum())
        if count < 3 or count < best_score[0]:
            continue
        # At equal counts RMS orders candidates like squared distance.
        score = (count, -_rms(distances[mask]))
        if score <= best_score:
            continue

        # Subtracting a distant sample can collapse distinct patch points.
        # Check the same plane near its voters before trusting either the
        # count or the tie breaker. Use an order statistic to avoid averaging
        # widely separated coordinates for an even number of voters.
        middle = count // 2
        origin = np.partition(points[mask], middle, axis=0)[middle]
        checked = np.abs((points - origin) @ normal + (origin - a) @ normal)
        if (not np.array_equal(checked <= threshold, mask)
                or not np.allclose(checked[mask], distances[mask], rtol=1e-12, atol=distance_atol)):
            continue
        best_score, best_mask = score, mask
    if best_mask is None or best_score[0] < 3:
        raise ValueError('no non-collinear plane found')

    # A distant outlier used as the origin can round away the patch geometry.
    anchor = points[np.argmax(best_mask)]
    centered = points - anchor
    inliers = centered[best_mask]
    centroid = inliers.mean(axis=0)
    _, singular, vh = np.linalg.svd(inliers - centroid, full_matrices=False)
    if singular[0] == 0 or singular[1] <= singular[0] * 1e-12:
        raise ValueError('plane inliers are collinear')
    normal = vh[-1]
    distances = np.abs((centered - centroid) @ normal)
    mask = distances <= threshold
    if np.count_nonzero(mask) < 3:
        raise ValueError('refined plane has fewer than three inliers')
    if not np.array_equal(mask, best_mask):
        final_inliers = points[mask] - points[np.argmax(mask)]
        singular = np.linalg.svd(final_inliers - final_inliers.mean(axis=0), compute_uv=False)
        if singular[0] == 0 or singular[1] <= singular[0] * 1e-12:
            raise ValueError('plane inliers are collinear')
    alignment = tolerance = 0.
    if normals is not None:
        votes = normals[mask]
        scale = np.max(np.abs(votes))
        if scale > 0:
            # A common scale prevents overflow without changing relative weights.
            votes /= scale
            total = [math.fsum(column) for column in votes.T]
            alignment = math.fsum(component * value for component, value in zip(normal, total))
            # Allow for rounding in scaling, summation and the dot product,
            # measured against the vote magnitudes before cancellation.
            tolerance = 8 * np.finfo(float).eps * np.abs(votes).sum()
    if abs(alignment) <= tolerance:
        alignment = normal[np.argmax(np.abs(normal))]
    if alignment < 0:
        normal = -normal
    offset = -float(np.dot(normal, (anchor + centroid) * meters_per_unit))
    # Restoring the anchor or evaluating the equation at large coordinates
    # can lose a displacement that was significant in the local frame.
    equation_distances = np.abs(points_m @ normal + offset)
    scaled_distances = equation_distances / meters_per_unit
    if (not np.isfinite(equation_distances).all()
            or not np.array_equal(equation_distances <= threshold_m, mask)
            or not np.allclose(scaled_distances, distances, rtol=1e-12,
                               atol=distance_atol)):
        raise ValueError('insufficient precision to represent the refined plane in global coordinates')
    values = equation_distances[mask]
    residuals = {'mean': float(scaled_distances[mask].mean() * meters_per_unit), 'rms': _rms(values),
                 'p95': float(np.percentile(values, 95)), 'max': float(values.max())}
    return PlaneFit(normal, offset, mask, residuals)

@dataclass(frozen=True)
class CylinderFit:
    """Cylinder parameters in meter-space coordinates."""
    axis_origin: np.ndarray
    axis_dir: np.ndarray
    radius_m: float
    height_interval_m: tuple[float, float]
    inlier_mask: np.ndarray


def fit_cylinder(positions, *, threshold_m=0.01, iterations=500, seed=0, normals=None):
    """Fit a general cylinder with seeded normal-pair RANSAC.

    Positions and normals are finite N x 3 meter-space arrays. Signed radius
    handles inward bore and outward boss normals; returned radius is positive.
    The axis sign is canonicalized for repeatable output.
    """
    points_m = _real_array(positions, 'positions must be a finite N x 3 array with N >= 6')
    if points_m.ndim != 2 or points_m.shape[1:] != (3,) or not np.isfinite(points_m).all():
        raise ValueError('positions must be a finite N x 3 array')
    if len(points_m) < 6:
        raise ValueError('positions have insufficient cylinder support (N >= 6)')
    if normals is None:
        raise ValueError('normals must be supplied as a finite N x 3 array')
    normal_values = _real_array(normals, 'normals must be a finite N x 3 array')
    if normal_values.shape != points_m.shape or not np.isfinite(normal_values).all():
        raise ValueError('normals must be a finite N x 3 array')
    normal_scale = np.max(np.abs(normal_values), axis=1)
    if np.any(normal_scale == 0):
        raise ValueError('normals must have nonzero length')
    normal_values = normal_values / normal_scale[:, None]
    normal_values /= np.linalg.norm(normal_values, axis=1)[:, None]
    if isinstance(threshold_m, (bool, np.bool_)) or not np.isscalar(threshold_m):
        raise ValueError('threshold_m must be finite and positive')
    threshold_m = float(_real_array(threshold_m, 'threshold_m must be finite and positive'))
    if not math.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError('threshold_m must be finite and positive')
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= 100000:
        raise ValueError('iterations must be an integer from 1 to 100000')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    anchor = points_m[0].copy()
    local = points_m - anchor
    scale = float(np.max(np.abs(local)))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('cylinder points have insufficient spatial support')
    points = local / scale
    threshold = threshold_m / scale

    def basis(axis):
        axis = axis / np.linalg.norm(axis)
        ref = np.eye(3)[int(np.argmin(np.abs(axis)))]
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u)
        return u, np.cross(axis, u)

    def solve(indices, axis):
        u, v = basis(axis)
        q = np.column_stack((points[indices] @ u, points[indices] @ v))
        nr = np.column_stack((normal_values[indices] @ u, normal_values[indices] @ v))
        matrix = np.zeros((2 * len(indices), 3))
        matrix[0::2, 0] = 1.; matrix[1::2, 1] = 1.
        matrix[0::2, 2] = nr[:, 0]; matrix[1::2, 2] = nr[:, 1]
        if np.linalg.matrix_rank(matrix, tol=1e-10) < 3:
            return None
        coefficients = np.linalg.lstsq(matrix, q.reshape(-1), rcond=None)[0]
        center = coefficients[0] * u + coefficients[1] * v
        radius = abs(float(coefficients[2]))
        if not math.isfinite(radius) or radius <= 1e-10:
            return None
        relative = points - np.outer(points @ axis, axis) - center
        distances = np.abs(np.linalg.norm(relative, axis=1) - radius)
        return center, radius, distances

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        i, j = rng.choice(len(points), 2, replace=False)
        cross = np.cross(normal_values[i], normal_values[j])
        length = np.linalg.norm(cross)
        if length <= 1e-4:
            continue
        axis = cross / length
        candidate = solve([i, j], axis)
        if candidate is None:
            continue
        distances = candidate[2]
        mask = distances <= threshold
        count = int(mask.sum())
        if count >= 6:
            score = (count, -float(np.mean(distances[mask] ** 2)))
            if best is None or score > best[0]:
                best = (score, axis, mask)
    if best is None:
        raise ValueError('no well-conditioned cylinder hypothesis has sufficient support')
    _, axis, mask = best
    for _ in range(8):
        covariance = normal_values[mask].T @ normal_values[mask]
        _, singular, vh = np.linalg.svd(covariance)
        if singular[0] <= 0 or singular[1] <= singular[0] * 1e-8:
            raise ValueError('cylinder normals are nearly parallel or ill-conditioned')
        axis = vh[-1]
        candidate = solve(np.flatnonzero(mask), axis)
        if candidate is None:
            raise ValueError('cylinder inliers are ill-conditioned')
        updated = candidate[2] <= threshold
        if int(updated.sum()) < 6:
            raise ValueError('refined cylinder has insufficient support')
        if np.array_equal(updated, mask):
            mask = updated
            break
        mask = updated
    else:
        raise ValueError('cylinder refinement did not stabilize')
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis
    candidate = solve(np.flatnonzero(mask), axis)
    if candidate is None:
        raise ValueError('refined cylinder is ill-conditioned')
    center, radius, distances = candidate
    mask = distances <= threshold
    if int(mask.sum()) < 6:
        raise ValueError('refined cylinder has insufficient support')
    projections = points @ axis
    low, high = float(projections[mask].min()), float(projections[mask].max())
    midpoint = (low + high) / 2
    axis_origin = anchor + scale * (center + midpoint * axis)
    interval = ((low - midpoint) * scale, (high - midpoint) * scale)
    radius_m = radius * scale
    if not np.isfinite(axis_origin).all() or not math.isfinite(radius_m):
        raise ValueError('cylinder result cannot be represented in global coordinates')
    return CylinderFit(axis_origin, axis, radius_m, interval, mask)
