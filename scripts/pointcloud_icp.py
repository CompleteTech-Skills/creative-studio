"""Deterministic trimmed point-to-point and point-to-plane rigid ICP.

``register`` maps source to target using column-vector homogeneous transforms.
Coordinates are finite and limited to 1e6 in magnitude, with at most 100,000
points per cloud. Correspondence search uses fixed-size blocks, not an N x M
allocation. ICP is local and needs sufficient overlap and a suitable start.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ICPResult:
    transform: object
    inlier_ratio: float
    converged: bool
    rmse_history: tuple


def _nearest(source, target):
    """Return nearest target indices and squared distances; first index wins ties."""
    import numpy as np

    indices = np.empty(len(source), dtype=np.int64)
    distances = np.empty(len(source), dtype=np.float64)
    for start in range(0, len(source), 256):
        chunk = source[start:start + 256]
        best = np.full(len(chunk), np.inf)
        chosen = np.zeros(len(chunk), dtype=np.int64)
        for offset in range(0, len(target), 256):
            delta = chunk[:, None, :] - target[None, offset:offset + 256, :]
            squared = np.einsum('ijk,ijk->ij', delta, delta)
            local = np.argmin(squared, axis=1)
            values = squared[np.arange(len(chunk)), local]
            better = values < best
            best[better] = values[better]
            chosen[better] = offset + local[better]
        indices[start:start + len(chunk)] = chosen
        distances[start:start + len(chunk)] = best
    return indices, distances


def _rotation_increment(vector):
    """Return the proper rotation represented by a rotation vector."""
    import numpy as np

    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        # The second-order term keeps the matrix orthogonal to floating point
        # accuracy for the tiny updates at the end of ICP.
        skew = np.array([[0.0, -vector[2], vector[1]],
                         [vector[2], 0.0, -vector[0]],
                         [-vector[1], vector[0], 0.0]])
        return np.eye(3) + skew + 0.5 * (skew @ skew)
    axis = vector / angle
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _point_to_plane_update(points, matches, normals):
    """Estimate a centered linearized six degree of freedom update."""
    import numpy as np

    center = points.mean(axis=0)
    relative = points - center
    # n . (w x p + v) = (p x n) . w + n . v
    jacobian = np.column_stack((np.cross(relative, normals), normals))
    residual = np.einsum('ij,ij->i', normals, matches - points)

    # Scale columns before rank detection and solving. Rotation and translation
    # have different units, and this prevents cloud scale from deciding whether
    # a geometrically observable degree of freedom is discarded.
    scales = np.linalg.norm(jacobian, axis=0)
    if not np.isfinite(scales).all() or np.any(scales == 0):
        raise ValueError('underconstrained point-to-plane correspondences')
    scaled = jacobian / scales
    solution, _, rank, _ = np.linalg.lstsq(scaled, residual, rcond=1e-12)
    if rank < 6:
        raise ValueError('underconstrained point-to-plane correspondences')
    return solution / scales, center


def register(source, target, *, initial_transform=None, trim_quantile=1.0,
             max_iterations=100, tolerance=1e-9, point_to_plane=False,
             target_normals=None):
    """Align source to target and return transform, inlier ratio and RMSE history.

    Each iteration keeps floor(trim_quantile * source count) smallest squared
    distances (source order breaks ties), fits an SE(3) update, and records the
    post-update RMSE of those fixed pairs. Convergence means consecutive RMSEs
    differ by at most tolerance; reaching the iteration limit is not convergence.
    Degenerate (less than rank two) point-to-point correspondences raise
    ValueError. Point-to-plane mode requires explicit target normals and raises
    ValueError when the selected matches cannot observe all six pose degrees
    of freedom.
    """
    import numpy as np

    def reject_complex(value):
        array = np.asarray(value)
        if (np.iscomplexobj(array) or
                (array.dtype.kind == 'O' and
                 any(isinstance(item, (complex, np.complexfloating)) for item in array.flat))):
            raise ValueError('complex values are not supported')
        return array

    def real_array(value):
        return np.asarray(reject_complex(value), dtype=np.float64)

    def cloud(value, name):
        try:
            array = real_array(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'{name} must be a numeric Nx3 array') from exc
        if (array.ndim != 2 or array.shape[1] != 3 or not 3 <= len(array) <= 100000
                or not np.isfinite(array).all() or np.any(np.abs(array) > 1e6)):
            raise ValueError(f'{name} must contain 3 to 100000 finite bounded 3D points')
        return array

    source = cloud(source, 'source')
    target = cloud(target, 'target')
    if not isinstance(point_to_plane, bool):
        raise ValueError('point_to_plane must be a boolean')
    if point_to_plane:
        if target_normals is None:
            raise ValueError('target_normals are required for point-to-plane registration')
        try:
            normals = real_array(target_normals)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('target_normals must be a finite numeric Nx3 array') from exc
        if (normals.shape != target.shape or not np.isfinite(normals).all()
                or np.any(np.abs(normals) > 1e6)):
            raise ValueError('target_normals must match target and contain finite bounded 3D vectors')
        lengths = np.linalg.norm(normals, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
            raise ValueError('target_normals must be nonzero finite vectors')
        normals = normals / lengths[:, None]
    elif target_normals is not None:
        raise ValueError('target_normals require point_to_plane=True')
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 10000:
        raise ValueError('max_iterations must be an integer in [1, 10000]')
    try:
        trim_quantile = float(reject_complex(trim_quantile))
        tolerance = float(reject_complex(tolerance))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid trim_quantile or tolerance') from exc
    if not math.isfinite(trim_quantile) or not 0 < trim_quantile <= 1:
        raise ValueError('trim_quantile must be in (0, 1]')
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be finite and nonnegative')
    count = math.floor(trim_quantile * len(source))
    if count < 3:
        raise ValueError('trimming must retain at least three points')
    if initial_transform is None:
        transform = np.eye(4)
    else:
        try:
            transform = real_array(initial_transform).copy()
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('initial_transform must be a rigid 4x4 matrix') from exc
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-10)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), rtol=0, atol=1e-10)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, rtol=0, atol=1e-10)
                or np.any(np.abs(transform[:3, 3]) > 1e6)):
            raise ValueError('initial_transform must be a bounded proper rigid 4x4 matrix')
        # Accepted roundoff in the homogeneous row must not affect composition.
        transform[3] = [0, 0, 0, 1]

    history = []
    converged = False
    for _ in range(max_iterations):
        moved = source @ transform[:3, :3].T + transform[:3, 3]
        indices, squared = _nearest(moved, target)
        selected = np.argsort(squared, kind='stable')[:count]
        a, b = source[selected], target[indices[selected]]
        if point_to_plane:
            matched_normals = normals[indices[selected]]
            moved_selected = moved[selected]
            update, center = _point_to_plane_update(moved_selected, b, matched_normals)
            rotation = _rotation_increment(update[:3])
            translation = center - rotation @ center + update[3:]
            transform[:3, :3] = rotation @ transform[:3, :3]
            transform[:3, 3] = rotation @ transform[:3, 3] + translation
            residual_points = (moved_selected - center) @ rotation.T + center + update[3:] - b
            residual = np.einsum('ij,ij->i', matched_normals, residual_points)
            rmse = float(np.sqrt(np.mean(residual * residual)))
        else:
            # Fit the absolute pose from the original points. Applying the current
            # pose first can round a short line into a triangle at large offsets.
            local_a, local_b = a - a[0], b - b[0]
            center_a, center_b = local_a.mean(axis=0), local_b.mean(axis=0)
            covariance = (local_a - center_a).T @ (local_b - center_b)
            u, singular, vt = np.linalg.svd(covariance)
            if singular[0] == 0 or singular[1] <= singular[0] * 1e-12:
                raise ValueError('degenerate correspondences cannot determine a rigid rotation')
            correction = np.eye(3)
            correction[2, 2] = np.linalg.det(vt.T @ u.T)
            rotation = vt.T @ correction @ u.T
            translation = (b[0] - rotation @ a[0]) + (center_b - rotation @ center_a)
            transform[:3, :3], transform[:3, 3] = rotation, translation
            residual = a @ rotation.T + translation - b
            rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        history.append(rmse)
        if len(history) > 1 and abs(history[-2] - rmse) <= tolerance:
            converged = True
            break
    return ICPResult(transform, count / len(source), converged, tuple(history))
