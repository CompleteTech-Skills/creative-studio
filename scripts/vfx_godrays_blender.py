"""Offline rectangular gobo placement against Camera3D's finite frustum.

Coordinates are canonical Y-up world meters, with the camera looking along
local -Z. This module checks geometry only; it does not import Blender,
select lights, configure Cycles or verify rendered shadows.
"""
from fractions import Fraction
import math

import numpy as np

import camera3d_math


def _exact_vector(values):
    return np.array([Fraction(float(value)) for value in values])


def _expand_side_plane(plane, error_weights, translation_error):
    # A Camera3D side distance is D = a*x + b*depth + c (or use y),
    # with depth = -z >= 0 in the finite frustum. The lateral error is
    # e*|a*x|. Bound it at the cut, not at potentially very long endpoints:
    # |a*x| <= |D| + |b|*depth + |c|. For D < 0, moving e*|D| to
    # the other side leaves (1-e)*D plus a linear allowance in depth.
    e = Fraction(float(10 * np.finfo(float).eps))  # 8 for position, 2 for projection
    depth_error, offset_error = _exact_vector(error_weights[2:])
    expanded = (1 - e) * plane
    expanded[2] -= depth_error + e * abs(plane[2])
    expanded[3] += offset_error + e * abs(plane[3]) + Fraction(float(translation_error))
    return expanded


def _validate_clips(distances, projection):
    try:
        near, far = distances
        near, far = float(near), float(far)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('expected near and far clip distances') from exc
    if not 0 < near < far < math.inf:
        raise ValueError('expected finite positive near < far clip distances')

    # Check the Camera3D depth rows up to a positive homogeneous scale.
    span = far - near
    if projection[3, 2] < 0:
        scale = -projection[3, 2]
        rows = [[0, 0, -(far + near)/span, -2*far*near/span], [0, 0, -1, 0]]
    else:
        scale = projection[3, 3]
        rows = [[0, 0, -2/span, -(far + near)/span], [0, 0, 0, 1]]
    if scale <= 0 or not np.allclose(projection[2:], np.array(rows) * scale,
                                     rtol=4*np.finfo(float).eps, atol=0):
        raise ValueError('clip distances do not match the projection')
    return near, far


def blocker_intersects_frustum(center, half_u, half_v, world_matrix, projection_matrix,
                               *, clip_distances=None):
    """Return whether a finite rectangular blocker touches the camera frustum.

    ``center`` and the two perpendicular, nonzero half-edge vectors are in
    world space. ``world_matrix`` is the evaluated rigid Camera3D camera
    transform and ``projection_matrix`` its OpenGL-depth projection. Clip the
    entire rectangle against all six homogeneous clip planes before any
    perspective divide. Boundary contact, including a single point or edge,
    counts as an intersection; consequently it is not cleanly outside.

    Supply the original Camera3D (near_clip_m, far_clip_m) as
    ``clip_distances`` to avoid cancellation in the depth planes. If the
    matrix alone loses more than 1e-12 relative depth precision and the
    result depends on that uncertainty, raise ValueError.
    """
    def vector(value):
        try:
            result = np.asarray(value, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('blocker vectors must be finite 3-vectors') from exc
        if result.shape != (3,) or not np.isfinite(result).all():
            raise ValueError('blocker vectors must be finite 3-vectors')
        return result

    center, u, v = (vector(value) for value in (center, half_u, half_v))
    with np.errstate(over='ignore', invalid='ignore'):
        unorm, vnorm = np.linalg.norm(u), np.linalg.norm(v)
        if (not np.isfinite(unorm) or not np.isfinite(vnorm) or unorm == 0 or vnorm == 0
                or abs(float(np.dot(u / unorm, v / vnorm))) > 1e-9):
            raise ValueError('blocker half-edges must be nonzero and perpendicular')
        world = camera3d_math._matrix(world_matrix, rigid=True)
        projection = camera3d_math._matrix(projection_matrix)
        if clip_distances is not None:
            near, far = _validate_clips(clip_distances, projection)
        # Subtract translation before rotating and projecting so that large
        # world coordinates do not cancel in the projection matrix product.
        inverse_rotation = np.linalg.inv(world[:3, :3])
        translation = world[:3, 3]
        camera_center = inverse_rotation @ (center - translation)
        # Each stored coordinate can differ from its intended value by half
        # a unit in the last place, even when subtraction itself is exact.
        world_error = np.array([.5 * (math.ulp(c) + math.ulp(t))
                                for c, t in zip(center, translation)])
        camera_u, camera_v = inverse_rotation @ u, inverse_rotation @ v
        if not np.isfinite([camera_center, camera_u, camera_v]).all():
            raise ValueError('blocker projection must be finite')

        # For this small polygon, keep the camera-space values exact through
        # corner construction and every cut. A long edge can lose a small
        # offset at its endpoints or amplify rounding at the next plane.
        camera_center = _exact_vector(camera_center)
        camera_u, camera_v = _exact_vector(camera_u), _exact_vector(camera_v)
        corners = [camera_center - camera_u - camera_v,
                   camera_center + camera_u - camera_v,
                   camera_center + camera_u + camera_v,
                   camera_center - camera_u + camera_v]
        polygon = [np.r_[corner, 1] for corner in corners]
        try:
            projected = np.asarray(polygon, dtype=float) @ projection.T
        except OverflowError as exc:
            raise ValueError('blocker projection must be finite') from exc
    if not np.isfinite(projected).all():
        raise ValueError('blocker projection must be finite')

    # Sutherland-Hodgman clipping works in homogeneous coordinates because each
    # of x+w, w-x, y+w, w-y, z+w and w-z is linear along an edge.
    for axis in range(3):
        for sign in (1, -1):
            if not polygon:
                return False

            # Combine the projection rows first so shared terms cancel (in
            # particular at the far plane), then bound error along this normal.
            plane = projection[3] + sign * projection[axis]
            exact_plane = _exact_vector(projection[3]) + sign * _exact_vector(projection[axis])
            if axis == 2 and clip_distances is not None:
                # Use camera-space metres directly: -z - near and z + far.
                plane = np.array([0., 0., -sign, -near if sign == 1 else far])
                exact_plane = _exact_vector(plane)
            normal = plane[:3] @ inverse_rotation
            translation_error = np.abs(normal) @ world_error
            eps = np.finfo(float).eps
            error_weights = 8 * eps * np.abs(plane)
            if axis != 2 or clip_distances is None:
                coefficient_error = 2 * eps * np.abs(projection[axis])
                error_weights += coefficient_error

            # After the side cuts, only the deepest point matters for near
            # rejection and the shallowest for far rejection. A crossing
            # polygon can have ambiguous vertices but a definite overlap.
            if axis == 2 and clip_distances is None:
                best = max(polygon, key=lambda point: exact_plane @ point)
                magnitude = np.abs(best.astype(float))
                uncertainty = coefficient_error @ magnitude
                if (uncertainty > 1e-12 * (np.abs(plane) @ magnitude)
                        and abs(exact_plane @ best) <= translation_error + error_weights @ magnitude):
                    raise ValueError('ambiguous depth; supply original clip_distances')

            # Use the same outward bound for classification and interpolation
            # so a crossing retains its allowance at the next plane.
            if axis != 2:
                exact_plane = _expand_side_plane(exact_plane, error_weights, translation_error)

            def plane_distance(point):
                distance = exact_plane @ point
                if axis != 2:
                    return distance
                tolerance = translation_error + error_weights @ np.abs(point.astype(float))
                return 0 if abs(distance) <= tolerance else distance

            clipped = []
            previous = polygon[-1]
            prev_distance = plane_distance(previous)
            for current in polygon:
                distance = plane_distance(current)
                if (distance >= 0) != (prev_distance >= 0):
                    fraction = prev_distance / (prev_distance - distance)
                    clipped.append(previous + fraction * (current - previous))
                if distance >= 0:
                    clipped.append(current)
                previous, prev_distance = current, distance
            polygon = clipped
    return bool(polygon)
