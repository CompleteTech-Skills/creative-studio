"""Offline rectangular gobo placement against Camera3D's finite frustum.

Coordinates are canonical Y-up world meters, with the camera looking along
local -Z. This module checks geometry only; it does not import Blender,
select lights, configure Cycles or verify rendered shadows.
"""
from fractions import Fraction
import math

import numpy as np

import camera3d_math


_POSITION_RTOL = Fraction(8 * math.ulp(1.))
_PROJECTION_RTOL = Fraction(2 * math.ulp(1.))
_HALF_SUBNORMAL_STEP = Fraction(math.ulp(0.)) / 2
_CONTACT_RTOL = Fraction(1, 10**12)


def _exact_vector(values):
    return np.array([Fraction(float(value)) for value in values])


def _exact_projection(matrix):
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('camera3d requires finite 4x4 matrix')
    projection = np.array([_exact_vector(row) for row in matrix])
    # Rescaling for a float determinant can erase an entire column.
    # Expand along the last row, which has just one nonzero Camera3D entry.
    determinant = 0
    for column, value in enumerate(projection[3]):
        if value:
            a, b, c = np.delete(projection[:3], column, axis=1)
            determinant += (-1)**(3 + column) * value * (a @ np.cross(b, c))
    if not determinant:
        raise ValueError('camera3d matrix is singular')
    return projection


def _decimal_offset(center, translation):
    # Preserve integers exactly. At large magnitudes a float can print
    # as a different integer that rounds back to the same float.
    def decimal(value):
        value = float(value)
        return Fraction(value) if value.is_integer() else Fraction(str(value))

    return np.array([decimal(c) - decimal(t) if t else Fraction(float(c))
                     for c, t in zip(center, translation)])


def _exact_inverse_rotation(rotation):
    # Invert the stored 3x3 matrix exactly, including any rounding in its
    # entries. The columns of the adjugate are cross products of the rows.
    a, b, c = map(_exact_vector, rotation)
    adjugate = np.column_stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)))
    return adjugate / (a @ adjugate[:, 0])


def _expand_side_plane(plane, error_weights, axis):
    # A Camera3D side distance is D = a*x + b*depth + c (or use y),
    # with depth = -z >= 0 in the finite frustum. The lateral error is
    # e*|a*x|. Bound it at the cut, not at potentially very long endpoints:
    # |a*x| <= |D| + |b|*depth + |c|. For D < 0, moving e*|D| to
    # the other side leaves (1-e)*D plus a linear allowance in depth.
    e = error_weights[axis] / abs(plane[axis]) if plane[axis] else 0
    depth_error, offset_error = error_weights[2:]
    expanded = (1 - e) * plane
    expanded[2] -= depth_error + e * abs(plane[2])
    expanded[3] += offset_error + e * abs(plane[3])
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
    counts as an intersection. For translated positions, also accept contact
    in their round-trip decimal representation if the stored coordinates
    agree to 1e-12 relative to the camera-space plane terms.
    Where projection rounding exceeds 1e-12 of a side-plane coefficient,
    use the stored plane with ordinary relative precision.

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
    half_edges = np.stack((u, v))
    scales = np.max(np.abs(half_edges), axis=1)
    if np.any(scales == 0):
        raise ValueError('blocker half-edges must be nonzero and perpendicular')
    # Measure the angle at unit scale so squaring the components is safe.
    directions = half_edges / scales[:, None]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    if abs(float(directions[0] @ directions[1])) > 1e-9:
        raise ValueError('blocker half-edges must be nonzero and perpendicular')

    with np.errstate(over='ignore', invalid='ignore'):
        world = camera3d_math._matrix(world_matrix, rigid=True)
        matrix = np.asarray(projection_matrix, dtype=float)
        projection = _exact_projection(matrix)
        clips = None if clip_distances is None else _validate_clips(clip_distances, matrix)

    # A long half-edge can nearly cancel the center or push a corner beyond
    # float range. Keep the transform exact from subtraction through clipping.
    inverse_rotation = _exact_inverse_rotation(world[:3, :3])
    translation = world[:3, 3]
    camera_center = inverse_rotation @ (_exact_vector(center) - _exact_vector(translation))
    camera_u = inverse_rotation @ _exact_vector(u)
    camera_v = inverse_rotation @ _exact_vector(v)

    corners = [camera_center - camera_u - camera_v,
               camera_center + camera_u - camera_v,
               camera_center + camera_u + camera_v,
               camera_center - camera_u + camera_v]
    polygon = [np.r_[corner, 1] for corner in corners]

    result = _intersects(polygon, projection, clips, _POSITION_RTOL)
    if result is True:
        return True

    # A decimal contact such as 57 - 56.99 = .01 can fall just outside
    # after conversion to binary. Require both a decimal contact and
    # a locally small gap. A world-coordinate ULP can span the frustum.
    if translation.any():
        shift = inverse_rotation @ _decimal_offset(center, translation) - camera_center
        if shift.any():
            decimal_polygon = [np.r_[corner + shift, 1] for corner in corners]
            close = _intersects(polygon, projection, clips, _CONTACT_RTOL)
            decimal_contact = _intersects(decimal_polygon, projection, clips, _POSITION_RTOL)
            # Either miss rules out the fallback, leaving the original
            # result intact. Two hits can resolve an uncertain first pass.
            if close is not False and decimal_contact is not False:
                result = None if close is None or decimal_contact is None else True

    if result is None:
        raise ValueError('ambiguous depth; supply original clip_distances')
    return result


def _intersects(polygon, projection, clip_distances, position_rtol):
    """Return True for contact, False for a miss, or None for uncertain depth."""
    # Sutherland-Hodgman clipping works in homogeneous coordinates because each
    # of x+w, w-x, y+w, w-y, z+w and w-z is linear along an edge.
    w = projection[3]
    for axis in range(3):
        row = projection[axis]
        # Camera3D rounds each coefficient during construction. Scaling
        # into the subnormal range can add another half-step in the same direction.
        coefficient_error = np.array([
            _PROJECTION_RTOL * abs(value) + _HALF_SUBNORMAL_STEP if value else 0
            for value in row])
        for sign in (1, -1):
            if not polygon:
                return False

            # Combine the projection rows first so shared terms cancel (in
            # particular at the far plane), then bound error along this normal.
            plane = w + sign * row
            if axis == 2 and clip_distances is not None:
                # Use camera-space metres directly: -z - near and z + far.
                near, far = clip_distances
                plane = _exact_vector([0., 0., -sign, -near if sign == 1 else far])
            plane_magnitude = np.abs(plane)
            error_weights = position_rtol * plane_magnitude
            if axis != 2:
                # A subnormal half-step can span a large part of the image.
                # Fall back to the stored plane's relative precision in that
                # case. Check the combined terms so a shift cancelling w
                # cannot introduce a large allowance either.
                error_weights += np.where(coefficient_error <= _CONTACT_RTOL * plane_magnitude,
                                          coefficient_error, _PROJECTION_RTOL * plane_magnitude)
                # Use the same bound for classification and interpolation.
                plane = _expand_side_plane(plane, error_weights, axis)
            elif clip_distances is None:
                error_weights += coefficient_error

            distances = [plane @ point for point in polygon]
            if axis == 2:
                # A rounded far plane can give every vertex the same distance
                # but different uncertainties. Any reliable overlap suffices.
                ambiguous = False
                definite_overlap = False
                for i, point in enumerate(polygon):
                    magnitude = np.abs(point)
                    tolerance = error_weights @ magnitude
                    if abs(distances[i]) <= tolerance:
                        distances[i] = 0
                        if (clip_distances is None
                                and coefficient_error @ magnitude > _CONTACT_RTOL * (plane_magnitude @ magnitude)):
                            ambiguous = True
                            continue
                    if distances[i] >= 0:
                        definite_overlap = True
                if ambiguous and not definite_overlap:
                    return None

            clipped = []
            previous = polygon[-1]
            prev_distance = distances[-1]
            for current, distance in zip(polygon, distances):
                if (distance >= 0) != (prev_distance >= 0):
                    fraction = prev_distance / (prev_distance - distance)
                    clipped.append(previous + fraction * (current - previous))
                if distance >= 0:
                    clipped.append(current)
                previous, prev_distance = current, distance
            polygon = clipped
    return bool(polygon)
