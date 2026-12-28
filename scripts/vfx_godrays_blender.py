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


def blocker_intersects_frustum(center, half_u, half_v, world_matrix, projection_matrix):
    """Return whether a finite rectangular blocker touches the camera frustum.

    ``center`` and the two perpendicular, nonzero half-edge vectors are in
    world space. ``world_matrix`` is the evaluated rigid Camera3D camera
    transform and ``projection_matrix`` its OpenGL-depth projection. Clip the
    entire rectangle against all six homogeneous clip planes before any
    perspective divide. Boundary contact, including a single point or edge,
    counts as an intersection; consequently it is not cleanly outside.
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
            normal = plane[:3] @ inverse_rotation
            translation_error = np.abs(normal) @ world_error
            # Camera3D's depth coefficients round during construction (sum,
            # difference, division and optional scaling). Allow four unit
            # roundoffs before row cancellation. The w row is exact. Bound
            # camera-space input rounding using the combined plane terms.
            eps = np.finfo(float).eps
            error_weights = eps * (2 * np.abs(projection[axis]) + 8 * np.abs(plane))

            def plane_distance(point):
                distance = exact_plane @ point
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
