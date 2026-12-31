"""Parametric OpenCAD character hardware meshes in canonical meters.

The wheel hub is centered at the origin, with its axle along +Y and its
wheel face in XZ. The attachment frame is a local-to-axle column-vector
transform suitable for binding at a caller's bone origin.
"""
import math

import numpy as np

from rig_models import Mesh


MAX_SEGMENTS = 2048
MAX_TREADS = 256
MAX_VERTICES = 100_000


def articulated_wheel_hub(radius_m, width_m, bore_diameter_m, rim_height_m,
                          tread_depth_m, *, tread_count=24, segments=96):
    """Return a connected wheel mesh and identity axle attachment frame.

    Dimensions are meters. ``radius_m`` is the tire support radius;
    tread blocks project by ``tread_depth_m`` beyond that radius. The cross section has raised
    side rims and an open through bore. ``segments`` is the angular resolution
    and must provide at least four samples per tread.
    """
    def finite_positive(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value > 0)

    if not all(finite_positive(value) for value in
               (radius_m, width_m, bore_diameter_m, rim_height_m, tread_depth_m)):
        raise ValueError('wheel dimensions must be positive and finite')
    if type(tread_count) is not int or not 4 <= tread_count <= MAX_TREADS:
        raise ValueError('tread_count must be an integer from 4 through 256')
    if (type(segments) is not int or segments < 16 or segments > MAX_SEGMENTS
            or segments < 4 * tread_count or segments % tread_count):
        raise ValueError('segments must be bounded, divisible by tread_count, and at least four per tread')

    bore_radius = bore_diameter_m / 2
    rim_radius = radius_m * 0.62
    half_width = width_m / 2
    if (bore_diameter_m >= radius_m or bore_radius >= rim_radius or rim_height_m >= radius_m - rim_radius
            or tread_depth_m >= radius_m * 0.25 or rim_height_m >= half_width
            or width_m <= 2 * rim_height_m):
        raise ValueError('bore, rim, wall, or tread dimensions are impossible')

    # A single closed annular section avoids coincident caps. Revolving it
    # yields a genus-one shell with a continuous bore wall.
    inner_rim = rim_radius
    raised_rim = rim_radius + rim_height_m
    tread_inner = radius_m
    profile = (
        (bore_radius, -half_width),
        (inner_rim, -half_width),
        (raised_rim, -half_width),
        (raised_rim, -half_width + rim_height_m),
        (tread_inner, -half_width + rim_height_m),
        (tread_inner, half_width - rim_height_m),
        (raised_rim, half_width - rim_height_m),
        (raised_rim, half_width),
        (inner_rim, half_width),
        (bore_radius, half_width),
    )
    ring_count = len(profile)
    vertex_count = ring_count * segments
    triangle_count = 2 * ring_count * segments
    if vertex_count > MAX_VERTICES:
        raise ValueError('wheel mesh exceeds vertex limit')

    # scene3d_geometry.revolve validates a static profile and is the shared
    # revolution path for ordinary lathed surfaces. This mesh uses a custom
    # indexed loft because tread height varies with angular position; a static
    # revolution profile cannot express that connected relief geometry.
    positions = np.empty((vertex_count, 3), dtype=np.float64)
    triangles = np.empty((triangle_count, 3), dtype=np.int64)
    block = segments // tread_count
    raised_samples = max(1, block // 2)
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        x, z = math.cos(angle), -math.sin(angle)
        relief = tread_depth_m if i % block < raised_samples else 0.0
        for j, (radius, y) in enumerate(profile):
            if j in (4, 5):
                radius += relief
            positions[j * segments + i] = (radius * x, y, radius * z)

    face = 0
    for j in range(ring_count):
        jn = (j + 1) % ring_count
        for i in range(segments):
            inext = (i + 1) % segments
            a, b = j * segments + i, j * segments + inext
            c, d = jn * segments + i, jn * segments + inext
            triangles[face:face + 2] = ((a, d, b), (a, c, d))
            face += 2

    points = positions[triangles]
    volume6 = float(np.einsum('ij,ij->i', points[:, 0],
                              np.cross(points[:, 1], points[:, 2])).sum())
    if volume6 < 0:
        triangles[:, [1, 2]] = triangles[:, [2, 1]]
    mesh = Mesh(id='articulated-wheel-hub', name='articulated-wheel-hub',
                positions=positions, triangles=triangles)
    return {'mesh': mesh, 'attachment_transform': np.eye(4, dtype=np.float64)}
