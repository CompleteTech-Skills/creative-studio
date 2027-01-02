"""Indexed ISO metric screws, nuts and plain washers in canonical metres.

The washer dimensions d1 (bore), d2 (outside) and h (thickness) are from
ISO 7089:2000, Table 1. Screw dimensions d, dk, k, s and t are from
ISO 4762:2004, Table 1; nut dimensions s, m and d are from ISO 4032:2012,
Table 1. Tables are in millimetres. Meshes use metres and +Y. They omit
threads, tolerances, chamfers and manufacturing details; circular surfaces
are polygonal and socket/nut profiles are idealized. They do not certify
standard conformance.
"""
import math

import numpy as np

from rig_models import Mesh


_WASHER_MM = {
    'M3': (3.2, 7.0, 0.5),
    'M4': (4.3, 9.0, 0.8),
    'M6': (6.4, 12.0, 1.6),
    'M8': (8.4, 16.0, 1.6),
}

# ISO 4762:2004 Table 1: d, dk, k, s, t; ISO 4032:2012 Table 1: s, m, d.
# Values are millimetres. Threads, tolerance bands and chamfers are omitted.
_SCREW_MM = {'M3': (3, 5.5, 3, 2.5, 1.3), 'M4': (4, 7, 4, 3, 2),
             'M6': (6, 10, 6, 5, 3), 'M8': (8, 13, 8, 6, 4)}
_NUT_MM = {'M3': (5.5, 2.4, 3), 'M4': (7, 3.2, 4),
           'M6': (10, 5.2, 6), 'M8': (13, 6.8, 8)}


def _validate_fastener(size, resolution):
    if not isinstance(size, str) or size not in _SCREW_MM:
        raise ValueError('unsupported fastener size')
    if type(resolution) is not int or not 8 <= resolution <= 512:
        raise ValueError('resolution must be an integer from 8 to 512')


def _profile_ring(n, y, radius=None, flats=None):
    points = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        if flats is None:
            a = 2 * math.pi * i / n
            points[i] = (radius * math.cos(a), y, -radius * math.sin(a))
        else:
            per_side = n // 6
            side, step = divmod(i, per_side)
            a, b = side * math.pi / 3, (side + 1) * math.pi / 3
            r = flats / math.sqrt(3)
            x0, z0 = r * math.cos(a), -r * math.sin(a)
            x1, z1 = r * math.cos(b), -r * math.sin(b)
            f = step / per_side
            points[i] = (x0+(x1-x0)*f, y, z0+(z1-z0)*f)
    return points


def _wall(triangles, cursor, lower, upper, n, inward=False):
    for i in range(n):
        j = (i + 1) % n
        pair = ((lower+i, lower+j, upper+j), (lower+i, upper+j, upper+i))
        if inward:
            pair = tuple(tuple(reversed(face)) for face in pair)
        triangles[cursor:cursor+2] = pair
        cursor += 2
    return cursor


def socket_head_cap_screw(size, shank_length, *, resolution=64):
    """Create an unthreaded ISO 4762 screw in metres on +Y.

    ``shank_length`` is a positive length in metres, measured below the
    head. Circular profiles are polygonal and the recessed drive is a
    segmented hexagonal prism. Chamfers and threads are omitted.
    """
    _validate_fastener(size, resolution)
    if (isinstance(shank_length, bool) or not isinstance(shank_length, (int, float))
            or not math.isfinite(shank_length) or shank_length <= 0):
        raise ValueError('shank_length must be a positive finite number of metres')
    d, dk, k, s, t = _SCREW_MM[size]
    n, length = resolution * 6, float(shank_length)
    socket_floor_y = length + (k-t)/1000
    rings = (_profile_ring(n, 0, d/2000), _profile_ring(n, length, d/2000),
             _profile_ring(n, length, dk/2000),
             _profile_ring(n, length+k/1000, dk/2000),
             _profile_ring(n, socket_floor_y, flats=s/1000),
             _profile_ring(n, length+k/1000, flats=s/1000))
    positions = np.concatenate((*rings, np.array([[0, socket_floor_y, 0]], dtype=np.float64)))
    triangles = np.empty((12*n, 3), dtype=np.int64)
    cursor = 0
    cursor = _wall(triangles, cursor, 0, n, n)
    cursor = _wall(triangles, cursor, n, 2*n, n)
    cursor = _wall(triangles, cursor, 2*n, 3*n, n)
    for i in range(n):
        j = (i+1) % n
        triangles[cursor:cursor+2] = ((3*n+i, 3*n+j, 5*n+j),
                                      (3*n+i, 5*n+j, 5*n+i))
        cursor += 2
    cursor = _wall(triangles, cursor, 4*n, 5*n, n, inward=True)
    # Bottom of shank and floor of the recessed drive. A center fan avoids
    # zero-area triangles along the subdivided straight sides of the hexagon.
    for i in range(1, n-1):
        triangles[cursor] = (0, i+1, i)
        cursor += 1
    for i in range(n):
        j = (i+1) % n
        triangles[cursor] = (6*n, 4*n+i, 4*n+j)
        cursor += 1
    return Mesh(id='socket-head-cap-screw-'+size.lower(),
                name='socket-head-cap-screw-'+size.lower(),
                positions=positions, triangles=triangles[:cursor])


def hex_nut(size, *, resolution=64):
    """Create a closed ISO 4032 hex nut in metres, with a +Y axis.

    The through bore is set to nominal thread diameter. The outside flats
    are exact nominal flats; chamfers and internal threads are omitted.
    """
    _validate_fastener(size, resolution)
    flats, height, bore = _NUT_MM[size]
    n = resolution * 6
    positions = np.concatenate((_profile_ring(n, 0, flats=flats/1000),
                                _profile_ring(n, height/1000, flats=flats/1000),
                                _profile_ring(n, 0, bore/2000),
                                _profile_ring(n, height/1000, bore/2000)))
    triangles = np.empty((8*n, 3), dtype=np.int64)
    cursor = _wall(triangles, 0, 0, n, n)
    cursor = _wall(triangles, cursor, 2*n, 3*n, n, inward=True)
    for i in range(n):
        j = (i+1) % n
        triangles[cursor:cursor+4] = ((n+i, n+j, 3*n+j),
                                      (n+i, 3*n+j, 3*n+i),
                                      (i, 2*n+j, j), (i, 2*n+i, 2*n+j))
        cursor += 4
    return Mesh(id='hex-nut-'+size.lower(), name='hex-nut-'+size.lower(),
                positions=positions, triangles=triangles)


def plain_washer(size, *, resolution=64):
    """Return a closed washer Mesh on +Y, from y=0 to its nominal thickness.

    size is one of M3, M4, M6 or M8. resolution is the number of angular
    segments, an integer from 8 through 512. Circular walls are inscribed
    polygons with vertices at the nominal radii.
    """
    if not isinstance(size, str) or size not in _WASHER_MM:
        raise ValueError('unsupported washer size')
    if type(resolution) is not int or not 8 <= resolution <= 512:
        raise ValueError('resolution must be an integer from 8 to 512')
    bore, outer, height = (value / 1000 for value in _WASHER_MM[size])
    n = resolution
    positions = np.empty((4 * n, 3), dtype=np.float64)
    triangles = np.empty((8 * n, 3), dtype=np.int64)
    for i in range(n):
        angle = 2 * math.pi * i / n
        x, z = math.cos(angle), -math.sin(angle)
        for ring, (radius, y) in enumerate(((outer / 2, 0), (outer / 2, height),
                                             (bore / 2, 0), (bore / 2, height))):
            positions[ring * n + i] = (radius * x, y, radius * z)
        j = (i + 1) % n
        a, b, c, d = i, n + i, 2 * n + i, 3 * n + i
        an, bn, cn, dn = j, n + j, 2 * n + j, 3 * n + j
        triangles[8 * i:8 * i + 8] = (
            (a, an, bn), (a, bn, b),       # outer wall
            (c, dn, cn), (c, d, dn),       # bore wall
            (b, bn, dn), (b, dn, d),       # top
            (a, cn, an), (a, c, cn),       # bottom
        )
    return Mesh(id='plain-washer-' + size.lower(), name='plain-washer-' + size.lower(),
                positions=positions, triangles=triangles)
