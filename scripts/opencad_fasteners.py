"""ISO 7089 plain washers as indexed native meshes in canonical metres.

Nominal dimensions d1 (bore), d2 (outside) and h (thickness) are in
millimetres, from ISO 7089:2000, Plain washers — Normal series — Product
grade A, Table 1. These idealized polygonal meshes omit tolerances, chamfers
and manufacturing details; they are not a certification of conformance.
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
