"""Finite external right-handed metric thread meshes in canonical metres.

The axis is +Y, from zero to length. The basic 60-degree profile has a
pitch/8 flat crest, pitch/4 flat root and radial depth 5*sqrt(3)*pitch/16.
This is an idealised basic profile, not a tolerance or manufacturing standard.
No female threads, clearance, file export or CAD booleans are provided.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from rig_models import Mesh


def external_thread(major_diameter_mm, pitch_mm, length_mm, *, resolution=32,
                    max_triangles=200_000):
    """Return an indexed native Mesh; resolution is samples per turn in both directions.

    Angles increase right-handed about +Y. The crest at angle zero starts at
    y=0 and advances by one pitch per turn. The final ring is clipped at the
    requested length. The triangle budget is checked before allocating arrays.
    Dimensions are limited to 1e-6..1e7 mm for numerical representability.
    """
    dimensions = []
    for value in (major_diameter_mm, pitch_mm, length_mm):
        if (not isinstance(value, numbers.Real) or isinstance(value, (bool, np.bool_))
                or not 1e-6 <= value <= 1e7):
            raise ValueError('Dimensions must be finite numbers in [1e-6, 1e7] mm')
        dimensions.append(float(value))
    diameter, pitch, length = dimensions
    if diameter / 2 - math.sqrt(3) * pitch * (5 / 16) <= 0:
        raise ValueError('Thread core must have positive radius')
    if type(resolution) is not int or not 8 <= resolution <= 512:
        raise ValueError('resolution must be an integer from 8 to 512')
    if type(max_triangles) is not int or not 1 <= max_triangles <= 2_000_000:
        raise ValueError('max_triangles must be an integer from 1 to 2000000')

    interval_count = length / pitch * resolution
    nearest = round(interval_count)
    if nearest > 0 and abs(interval_count - nearest) <= 2 * math.ulp(interval_count):
        interval_count = nearest
    intervals = math.ceil(interval_count)
    count = 2 * resolution * (intervals + 1)
    if count > max_triangles:
        raise ValueError('Thread exceeds triangle budget')
    step = pitch / resolution
    # A near-coincident final ring cannot give a reliably nondegenerate mesh.
    if intervals > 1 and length - (intervals - 1) * step <= length * 1e-14:
        raise ValueError('Final ring is too close to its neighbour')

    positions = np.empty(((intervals + 1) * resolution + 2, 3), dtype=np.float64)
    triangles = np.empty((count, 3), dtype=np.int64)
    for i in range(intervals + 1):
        y = length if i == intervals else i * step
        for j in range(resolution):
            angle = 2 * math.pi * j / resolution
            phase = (y / pitch - j / resolution + .5) % 1 - .5
            # Distance from the crest centre, measured in pitches.
            drop = min(max(abs(phase) - 1 / 16, 0), 5 / 16)
            radius = (diameter / 2 - math.sqrt(3) * pitch * drop) / 1000
            positions[i * resolution + j] = (radius * math.cos(angle), y / 1000,
                                               -radius * math.sin(angle))
    bottom, top = (intervals + 1) * resolution, (intervals + 1) * resolution + 1
    positions[bottom] = (0, 0, 0)
    positions[top] = (0, length / 1000, 0)
    face = 0
    for i in range(intervals):
        for j in range(resolution):
            a = i * resolution + j
            b = i * resolution + (j + 1) % resolution
            c, d = b + resolution, a + resolution
            triangles[face:face + 2] = ((a, b, c), (a, c, d))
            face += 2
    for j in range(resolution):
        nxt = (j + 1) % resolution
        triangles[face:face + 2] = ((bottom, nxt, j),
                                     (top, intervals * resolution + j,
                                      intervals * resolution + nxt))
        face += 2
    return Mesh(id='external-thread', name='external-thread', positions=positions,
                triangles=triangles)
