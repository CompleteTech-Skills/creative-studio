"""Finite right-handed metric thread meshes in canonical metres.

The axis is +Y, from zero to length. The basic 60-degree profile has a
pitch/8 flat crest, pitch/4 flat root and radial depth 5*sqrt(3)*pitch/16.
This is an idealised basic profile, not a tolerance or manufacturing standard.
The mating sleeve uses a specified radial clearance and a straight outer wall.
No file export or CAD booleans are provided.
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


def internal_thread(major_diameter_mm, pitch_mm, length_mm, *, clearance_mm=0.15,
                    wall_thickness_mm=1.5, resolution=32, max_triangles=200_000):
    """Return a closed sleeve with an internal thread matching ``external_thread``.

    The thread's inner radius is the external profile plus ``clearance_mm`` at
    every sampled point. ``wall_thickness_mm`` is measured radially outward
    from the nominal major radius plus clearance. Dimensions and tessellation
    limits follow :func:`external_thread`; wall thickness must be at least
    0.001 mm so the outer shell remains representable.
    """
    values = []
    for value, name in ((major_diameter_mm, 'major diameter'),
                        (pitch_mm, 'pitch'), (length_mm, 'length'),
                        (clearance_mm, 'clearance'),
                        (wall_thickness_mm, 'wall thickness')):
        if (not isinstance(value, numbers.Real) or isinstance(value, (bool, np.bool_))
                or not math.isfinite(value)):
            raise ValueError(f'{name} must be a finite number')
        values.append(float(value))
    diameter, pitch, length, clearance, wall = values
    if not 1e-6 <= diameter <= 1e7 or not 1e-6 <= pitch <= 1e7 or not 1e-6 <= length <= 1e7:
        raise ValueError('Dimensions must be finite numbers in [1e-6, 1e7] mm')
    if not 0 <= clearance <= 1e7:
        raise ValueError('clearance_mm must be in [0, 1e7] mm')
    if not 1e-3 <= wall <= 1e7:
        raise ValueError('wall_thickness_mm must be in [0.001, 1e7] mm')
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
    # Two threaded skins and two annular caps. Preflight before allocating.
    count = 4 * resolution * (intervals + 1)
    if count > max_triangles:
        raise ValueError('Thread exceeds triangle budget')
    step = pitch / resolution
    if intervals > 1 and length - (intervals - 1) * step <= length * 1e-14:
        raise ValueError('Final ring is too close to its neighbour')

    ring_count = intervals + 1
    layer_vertices = ring_count * resolution
    positions = np.empty((2 * layer_vertices, 3), dtype=np.float64)
    triangles = np.empty((count, 3), dtype=np.int64)
    outer_radius = (diameter / 2 + clearance + wall) / 1000
    for i in range(ring_count):
        y = length if i == intervals else i * step
        for j in range(resolution):
            angle = 2 * math.pi * j / resolution
            phase = (y / pitch - j / resolution + .5) % 1 - .5
            drop = min(max(abs(phase) - 1 / 16, 0), 5 / 16)
            inner_radius = (diameter / 2 - math.sqrt(3) * pitch * drop + clearance) / 1000
            positions[i * resolution + j] = (inner_radius * math.cos(angle), y / 1000,
                                              -inner_radius * math.sin(angle))
            positions[layer_vertices + i * resolution + j] = (
                outer_radius * math.cos(angle), y / 1000, -outer_radius * math.sin(angle))

    face = 0
    for i in range(intervals):
        for j in range(resolution):
            nxt = (j + 1) % resolution
            a, b = i * resolution + j, i * resolution + nxt
            c, d = b + resolution, a + resolution
            # Reverse the male winding so the inner surface faces into the bore.
            triangles[face:face + 2] = ((a, c, b), (a, d, c))
            face += 2
            a, b = layer_vertices + a, layer_vertices + b
            c, d = layer_vertices + c, layer_vertices + d
            triangles[face:face + 2] = ((a, b, c), (a, c, d))
            face += 2
    for j in range(resolution):
        nxt = (j + 1) % resolution
        bottom_inner, bottom_inner_next = j, nxt
        bottom_outer = layer_vertices + j
        bottom_outer_next = layer_vertices + nxt
        top_inner = intervals * resolution + j
        top_inner_next = intervals * resolution + nxt
        top_outer = layer_vertices + top_inner
        top_outer_next = layer_vertices + top_inner_next
        # Bottom faces point -Y; top faces point +Y.
        triangles[face:face + 4] = (
            (bottom_inner, bottom_inner_next, bottom_outer_next),
            (bottom_inner, bottom_outer_next, bottom_outer),
            (top_inner, top_outer, top_outer_next),
            (top_inner, top_outer_next, top_inner_next))
        face += 4
    return Mesh(id='internal-thread', name='internal-thread', positions=positions,
                triangles=triangles)
