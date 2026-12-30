"""Measure geometric excursions of indexed liquid surfaces around an open box.

This offline diagnostic consumes canonical-meter analytical or sampled surface
meshes. It does not run a solver or establish a successful bake or physical
properties.
"""
from __future__ import annotations

import math
from typing import Sequence


DEFAULT_MAX_SAMPLES = 4096
DEFAULT_MAX_VERTICES = 2_000_000
DEFAULT_MAX_TRIANGLES = 2_000_000


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f'{name} must be a finite number') from None
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite number')
    return result


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an integer')
    return value


def _clip_height(polygon, height, keep_above):
    """Clip a triangle polygon to one horizontal half-space."""
    if not polygon:
        return []

    def inside(point):
        return point[1] >= height if keep_above else point[1] <= height

    result = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside != previous_inside:
            dy = current[1] - previous[1]
            # Opposite classifications imply a nonzero denominator.
            t = (height - previous[1]) / dy
            result.append(tuple(previous[k] + t * (current[k] - previous[k]) for k in range(3)))
        if current_inside:
            result.append(current)
        previous, previous_inside = current, current_inside
    return result


def _inside_footprint(point, bounds):
    xmin, xmax, zmin, zmax = bounds
    return xmin <= point[0] <= xmax and zmin <= point[2] <= zmax


def measure_leakage(samples: Sequence[dict], *, interior_bounds, bottom_y, rim_y,
                    grid_tolerance, max_samples=DEFAULT_MAX_SAMPLES,
                    max_vertices=DEFAULT_MAX_VERTICES,
                    max_triangles=DEFAULT_MAX_TRIANGLES):
    """Measure per-frame bottom/side excursions and above-rim overflow.

    ``interior_bounds`` is ``(xmin, xmax, zmin, zmax)`` in canonical meters.
    Each sample has an integer ``frame`` and indexed ``vertices`` and
    ``triangles`` arrays. Excursions are maximum distances in meters; values at
    or below ``grid_tolerance`` are considered within tolerance. The complete
    input is validated and aggregate work is admitted before geometric work.
    """
    if not isinstance(samples, (list, tuple)):
        raise ValueError('samples must be a bounded sequence')
    limits = (max_samples, max_vertices, max_triangles)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in limits):
        raise ValueError('work limits must be positive integers')
    if len(samples) > max_samples:
        raise ValueError('sample work limit exceeded')
    if not isinstance(interior_bounds, (list, tuple)) or len(interior_bounds) != 4:
        raise ValueError('interior_bounds must contain xmin, xmax, zmin, zmax')
    bounds = tuple(_finite_number(v, 'interior bound') for v in interior_bounds)
    xmin, xmax, zmin, zmax = bounds
    bottom = _finite_number(bottom_y, 'bottom_y')
    rim = _finite_number(rim_y, 'rim_y')
    tolerance = _finite_number(grid_tolerance, 'grid_tolerance')
    if not (xmin < xmax and zmin < zmax and bottom < rim) or tolerance < 0:
        raise ValueError('bounds must be ordered and tolerance nonnegative')

    prepared = []
    vertex_total = triangle_total = 0
    previous_frame = None
    for si, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f'sample {si} must be a mapping')
        frame = _integer(sample.get('frame'), f'sample {si} frame')
        if previous_frame is not None and frame <= previous_frame:
            raise ValueError('sample frames must be strictly increasing')
        previous_frame = frame
        vertices, triangles = sample.get('vertices'), sample.get('triangles')
        if not isinstance(vertices, (list, tuple)) or not isinstance(triangles, (list, tuple)):
            raise ValueError(f'sample {si} needs vertex and triangle sequences')
        vertex_total += len(vertices)
        triangle_total += len(triangles)
        if vertex_total > max_vertices or triangle_total > max_triangles:
            raise ValueError('aggregate geometry work limit exceeded')
        clean_vertices = []
        for vi, vertex in enumerate(vertices):
            if not isinstance(vertex, (list, tuple)) or len(vertex) != 3:
                raise ValueError(f'sample {si} vertex {vi} must have three coordinates')
            clean_vertices.append(tuple(_finite_number(v, 'coordinate') for v in vertex))
        clean_triangles = []
        for ti, triangle in enumerate(triangles):
            if not isinstance(triangle, (list, tuple)) or len(triangle) != 3:
                raise ValueError(f'sample {si} triangle {ti} must have three indices')
            indices = tuple(_integer(v, 'triangle index') for v in triangle)
            if len(set(indices)) != 3 or min(indices) < 0 or max(indices) >= len(clean_vertices):
                raise ValueError(f'sample {si} triangle {ti} has invalid topology indices')
            clean_triangles.append(indices)
        prepared.append((frame, clean_vertices, clean_triangles))

    if not prepared:
        raise ValueError('at least one surface sample is required')

    reports = []
    for frame, vertices, triangles in prepared:
        bottom_excursion = side_excursion = overflow_excursion = 0.0
        reached = False
        for indices in triangles:
            triangle = [vertices[index] for index in indices]
            below_rim = _clip_height(triangle, rim, False)
            inside_height = _clip_height(below_rim, bottom, True)
            for point in inside_height:
                side_distance = max(xmin - point[0], point[0] - xmax,
                                    zmin - point[2], point[2] - zmax, 0.0)
                side_excursion = max(side_excursion, side_distance)
                if side_distance == 0.0:
                    reached = True
            below_bottom = _clip_height(triangle, bottom, False)
            for point in below_bottom:
                if _inside_footprint(point, bounds):
                    bottom_excursion = max(bottom_excursion, bottom - point[1])
            above_rim = _clip_height(triangle, rim, True)
            for point in above_rim:
                if _inside_footprint(point, bounds):
                    overflow_excursion = max(overflow_excursion, point[1] - rim)
        report = dict(frame=frame,
                      bottom_excursion=max(0.0, bottom_excursion),
                      side_excursion=max(0.0, side_excursion),
                      overflow_excursion=max(0.0, overflow_excursion),
                      reached_interior=reached)
        report['leaking'] = (report['bottom_excursion'] > tolerance or
                             report['side_excursion'] > tolerance)
        reports.append(report)

    # A sequence is static when indexed topology and coordinates do not change.
    first = prepared[0]
    static = all(vertices == first[1] and triangles == first[2]
                 for _, vertices, triangles in prepared[1:])
    offending = next((item['frame'] for item in reports if item['leaking']), None)
    return dict(frames=reports, first_offending_frame=offending,
                reached_interior=any(item['reached_interior'] for item in reports),
                static_sequence=static, sample_count=len(prepared))
