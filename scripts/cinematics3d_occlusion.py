"""Offline, bounded screen-space ambient-occlusion preview.

This inspection approximation consumes admitted depth, canonical world-normal
and visibility passes. It returns a scalar factor, never modifies source data,
and is not native renderer AO.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
import numpy as np
from camera3d_math import screen_ray
from cinematics3d_contracts import validate_document
from cinematics3d_passes import _preflight_passes, validate_passes
from rig_errors import require

MAX_PIXELS = 1_000_000
_OFFSETS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def apply_ao_preview(effect, layout, buffers, camera_world, projection, *,
                     visibility='visibility', lighting_occluded=False):
    """Return an HxW float64 AO factor from validated planar passes.

    ``layout`` and ``buffers`` follow ``validate_passes`` and contain exactly
    one depth pass, one normal pass, and the named matte visibility pass.
    Camera matrices use the Camera3D contract. Approximate execution requires
    ``effect.policy.allow_approximation``. Set ``lighting_occluded`` when the
    source lighting already includes AO/cavity darkening; this is rejected to
    prevent double darkening. Uncovered pixels return 1.0. Sampling uses one
    fixed eight-neighbor ring, with its pixel radius bounded to 32.
    """
    effect = validate_document(effect)
    require(effect.get('kind') == 'cinematics3d-effect' and
            effect['operation']['type'] == 'ambient-occlusion',
            'AO_EFFECT', 'Expected an ambient-occlusion effect.')
    require(effect['policy']['allow_approximation'], 'AO_APPROXIMATION',
            'Screen-space AO preview requires explicit approximation consent.')
    require(type(lighting_occluded) is bool and not lighting_occluded,
            'AO_DOUBLE_DARKEN', 'Cannot apply AO over lighting that is already occluded.')
    require(isinstance(layout, Mapping) and isinstance(buffers, Mapping),
            'AO_PASSES', 'Expected pass layout and buffer mappings.')
    checked_layout, checked_buffers = _preflight_passes(layout, buffers, visibility=visibility)
    require(sum(spec[0] == 'depth' for spec in checked_layout.values()) == 1 and
            sum(spec[0] == 'normal' for spec in checked_layout.values()) == 1 and
            checked_layout[visibility][0] == 'matte',
            'AO_PASSES', 'Expected exactly one depth, normal, and visibility matte pass.')
    first = checked_buffers[next(iter(checked_layout))]
    width, height = first['width'], first['height']
    count = width * height
    require(count <= MAX_PIXELS, 'AO_LIMIT', 'AO preview is limited to 1,000,000 pixels.')
    validated = validate_passes(layout, buffers, visibility=visibility)
    depth_name = next(name for name, spec in layout.items() if spec[0] == 'depth')
    normal_name = next(name for name, spec in layout.items() if spec[0] == 'normal')
    depth = np.asarray(validated[depth_name][layout[depth_name][1][0]], dtype=np.float64)
    normal_names = layout[normal_name][1]
    normals = np.column_stack([validated[normal_name][name] for name in normal_names])
    visible = np.asarray(validated[visibility][layout[visibility][1][0]], dtype=np.float64)
    radius = effect['operation']['parameters']['distance_m']
    strength = effect['operation']['parameters']['strength']
    world = np.asarray(camera_world, dtype=np.float64)
    require(world.shape == (4, 4), 'AO_CAMERA', 'Expected Camera3D 4x4 matrices.')
    origin = world[:3, 3]
    forward = -world[:3, 2]
    result = np.ones(count, dtype=np.float64)
    points = [None] * count
    for i, distance in enumerate(depth):
        if visible[i] <= 0 or distance <= 0:
            continue
        x, y = i % width + .5, i // width + .5
        _, ray = screen_ray((x, y), camera_world, projection, width, height)
        ray = np.asarray(ray, dtype=np.float64)
        denominator = float(np.dot(ray, forward))
        if denominator <= 1e-9:
            continue
        points[i] = origin + ray * (distance / denominator)
    for i, point in enumerate(points):
        if point is None:
            continue
        x, y = i % width, i // width
        normal = normals[i]
        hits = 0
        projected_radius = max(1, min(32, int(math.ceil(radius * width / max(depth[i], radius) * .25))))
        for dx, dy in _OFFSETS:
            sx, sy = x + dx * projected_radius, y + dy * projected_radius
            if not (0 <= sx < width and 0 <= sy < height):
                continue
            other = points[sy * width + sx]
            if other is None:
                continue
            delta = other - point
            distance = float(np.linalg.norm(delta))
            if 1e-8 < distance <= radius and float(np.dot(delta, normal)) > 1e-5:
                hits += 1
        result[i] = 1.0 - strength * hits / len(_OFFSETS)
    return result.reshape((height, width))
