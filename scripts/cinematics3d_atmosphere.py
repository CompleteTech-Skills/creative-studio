"""Offline depth-atmosphere compositor for admitted cinematic pass buffers.

This adapter executes camera-distance extinction only. It does not integrate a
renderer or produce true volumetric scattering.
"""
from __future__ import annotations

import math

from cinematics3d_contracts import validate_document
from cinematics3d_pass_admission import admit_passes
from vfx_compositor_fx import apply_aerial_haze


def apply_depth_atmosphere(render, effect, layout, buffers, *, scatter_rgb,
                           alpha='straight', budget_bytes, visibility=None,
                           background_distance=None):
    """Return an H x W x 4 RGBA array with admitted distance haze applied.

    Pass layout and buffers use the decoded-pass admission contract. Exactly
    one scene-linear RGBA pass and one meter-valued camera-distance pass are
    required. ``visibility`` may identify a matte pass; zero coverage and
    transparent RGBA pixels do not contribute depth. An optional exact finite
    ``background_distance`` sentinel is also excluded from haze.
    """
    import numpy as np

    effect = validate_document(effect)
    if effect.get('kind') != 'cinematics3d-effect':
        raise ValueError('Expected a cinematic effect document')
    operation = effect['operation']
    if operation['type'] != 'depth-atmosphere':
        raise ValueError('Expected a depth-atmosphere effect')
    if effect['scope'] not in ('scene', 'shot'):
        raise ValueError('Depth atmosphere supports scene and shot scopes only')
    if alpha not in ('straight', 'premultiplied'):
        raise ValueError('alpha must be straight or premultiplied')
    try:
        scatter = np.asarray(scatter_rgb, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('scatter_rgb must contain three finite float32-range values') from exc
    if (scatter.shape != (3,) or not np.isfinite(scatter).all() or
            (np.abs(scatter) > np.finfo(np.float32).max).any()):
        raise ValueError('scatter_rgb must contain three finite float32-range values')
    if background_distance is not None:
        try:
            background_distance = float(background_distance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('background_distance must be finite') from exc
        if not math.isfinite(background_distance):
            raise ValueError('background_distance must be finite')
    if not hasattr(layout, 'items'):
        raise ValueError('Expected a pass layout mapping')
    rgba_names = [name for name, (kind, _) in layout.items() if kind == 'rgba']
    depth_names = [name for name, (kind, _) in layout.items() if kind == 'depth']
    if len(rgba_names) != 1 or len(depth_names) != 1:
        raise ValueError('Expected exactly one scene-linear rgba pass and one metric depth pass')
    expected_names = {rgba_names[0], depth_names[0]}
    if visibility is not None:
        expected_names.add(visibility)
    if set(layout) != expected_names:
        raise ValueError('Pass layout contains unrelated or unmatched buffers')
    admitted = admit_passes(render, layout, buffers, budget_bytes=budget_bytes,
                            visibility=visibility)
    color_name, depth_name = rgba_names[0], depth_names[0]
    channels = tuple(layout[color_name][1])
    if channels != ('R', 'G', 'B', 'A'):
        raise ValueError('RGBA channels must be ordered R, G, B, A')
    width, height = render['width'], render['height']
    rgba = np.stack([np.asarray(admitted[color_name][name], dtype=np.float32)
                     for name in channels], axis=-1).reshape(height, width, 4)
    if not effect['enabled']:
        return rgba
    density = operation['parameters']['density_per_meter']
    if density == 0:
        return rgba
    depth_name_channel = layout[depth_name][1][0]
    depth = np.asarray(admitted[depth_name][depth_name_channel], dtype=np.float32).reshape(height, width)
    # Alpha is preserved and controls transparent-pixel exclusion; it is not
    # geometric visibility coverage and must not scale optical depth.
    coverage = (rgba[..., 3] > 0).astype(np.float32)
    if visibility is not None:
        matte = np.asarray(next(iter(admitted[visibility].values())), dtype=np.float32).reshape(height, width)
        coverage = coverage * matte
    if background_distance is not None:
        coverage = np.where(depth == background_distance, 0.0, coverage)
    safe_depth = np.where(coverage > 0, depth, 0.0)
    rgb = rgba[..., :3]
    if alpha == 'premultiplied':
        straight = np.divide(rgb, rgba[..., 3, None], out=np.zeros_like(rgb),
                             where=rgba[..., 3, None] > 0)
    else:
        straight = rgb
    hazed = apply_aerial_haze(straight, safe_depth, scatter, density,
                              mask=coverage)
    if alpha == 'premultiplied':
        hazed *= rgba[..., 3, None]
    result = rgba.copy()
    result[..., :3] = hazed
    return result
