"""Project bounded density volumes into aligned RGBA flipbook frames.

Density arrays use (depth, y, x) order. The first depth slice is the
orthographic camera-facing side and rays travel toward increasing depth. The
normal map tangent basis is +X right, +Y up, +Z toward the camera. Voxel
spacing is supplied in (depth, y, x) order and affects both optical depth and
gradients; images remain one pixel per x/y voxel.
"""
from __future__ import annotations

import math

from PIL import Image

MAX_VOLUME_DIMENSION = 8192
MAX_WORK_BYTES = 256 * 1024 * 1024


def _numpy():
    import numpy
    return numpy


def _vector3(value, name, *, positive=False):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f'{name} must contain three numbers')
    if any(type(item) not in (int, float) or not math.isfinite(item) for item in value):
        raise ValueError(f'{name} must contain finite numbers')
    if positive and any(item <= 0 for item in value):
        raise ValueError(f'{name} values must be positive')
    return tuple(float(item) for item in value)


def project_volume(density, *, voxel_spacing=(1.0, 1.0, 1.0), absorption=1.0,
                   color=(1.0, 1.0, 1.0), light_direction=(-0.4, -0.5, 1.0),
                   ambient=0.25):
    """Return straight-alpha color and tangent-normal RGBA projection images.

    Each depth sample absorbs ``1 - exp(-density * absorption * depth_spacing)``
    of the remaining ray transmittance. Shading is diffuse plus ambient, with
    opacity-weighted density-gradient normals. Flat/empty gradients use +Z.
    The color image is straight RGBA and has zero RGB wherever alpha is zero.
    """
    np = _numpy()
    volume = np.asarray(density)
    if volume.ndim != 3 or any(d < 1 for d in volume.shape):
        raise ValueError('density must be a nonempty (depth, y, x) array')
    if max(volume.shape) > MAX_VOLUME_DIMENSION or (
            math.prod(volume.shape) * 192 + volume.shape[1] * volume.shape[2] * 96 > MAX_WORK_BYTES):
        raise ValueError('density exceeds the bounded projection work limit')
    if not np.issubdtype(volume.dtype, np.number) or np.iscomplexobj(volume):
        raise ValueError('density must contain real numbers')
    volume = volume.astype(np.float64, copy=False)
    if not np.isfinite(volume).all() or (volume < 0).any():
        raise ValueError('density values must be finite and nonnegative')
    spacing = _vector3(voxel_spacing, 'voxel_spacing', positive=True)
    if type(absorption) not in (int, float) or not math.isfinite(absorption) or absorption < 0:
        raise ValueError('absorption must be finite and nonnegative')
    tint = _vector3(color, 'color')
    if any(channel < 0 or channel > 1 for channel in tint):
        raise ValueError('color channels must be between zero and one')
    direction = np.asarray(_vector3(light_direction, 'light_direction'), dtype=np.float64)
    light_length = float(np.linalg.norm(direction))
    if light_length == 0:
        raise ValueError('light_direction must be nonzero')
    direction /= light_length
    if type(ambient) not in (int, float) or not math.isfinite(ambient) or not 0 <= ambient <= 1:
        raise ValueError('ambient must be between zero and one')

    # Gradients follow array axes (depth, y, x); convert to tangent (+x,+y,+view).
    if min(volume.shape) > 1:
        gd, gy, gx = np.gradient(volume, *spacing, edge_order=1)
    else:
        gd = np.zeros_like(volume)
        gy = np.zeros_like(volume)
        gx = np.zeros_like(volume)
    gradients = np.stack((-gx, -gy, -gd), axis=-1)
    lengths = np.linalg.norm(gradients, axis=-1)
    normals = np.zeros_like(gradients)
    normals[..., 2] = 1.0
    valid = lengths > 1e-12
    normals[valid] = gradients[valid] / lengths[valid, None]
    # Face the camera consistently so back-facing gradients do not invert a flat slab.
    normals[normals[..., 2] < 0] *= -1

    transmittance = np.ones(volume.shape[1:], dtype=np.float64)
    opacity_sum = np.zeros_like(transmittance)
    normal_sum = np.zeros((*volume.shape[1:], 3), dtype=np.float64)
    for z in range(volume.shape[0]):
        optical = np.minimum(volume[z] * float(absorption) * spacing[0], 80.0)
        step_alpha = -np.expm1(-optical)
        weight = transmittance * step_alpha
        opacity_sum += weight
        normal_sum += normals[z] * weight[..., None]
        transmittance *= 1.0 - step_alpha
    opacity_sum = np.clip(opacity_sum, 0, 1)
    nlen = np.linalg.norm(normal_sum, axis=-1)
    projected_normal = np.zeros_like(normal_sum)
    projected_normal[..., 2] = 1
    good = nlen > 1e-12
    projected_normal[good] = normal_sum[good] / nlen[good, None]
    diffuse = np.maximum(0.0, np.sum(projected_normal * direction, axis=-1))
    illumination = float(ambient) + (1.0 - float(ambient)) * diffuse
    rgb = np.clip(np.asarray(tint)[None, None, :] * illumination[..., None], 0, 1)
    rgb[opacity_sum == 0] = 0
    rgba = np.empty((*opacity_sum.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(rgb * 255).astype(np.uint8)
    rgba[..., 3] = np.rint(opacity_sum * 255).astype(np.uint8)
    normal_rgba = np.empty_like(rgba)
    normal_rgba[..., :3] = np.rint((np.clip(projected_normal, -1, 1) + 1) * 127.5).astype(np.uint8)
    normal_rgba[..., 3] = np.rint(opacity_sum * 255).astype(np.uint8)
    normal_rgba[opacity_sum == 0, :3] = 0
    return (Image.fromarray(rgba, 'RGBA'), Image.fromarray(normal_rgba, 'RGBA'))


def bake_volume_flipbook(densities, *, voxel_spacing=(1.0, 1.0, 1.0),
                         absorption=1.0, color=(1.0, 1.0, 1.0),
                         light_direction=(-0.4, -0.5, 1.0), ambient=0.25,
                         cols, rows, gutter=0, power_of_two=False,
                         loop_blend=False, blend_frames=1):
    """Project density frames and pack them with the established atlas baker."""
    from vfx_flipbook_bake import bake_flipbook
    if not isinstance(densities, (list, tuple)) or not densities:
        raise ValueError('densities must be a nonempty list or tuple')
    frames, normals = [], []
    for field in densities:
        frame, normal = project_volume(field, voxel_spacing=voxel_spacing,
                                       absorption=absorption, color=color,
                                       light_direction=light_direction, ambient=ambient)
        frames.append(frame)
        normals.append(normal)
    return bake_flipbook(frames, normals, cols=cols, rows=rows, gutter=gutter,
                         power_of_two=power_of_two, loop_blend=loop_blend,
                         blend_frames=blend_frames)
