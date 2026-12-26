#!/usr/bin/env python3
"""Generate seeded, offline hair-card textures with NumPy and Pillow.

Example: python scripts/groom_textures.py output --seed 7 --strand-count 80
The PNG top row is the root (v=0); the bottom row is the tip. Opacity and
root_tip_id are 8-bit grayscale; the other maps are RGB. Flow encodes the
root-to-tip direction in image-pixel coordinates (R=x, G=y, B=0), remapped from
[-1,1] to [0,1]. The normal is tangent-space OpenGL (+Y green), with +Y
opposite image-down. Treat these three maps as linear data. Albedo is an sRGB
brown gradient with a darker root; use opacity separately for the cutout.
The same inputs are byte-identical within the same NumPy/Pillow/zlib runtime;
PNG compression bytes can differ between library versions or platforms.
Width must be at least 3. If the sampled strands produce no visible 8-bit
opacity, generation fails; increase the resolution or strand count, or try
another seed.
The CLI refuses existing output names, including symlinks. A write error can
leave a partial set; remove those files before retrying.
"""
from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _png(values):
    data = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(data).save(stream, format='PNG', optimize=False, compress_level=9)
    return stream.getvalue()


def generate_textures(*, width=256, height=512, seed=0, strand_count=80):
    """Return a name-to-PNG-bytes dictionary, with deterministic seeded strands.

    strand_count is the number of individual overlapping curved strands.
    Dimensions are bounded to control memory and runtime.
    """
    for name, value, low, high in (('width', width, 3, 2048), ('height', height, 2, 2048),
                                    ('seed', seed, 0, 2**32 - 1), ('strand_count', strand_count, 1, 2000)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{name} must be an integer in {low}..{high}')
    if width * height * strand_count > 400_000_000:
        raise ValueError('image and strand count exceed the work budget')

    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, width)[None, :]
    y = np.linspace(0, 1, height)[:, None]
    opacity = np.zeros((height, width))
    weight = np.zeros_like(opacity)
    slope_sum = np.zeros_like(opacity)
    height_field = np.zeros_like(opacity)
    for _ in range(strand_count):
        center = rng.uniform(.08, .92)
        bend = rng.uniform(-.10, .10)
        wave = rng.uniform(-.025, .025)
        phase = rng.uniform(0, 2 * np.pi)
        radius = rng.uniform(.004, .012)
        end = rng.uniform(.78, 1.0)
        curve = center + bend * y + wave * (np.sin(np.pi * y + phase) - np.sin(phase))
        slope = bend + np.pi * wave * np.cos(np.pi * y + phase)
        # Soft cross-section and smooth individual strand endings.
        distance = np.abs(x - curve) / radius
        profile = _smooth(1 - distance)
        ending = _smooth((end - y) / .12)
        strand = profile * ending
        opacity = 1 - (1 - opacity) * (1 - strand * .75)
        weight += strand
        slope_sum += strand * slope
        height_field += strand

    # Smoothly fade the card boundary, including the final tip row.
    edge = _smooth(np.minimum(x, 1 - x) / .08)
    tip = _smooth((1 - y) / .10)
    opacity *= edge * tip
    if not np.any(np.rint(np.clip(opacity, 0, 1) * 255)):
        raise ValueError('sampled strands produce empty opacity; increase resolution or strand count, or try another seed')
    slope = np.divide(slope_sum, weight, out=np.zeros_like(weight), where=weight > 1e-12)
    slope *= (width - 1) / (height - 1)
    length = np.sqrt(1 + slope * slope)
    flow = np.stack((.5 + .5 * slope / length, .5 + .5 / length,
                     np.full_like(opacity, .5)), axis=2)
    # Differentiate a bounded strand height in pixel space; image-down is -Y.
    surface = np.clip(height_field, 0, 1) * edge * tip
    dy, dx = np.gradient(surface)
    nx, ny = -dx * 1.5, dy * 1.5
    nz = np.ones_like(surface)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack((.5 + .5 * nx / norm, .5 + .5 * ny / norm,
                       .5 + .5 * nz / norm), axis=2)
    root_tip = np.broadcast_to(y, opacity.shape)
    light = .52 + .48 * _smooth(y / .65)
    albedo = np.broadcast_to(light[:, :, None] * np.array([.38, .22, .12]), (height, width, 3))
    return {name: _png(array) for name, array in (
        ('alpha_opacity', opacity), ('flow_map', flow), ('root_tip_id', root_tip),
        ('normal_opengl', normal), ('albedo_gradient', albedo))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='directory for five PNG files')
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--strand-count', type=int, default=80)
    args = parser.parse_args()
    try:
        maps = generate_textures(width=args.width, height=args.height, seed=args.seed, strand_count=args.strand_count)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        paths = {args.output / (name + '.png'): data for name, data in maps.items()}
        for path in paths:
            if os.path.lexists(path):
                raise FileExistsError(f'output already exists: {path}')
        for path, data in paths.items():
            with path.open('xb') as output:
                output.write(data)
    except OSError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
