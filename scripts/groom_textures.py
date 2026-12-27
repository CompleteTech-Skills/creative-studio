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
Strands and side fades are filtered over texel footprints, so outer columns
can contain partial coverage. Width must be at least 3.
If the filtered strands produce no visible 8-bit opacity, generation fails;
increase the resolution or strand count, or try another seed.
The CLI refuses existing output names, including symlinks. A write error can
leave a partial set; remove those files before retrying.
"""
from __future__ import annotations

import argparse
import io
from math import ceil
import os
from pathlib import Path

import numpy as np
from PIL import Image


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _profile_integral(distance):
    """Integral of the soft cross-section from its center, in radius units."""
    t = np.minimum(np.abs(distance), 1.0)
    return np.copysign(t * (1 - t * t * (1 - .5 * t)), distance)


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
    x_edges = np.concatenate(([0.0], (x[0, :-1] + x[0, 1:]) * .5, [1.0]))
    column_widths = np.diff(x_edges)
    # Split only the side fades into intervals at most 1/4 of the smallest
    # strand radius. Weight each interval's profile integral before summing
    # back into columns, even when a column spans the entire fade.
    fade_width = .08
    left = np.linspace(0, fade_width, 81)
    boundaries = np.unique(np.concatenate((x_edges, left, 1 - left)))
    offsets = boundaries.searchsorted(x_edges)
    mid = (boundaries[:-1] + boundaries[1:]) * .5
    fade = _smooth(np.minimum(mid, 1 - mid) / fade_width)
    half_row = .5 / (height - 1)
    row_top = np.maximum(y - half_row, 0)
    row_height = np.minimum(y + half_row, 1) - row_top
    ending_length = .12
    opacity = np.zeros((height, width))
    weight = np.zeros_like(opacity)
    slope_sum = np.zeros_like(opacity)
    for _ in range(strand_count):
        center = rng.uniform(.08, .92)
        bend = rng.uniform(-.10, .10)
        wave = rng.uniform(-.025, .025)
        phase = rng.uniform(0, 2 * np.pi)
        radius = rng.uniform(.004, .012)
        end = rng.uniform(.78, 1.0)
        # Across all rows, the sine term can move the center by at most twice
        # the wave amplitude. Skip columns outside the strand's reach.
        reach = 2 * abs(wave) + radius
        first = max(0, x_edges.searchsorted(center + min(0, bend) - reach, side='right') - 1)
        stop = min(width, x_edges.searchsorted(center + max(0, bend) + reach))
        columns = slice(first, stop)
        start, finish = offsets[first], offsets[stop]
        edges = boundaries[start:finish + 1]
        starts = offsets[first:stop] - start
        strand = np.zeros((height, stop - first))

        # Integrate the profile exactly across each column at each sample.
        # Along a row footprint, use midpoint samples close enough to track
        # both the taper and a center moving up to half a radius per sample.
        max_slope = abs(bend) + np.pi * abs(wave)
        samples = ceil(max(2 / ending_length, 2 * max_slope / radius) / (height - 1))
        for sample in range(samples):
            v = row_top + row_height * ((sample + .5) / samples)
            angle = np.pi * v + phase
            curve = center + bend * v + wave * (np.sin(angle) - np.sin(phase))
            integral = _profile_integral((edges - curve) / radius)
            profile = np.maximum(np.diff(integral, axis=1), 0)
            if edges[0] < fade_width or edges[-1] > 1 - fade_width:
                profile *= fade[start:finish]
                profile = np.add.reduceat(profile, starts, axis=1)
            profile *= radius / column_widths[columns]
            covered = profile * _smooth((end - v) / ending_length) / samples
            strand += covered
            slope_sum[:, columns] += covered * (bend + np.pi * wave * np.cos(angle))
        opacity[:, columns] = 1 - (1 - opacity[:, columns]) * (1 - strand * .75)
        weight[:, columns] += strand

    tip = _smooth((1 - y) / .10)
    opacity *= tip
    if not np.any(np.rint(np.clip(opacity, 0, 1) * 255)):
        raise ValueError('filtered strands produce empty opacity; increase resolution or strand count, or try another seed')
    slope = np.divide(slope_sum, weight, out=np.zeros_like(weight), where=weight > 1e-12)
    slope *= (width - 1) / (height - 1)
    length = np.sqrt(1 + slope * slope)
    flow = np.stack((.5 + .5 * slope / length, .5 + .5 / length,
                     np.full_like(opacity, .5)), axis=2)
    # Differentiate a bounded strand height in pixel space; image-down is -Y.
    surface = np.clip(weight, 0, 1) * tip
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
