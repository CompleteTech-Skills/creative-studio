"""In-memory fuzzy terrain biomes for a scene3d_terrain.Heightfield.

Arrays are indexed [z, x]. Aspect is the downhill bearing in degrees clockwise
from +Z toward +X; flat cells use zero. Moisture is a distance falloff from
supplied stream or lake cells, not a drainage or topographic wetness simulation.
Elevations are normalized within the heightfield; a constant field uses zero.
The returned weights have shape (z, x, channel), and densities are unitless
relative probabilities, not placed objects or calibrated ecological models.
"""
import heapq
import math

import numpy as np

from scene3d_terrain import Heightfield


CHANNELS = ('rock', 'riparian_sand', 'meadow', 'alpine_snow')


def _smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _moisture(streams, lakes, dx, dz):
    """Eight-neighbor physical-distance falloff from the supplied water cells."""
    sources = streams | (lakes > 0)
    distance = np.full(streams.shape, np.inf)
    queue = []
    for z, x in np.argwhere(sources):
        z, x = int(z), int(x)
        distance[z, x] = 0
        heapq.heappush(queue, (0.0, z, x))
    steps = [(az, ax, math.hypot(az * dz, ax * dx))
             for az in (-1, 0, 1) for ax in (-1, 0, 1) if az or ax]
    rows, cols = streams.shape
    while queue:
        d, z, x = heapq.heappop(queue)
        if d != distance[z, x]:
            continue
        for az, ax, step in steps:
            nz, nx = z + az, x + ax
            nd = d + step
            if 0 <= nz < rows and 0 <= nx < cols and nd < distance[nz, nx]:
                distance[nz, nx] = nd
                heapq.heappush(queue, (nd, nz, nx))
    # A fraction of the terrain footprint gives resolution-independent falloff.
    scale = max(dx * (cols - 1), dz * (rows - 1)) * 0.1
    if scale == 0:
        raise ValueError('moisture scale is too small to represent')
    return np.exp(-distance / scale)


def classify_biomes(terrain, stream_mask, lake_depth):
    """Return channels, weights, densities, slope, aspect and moisture arrays.

    stream_mask contains boolean or numeric 0/1 values; lake_depth is finite
    and nonnegative, in terrain units. Both must match the terrain grid.
    Water cells are equally wet regardless of positive depth.
    """
    if not isinstance(terrain, Heightfield):
        raise ValueError('terrain must be a Heightfield')
    shape = (terrain.resolution, terrain.resolution)
    try:
        streams = np.asarray(stream_mask, dtype=float)
        lakes = np.asarray(lake_depth, dtype=float)
        heights = np.asarray(terrain.heights, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('terrain and water arrays must be numeric') from exc
    if (streams.shape != shape or lakes.shape != shape or heights.shape != shape
            or not np.isfinite(streams).all() or not np.isfinite(lakes).all()
            or not np.isfinite(heights).all() or not np.isin(streams, (0, 1)).all()
            or (lakes < 0).any()):
        raise ValueError('water arrays must match the terrain and contain valid values')
    dx = terrain.width / (terrain.resolution - 1)
    dz = terrain.depth / (terrain.resolution - 1)
    if dx == 0 or dz == 0:
        raise ValueError('terrain spacing is too small to represent')
    with np.errstate(over='ignore', invalid='ignore'):
        gz, gx = np.gradient(heights, dz, dx)
    if not np.isfinite(gx).all() or not np.isfinite(gz).all():
        raise ValueError('terrain gradients must be finite')
    slope = np.degrees(np.arctan(np.hypot(gx, gz)))
    aspect = np.mod(np.degrees(np.arctan2(-gx, -gz)), 360.0)
    aspect = np.where((gx == 0) & (gz == 0), 0.0, aspect)
    moisture = _moisture(streams.astype(bool), lakes, dx, dz)
    span = float(np.max(heights) - np.min(heights))
    elevation = (heights - np.min(heights)) / span if span else np.zeros(shape)
    # Steep rock takes precedence; the other channels share its remainder.
    rock = 0.97 * _smoothstep(25, 45, slope)
    snow = _smoothstep(0.65, 0.9, elevation)
    wetness = _smoothstep(0.35, 0.85, moisture)
    sand = (1 - snow) * wetness
    meadow = (1 - snow) * (1 - wetness)
    remaining = 1 - rock
    weights = np.stack((rock, remaining * sand, remaining * meadow,
                        remaining * snow), axis=-1)
    densities = {'vegetation': weights[..., 2] + 0.25 * weights[..., 1],
                 'rock': weights[..., 0]}
    return {'channels': CHANNELS, 'weights': weights, 'densities': densities,
            'slope': slope, 'aspect': aspect, 'moisture': moisture}
