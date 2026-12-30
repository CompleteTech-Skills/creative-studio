"""Seeded, bounded cumulus density fields; no files or renderer required.

Axes are (height, y, x). The outermost voxel layer is padding. A seed
selects one feature point per integer cell; each octave samples nearest-point
Worley noise in normalized volume coordinates. NumPy is only needed to sample.
"""
from __future__ import annotations

import math
from rig_errors import require

MAX_MEMORY_BYTES = 256 * 1024 * 1024
MAX_DIMENSION = 8192
# Conservative allowance for all simultaneous vectorized arrays and ufunc
# temporaries, including the 64-bit hash work, per voxel in one slab.
_WORK_BYTES_PER_VOXEL = 512


def _numpy():
    import numpy
    return numpy


def density_field(dimensions, preset="cumulus_density", seed=0, max_density=1.0, *, frequency=3,
                    octaves=3, persistence=0.5, slab_depth=4,
                    memory_limit=MAX_MEMORY_BYTES):
    """Return a float32 (height, y, x) field with an empty one-voxel border.

    ``frequency`` is the first octave's integer cell count across each axis;
    each subsequent octave doubles it and is weighted by ``persistence``.
    ``memory_limit`` bounds the output plus a conservative slab-work estimate;
    it cannot raise the module's 256 MiB ceiling. Reproducibility is for the
    same NumPy/platform implementation, independent of slab depth.
    """
    require(type(preset) is str and preset in ("cumulus_density", "stratiform_mist", "nebula_plume", "dust_cloud"),
            'VOLUME_PRESET', 'Unknown density preset.')
    require(isinstance(dimensions, (tuple, list)) and len(dimensions) == 3
            and all(type(n) is int and 3 <= n <= MAX_DIMENSION for n in dimensions),
            'VOLUME_DIMENSIONS', 'Dimensions must be three integers from 3 to 8192.')
    require(type(seed) is int and 0 <= seed < 2**64, 'VOLUME_SEED', 'Seed must be an unsigned 64-bit integer.')
    require(type(max_density) in (int, float) and 0 <= max_density <= 1e6,
            'VOLUME_DENSITY', 'Maximum density must be finite and between 0 and 1e6.')
    require(type(frequency) is int and 1 <= frequency <= 64,
            'VOLUME_FREQUENCY', 'Frequency must be an integer from 1 to 64.')
    require(type(octaves) is int and 1 <= octaves <= 6,
            'VOLUME_OCTAVES', 'Octaves must be an integer from 1 to 6.')
    require(type(persistence) in (int, float) and 0 <= persistence <= 1,
            'VOLUME_PERSISTENCE', 'Persistence must be finite and between 0 and 1.')
    require(type(slab_depth) is int and 1 <= slab_depth <= 16,
            'VOLUME_SLAB', 'Slab depth must be an integer from 1 to 16.')
    require(type(memory_limit) is int and 0 < memory_limit <= MAX_MEMORY_BYTES,
            'VOLUME_LIMIT', 'Memory limit must be a positive integer within the module ceiling.')
    h, y, x = dimensions
    output_bytes = h * y * x * 4
    work_bytes = min(slab_depth, h - 2) * (y - 2) * (x - 2) * _WORK_BYTES_PER_VOXEL
    # Coordinate vectors and fixed overhead are accounted for separately.
    require(output_bytes + work_bytes + (h + y + x) * 16 + 65536 <= memory_limit,
            'VOLUME_LIMIT', 'Output and slab work exceed the memory limit.')

    np = _numpy()
    result = np.zeros((h, y, x), dtype=np.float32)
    yy = np.arange(1, y - 1, dtype=np.float64)[None, :, None] / (y - 1)
    xx = np.arange(1, x - 1, dtype=np.float64)[None, None, :] / (x - 1)
    # Axes are (height, y, x); all outer voxel faces remain zero padding.
    radial_distance = ((yy - 0.5) * 2)**2 + ((xx - 0.5) * 2)**2
    if preset == "cumulus_density":
        radial = np.maximum(0.0, 1.0 - ((yy - 0.5) * 2)**2 - ((xx - 0.5) * 2)**2)
    elif preset == "stratiform_mist":
        radial = np.exp(-radial_distance * 1.35)
    elif preset == "nebula_plume":
        radial = np.exp(-((yy - 0.5) * 2)**2 * 1.15 - ((xx - 0.5) * 2)**2 * 2.8)
    elif preset == "dust_cloud":
        radial = np.exp(-radial_distance * 0.8)
    else:
        require(False, 'VOLUME_PRESET', 'Unknown density preset.')
    cap = np.float32(max_density)
    if float(cap) > max_density:
        cap = np.nextafter(cap, np.float32(0))

    def hash_cell(a, b, c, octave):
        # All arithmetic intentionally wraps modulo 2**64.
        with np.errstate(over='ignore'):
            v = (a.astype(np.uint64) * np.uint64(0x9e3779b185ebca87)
                 ^ b.astype(np.uint64) * np.uint64(0xc2b2ae3d27d4eb4f)
                 ^ c.astype(np.uint64) * np.uint64(0x165667b19e3779f9)
                 ^ np.uint64(seed) ^ np.uint64(octave))
            v ^= v >> np.uint64(30)
            v *= np.uint64(0xbf58476d1ce4e5b9)
            v ^= v >> np.uint64(27)
            v *= np.uint64(0x94d049bb133111eb)
            return v ^ (v >> np.uint64(31))

    for start in range(1, h - 1, slab_depth):
        end = min(start + slab_depth, h - 1)
        zz = np.arange(start, end, dtype=np.float64)[:, None, None] / (h - 1)
        if preset == "cumulus_density":
            height = 4 * zz * (1 - zz)
        elif preset == "stratiform_mist":
            height = np.exp(-((zz - 0.42) / 0.16)**2)
        elif preset == "nebula_plume":
            height = np.sin(np.pi * zz) ** 0.7
        else:  # dust_cloud
            height = np.exp(-zz / 0.28)
        total = np.zeros((end - start, y - 2, x - 2), dtype=np.float64)
        weight = 1.0
        weights = 0.0
        for octave in range(octaves):
            scale = frequency * (2 ** octave)
            z, v, u = zz * scale, yy * scale, xx * scale
            iz, iy, ix = np.floor(z).astype(np.int64), np.floor(v).astype(np.int64), np.floor(u).astype(np.int64)
            nearest = np.full(total.shape, np.inf)
            # Two cells in each direction suffice: every point has a feature
            # within sqrt(3) in its own cell, while farther cells are >= 2 away.
            for dz in range(-2, 3):
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        a, b, c = iz + dz, iy + dy, ix + dx
                        bits = hash_cell(a, b, c, octave)
                        fz = (bits & np.uint64(0x1fffff)).astype(np.float64) / 2097152
                        fy = ((bits >> np.uint64(21)) & np.uint64(0x1fffff)).astype(np.float64) / 2097152
                        fx = (bits >> np.uint64(42)).astype(np.float64) / 4194304
                        distance = (z - a - fz)**2 + (v - b - fy)**2 + (u - c - fx)**2
                        np.minimum(nearest, distance, out=nearest)
            total += weight * (1 - np.sqrt(nearest) / math.sqrt(3))
            weights += weight
            weight *= persistence
        total *= height * radial / weights * float(cap)
        result[start:end, 1:-1, 1:-1] = np.clip(total, 0, float(cap)).astype(np.float32)
    return result


def cumulus_density(dimensions, seed=0, max_density=1.0, *, frequency=3,
                    octaves=3, persistence=0.5, slab_depth=4,
                    memory_limit=MAX_MEMORY_BYTES):
    """Return a float32 cumulus field in (height, y, x) order."""
    return density_field(dimensions, "cumulus_density", seed, max_density,
                         frequency=frequency, octaves=octaves, persistence=persistence,
                         slab_depth=slab_depth, memory_limit=memory_limit)


def stratiform_mist_density(dimensions, seed=0, max_density=1.0, **kwargs):
    """Broad radial sheet centered at 42% height, in (height, y, x) order."""
    return density_field(dimensions, "stratiform_mist", seed, max_density, **kwargs)

def nebula_plume_density(dimensions, seed=0, max_density=1.0, **kwargs):
    """Full-height plume, narrow in x and broad in y, in (height, y, x) order."""
    return density_field(dimensions, "nebula_plume", seed, max_density, **kwargs)

def dust_cloud_density(dimensions, seed=0, max_density=1.0, **kwargs):
    """Low broad cloud, in (height, y, x) order."""
    return density_field(dimensions, "dust_cloud", seed, max_density, **kwargs)
