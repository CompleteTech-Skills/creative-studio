"""Write bounded, deterministic terrain biome texture and sample assets."""
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

import atomic_publish
from terrain_biomes import CHANNELS

MAX_RESOLUTION = 257
MAX_OUTPUT_BYTES = 12 * 1024 * 1024


def _unit_array(value, shape, label):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label} must be a finite numeric array') from exc
    if array.shape != shape or not np.isfinite(array).all() or (array < 0).any() or (array > 1).any():
        raise ValueError(f'{label} must match the terrain and contain finite values in [0, 1]')
    return array


def _quantize_weights(weights):
    """Joint largest-remainder quantization; channel index resolves exact ties."""
    scaled = weights * 255.0
    floors = np.floor(scaled)
    quantized = floors.astype(np.uint8)
    remaining = 255 - quantized.astype(np.uint16).sum(axis=-1)
    fractions = scaled - floors
    channels = np.arange(4)
    for z, x in np.ndindex(remaining.shape):
        count = int(remaining[z, x])
        if count:
            order = np.lexsort((channels, -fractions[z, x]))
            quantized[z, x, order[:count]] += 1
    return quantized


def export_biome_assets(terrain, classified, destination):
    """Export classified arrays into a new, exclusively published folder.

    Image and NumPy rows follow Heightfield [z, x] order. Row zero is the
    negative-Z edge and column zero is the negative-X edge.
    """
    from scene3d_terrain import Heightfield

    if not isinstance(terrain, Heightfield):
        raise ValueError('terrain must be a Heightfield')
    n = terrain.resolution
    if type(n) is not int or not 2 <= n <= MAX_RESOLUTION:
        raise ValueError('terrain resolution exceeds export bounds')
    if not isinstance(classified, dict) or classified.get('channels') != CHANNELS:
        raise ValueError('classified channels must match the ordered biome channels')
    density_map = classified.get('densities')
    if not isinstance(density_map, dict) or set(density_map) != {'vegetation', 'rock'}:
        raise ValueError('classified densities must contain vegetation and rock')
    weights = _unit_array(classified.get('weights'), (n, n, 4), 'weights')
    if not np.allclose(weights.sum(axis=-1), 1.0, rtol=0.0, atol=1e-5):
        raise ValueError('weights must sum to one per grid cell')
    densities = {name: _unit_array(density_map[name], (n, n), f'{name} density')
                 for name in ('vegetation', 'rock')}
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise FileExistsError('biome export destination must not already exist')
    destination.parent.mkdir(parents=True, exist_ok=True)

    weight_bytes = _quantize_weights(weights)
    density_bytes = {name: np.rint(data * 255).astype(np.uint8)
                     for name, data in densities.items()}
    metadata = {
        'format': 'creative-studio-biome-assets-v1',
        'channels': list(CHANNELS),
        'orientation': 'row0_is_negative_z',
        'array_axes': ['z', 'x'],
        'resolution': n,
        'width': float(terrain.width),
        'depth': float(terrain.depth),
        'scale': {'dx': float(terrain.width / (n - 1)),
                  'dz': float(terrain.depth / (n - 1))},
        'weight_quantization': 'joint largest remainder; ties use channel order; sum is 255',
        'density_quantization': 'nearest integer in [0, 255]',
        'numpy_dtype': 'float64',
        'numpy_arrays': 'unquantized values, no object data',
    }
    metadata_bytes = (json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if len(metadata_bytes) + n * n * (3 * 4 + 3 * 8) > MAX_OUTPUT_BYTES:
        raise ValueError('biome export exceeds output byte bound')

    stage = Path(tempfile.mkdtemp(prefix='.biome-export-', dir=destination.parent))
    try:
        Image.fromarray(weight_bytes, mode='RGBA').save(stage / 'weights.png', format='PNG', optimize=False)
        for name in ('vegetation', 'rock'):
            Image.fromarray(density_bytes[name], mode='L').save(stage / f'{name}.png', format='PNG', optimize=False)
        np.save(stage / 'weights.npy', weights, allow_pickle=False)
        for name in ('vegetation', 'rock'):
            np.save(stage / f'{name}.npy', densities[name], allow_pickle=False)
        (stage / 'metadata.json').write_bytes(metadata_bytes)
        if sum(path.stat().st_size for path in stage.iterdir()) > MAX_OUTPUT_BYTES:
            raise ValueError('biome export exceeds output byte bound')
        atomic_publish._rename_no_replace(stage, destination)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return metadata
