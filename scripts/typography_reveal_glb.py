"""Export a scale-only reveal for already positioned glyph meshes.

Glyph shaping, extrusion and subtitle timing belong to their existing callers.
This exporter animates node scale only; it does not animate material opacity.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rig_gltf import GltfBuilder
from typography_motion import Reveal, sample_glyph

MAX_REVEAL_SAMPLES = 10001
MAX_GLYPHS = 256


def _glyph_data(glyph):
    """Validate one positioned mesh record and return float32 vertices, faces, pivot."""
    if not isinstance(glyph, dict) or set(glyph) != {'positions', 'indices', 'pivot'}:
        raise ValueError('Each glyph must contain positions, indices and pivot')
    try:
        positions = np.asarray(glyph['positions'], dtype=np.float64)
        raw_indices = np.asarray(glyph['indices'])
        pivot = np.asarray(glyph['pivot'], dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Glyph mesh values must be numeric arrays') from exc
    if (positions.ndim != 2 or positions.shape[1] != 3 or not 3 <= len(positions) <= 1_000_000
            or not np.isfinite(positions).all() or np.max(np.abs(positions)) > 1_000_000):
        raise ValueError('Glyph positions must be a bounded finite Nx3 array')
    if raw_indices.ndim == 2 and raw_indices.shape[1:] == (3,):
        raw_indices = raw_indices.reshape(-1)
    if (raw_indices.ndim != 1 or raw_indices.dtype.kind not in 'iu' or len(raw_indices) < 3
            or len(raw_indices) % 3 or (raw_indices.dtype.kind == 'i' and np.any(raw_indices < 0))
            or len(raw_indices) > 3_000_000 or np.any(raw_indices >= len(positions))
            or np.any(raw_indices > np.iinfo(np.uint32).max)):
        raise ValueError('Glyph indices must contain bounded triangles referencing positions')
    indices = raw_indices.astype(np.uint32)
    if pivot.shape != (3,) or not np.isfinite(pivot).all() or np.max(np.abs(pivot)) > 1_000_000:
        raise ValueError('Glyph pivot must be a bounded finite 3-vector')
    local = (positions - pivot).astype(np.float32)
    pivot32 = pivot.astype(np.float32)
    if not np.isfinite(local).all() or not np.isfinite(pivot32).all():
        raise ValueError('Glyph values exceed float32 range')
    return local, indices, pivot32


def export_reveal_glb(glyphs, destination: str | Path, reveal: Reveal = Reveal(), *, fps: float = 30):
    """Write a GLB with per-glyph scale reveal animation.

    Each glyph is ``{'positions': Nx3, 'indices': triangle_indices, 'pivot': xyz}``.
    Positions and pivots use the authored glTF coordinate system. Vertices are
    stored relative to the pivot and the node is translated back to it, so scale
    changes glyph dimensions without moving letter spacing. Animation samples
    integer frames and stores seconds as float32. Opacity is not animated.
    """
    if not isinstance(glyphs, (list, tuple)) or len(glyphs) > MAX_GLYPHS:
        raise ValueError('Glyphs must be a list or tuple within the glyph limit')
    if not isinstance(reveal, Reveal):
        raise ValueError('reveal must be a Reveal')
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be a positive finite number')
    fps = float(fps)
    end_frame = reveal.duration + max(0, len(glyphs) - 1) * reveal.stagger
    sample_count = end_frame + 1
    if sample_count > MAX_REVEAL_SAMPLES:
        raise ValueError('Reveal exceeds the maximum sample count')
    times = (np.arange(sample_count, dtype=np.float64) / fps).astype(np.float32)
    if not np.isfinite(times).all() or (len(times) > 1 and not np.all(np.diff(times) > 0)):
        raise ValueError('Reveal seconds must remain strictly increasing as float32')

    checked = [_glyph_data(glyph) for glyph in glyphs]
    builder = GltfBuilder()
    nodes, meshes, samplers, channels = [], [], [], []
    time_accessor = builder.accessor(times, 'SCALAR', bounds=True)
    for index, (positions, indices, pivot) in enumerate(checked):
        position_accessor = builder.accessor(positions, 'VEC3', target=34962, bounds=True)
        index_accessor = builder.accessor(indices, 'SCALAR', component=5125, target=34963)
        mesh_index = len(meshes)
        meshes.append({'name': f'glyph-{index}', 'primitives': [{'attributes': {'POSITION': position_accessor},
                                                                  'indices': index_accessor}]})
        node_index = len(nodes)
        nodes.append({'name': f'glyph-{index}', 'mesh': mesh_index, 'translation': pivot.tolist(),
                      'scale': [1.0, 1.0, 1.0]})
        scales = np.asarray([[sample_glyph(frame, index, reveal)[0]] * 3
                             for frame in range(sample_count)], dtype=np.float32)
        output_accessor = builder.accessor(scales, 'VEC3')
        sampler_index = len(samplers)
        samplers.append({'input': time_accessor, 'output': output_accessor, 'interpolation': 'LINEAR'})
        channels.append({'sampler': sampler_index, 'target': {'node': node_index, 'path': 'scale'}})

    builder.json['nodes'] = nodes
    builder.json['meshes'] = meshes
    builder.json['scenes'] = [{'nodes': list(range(len(nodes)))}]
    builder.json['scene'] = 0
    if channels:
        builder.json['animations'] = [{'name': 'typography-scale-reveal', 'samplers': samplers,
                                       'channels': channels}]
    return builder.write(destination)
