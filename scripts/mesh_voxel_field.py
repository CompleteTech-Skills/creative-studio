"""Bounded conservative voxelization and solid classification for triangle meshes.

The module creates an occupancy field only; extraction, smoothing and
attribute transfer belong to the caller.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import require


@dataclass(frozen=True)
class VoxelField:
    """Boolean occupancy sampled at voxel centers."""
    inside: np.ndarray
    origin: np.ndarray
    spacing: float

    @property
    def dimensions(self):
        return self.inside.shape

    @property
    def volume(self):
        return float(np.count_nonzero(self.inside) * self.spacing ** 3)

    def contains(self, points):
        """Sample occupancy at metric points; points outside the grid are false."""
        values = np.asarray(points, dtype=np.float64)
        require(values.shape[-1:] == (3,) and np.isfinite(values).all(),
                'MODEL3D_TOPOLOGY', 'Sample points must be finite 3D coordinates.')
        scalar = values.ndim == 1
        values = values.reshape((-1, 3))
        index = np.floor((values - self.origin) / self.spacing).astype(np.int64)
        shape = np.asarray(self.inside.shape)
        valid = np.all((index >= 0) & (index < shape), axis=-1)
        result = np.zeros(valid.shape, dtype=bool)
        if np.any(valid):
            ix = index[valid]
            result[valid] = self.inside[ix[:, 0], ix[:, 1], ix[:, 2]]
        result = result.reshape(np.asarray(points).shape[:-1])
        return bool(result) if scalar else result


def _budget(limits):
    require(limits is None or isinstance(limits, dict), 'MODEL3D_TOPOLOGY_LIMIT',
            'Limits must be a mapping.')
    result = dict(DEFAULT_LIMITS)
    result.update(max_voxels=8_000_000, max_work_units=100_000_000)
    if limits:
        for key, value in limits.items():
            require(key in result and type(value) is int and 0 < value <= result[key],
                    'MODEL3D_TOPOLOGY_LIMIT', 'Limits must be positive integers no greater than defaults.')
            result[key] = value
    return result


def _overlap(tri, center, half):
    """Triangle/AABB separating-axis test; touching counts as coverage."""
    v = tri - center
    edges = (v[1] - v[0], v[2] - v[1], v[0] - v[2])
    axes = [np.eye(3)[i] for i in range(3)] + [np.cross(edges[0], edges[1])]
    axes.extend(np.cross(edge, axis) for edge in edges for axis in np.eye(3))
    for axis in axes:
        if not np.any(axis):
            continue
        projection = v @ axis
        radius = half * np.abs(axis).sum()
        if projection.min() > radius or projection.max() < -radius:
            return False
    return True


def voxelize_mesh(positions, triangles, pitch, *, limits=None, open_geometry='reject'):
    """Voxelize a mesh union with a finite grid and work budget.

    Closed shells are classified by flooding the complement of conservative
    triangle coverage from the grid boundary. This makes overlapping and
    nested shells a union regardless of triangle winding. Open meshes are
    rejected by default; ``open_geometry='surface'`` returns covered cells
    only and makes no claim about their interior.
    """
    budget = _budget(limits)
    require(isinstance(positions, np.ndarray) and isinstance(triangles, np.ndarray)
            and positions.ndim == triangles.ndim == 2
            and positions.shape[1:] == triangles.shape[1:] == (3,)
            and positions.dtype.kind in 'fiu' and triangles.dtype.kind in 'iu',
            'MODEL3D_TOPOLOGY', 'Expected numeric positions and integer triangles.')
    require(type(pitch) in (int, float) and math.isfinite(pitch) and pitch > 0,
            'MODEL3D_TOPOLOGY', 'Pitch must be finite and positive.')
    nv, nt = len(positions), len(triangles)
    require(nv > 0 and nt > 0 and nv <= budget['vertices'] and nt <= budget['triangles']
            and nv * 256 + nt * 2048 <= budget['memory_bytes'],
            'MODEL3D_TOPOLOGY_LIMIT', 'Mesh exceeds the topology budget.')
    require(np.isfinite(positions).all() and np.all(triangles >= 0) and np.all(triangles < nv),
            'MODEL3D_TOPOLOGY', 'Positions and indices must be finite and valid.')
    require(open_geometry in ('reject', 'surface'), 'MODEL3D_TOPOLOGY',
            "open_geometry must be 'reject' or 'surface'.")
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    closed = bool(np.all(counts == 2))
    require(closed or open_geometry == 'surface', 'MODEL3D_TOPOLOGY',
            'Open or nonmanifold geometry requires open_geometry="surface".')
    p = positions.astype(np.float64, copy=False)
    require(np.isfinite(p).all(), 'MODEL3D_TOPOLOGY',
            'Positions must be representable as finite float64 coordinates.')
    low, high = p.min(axis=0), p.max(axis=0)
    extent = high - low
    require(np.isfinite(extent).all(), 'MODEL3D_TOPOLOGY_LIMIT',
            'Mesh bounds exceed the finite grid range.')
    # Check ratios as Python floats before integer conversion; tiny pitches and
    # extreme bounds must reject cleanly instead of overflowing int64.
    ratios = [float(axis) / float(pitch) for axis in extent]
    require(all(math.isfinite(value) and value <= budget['max_voxels'] for value in ratios),
            'MODEL3D_TOPOLOGY_LIMIT', 'Voxel dimensions exceed the voxel ceiling.')
    origin = low - pitch
    require(np.isfinite(origin).all(), 'MODEL3D_TOPOLOGY_LIMIT',
            'Padded grid origin exceeds the finite coordinate range.')
    dimensions = np.asarray([max(1, math.ceil(value) + 3) for value in ratios], dtype=np.int64)
    nvox = math.prod(map(int, dimensions))
    # The fill queue stores Python coordinate tuples in addition to the two
    # dense masks. Reserve a conservative per-cell amount for that live set.
    require(nvox <= budget['max_voxels'] and nvox * 192 <= budget['memory_bytes'],
            'MODEL3D_TOPOLOGY_LIMIT', 'Voxel field exceeds the voxel or memory ceiling.')
    # Bound the candidate SAT tests by the full triangle AABB cell spans before
    # allocating the dense shell grid. This is conservative but truly bounds
    # the work even for a large triangle spanning most of a large field.
    work = 0
    for face in triangles:
        tri = p[face]
        lo = np.maximum(0, np.floor((tri.min(axis=0) - origin) / pitch - .5).astype(int))
        hi = np.minimum(dimensions - 1,
                        np.ceil((tri.max(axis=0) - origin) / pitch + .5).astype(int))
        spans = [max(0, int(b) - int(a) + 1) for a, b in zip(lo, hi)]
        work += math.prod(spans)
        require(work <= budget['max_work_units'], 'MODEL3D_TOPOLOGY_LIMIT',
                'Voxelization exceeds the work ceiling.')
    shell = np.zeros(tuple(dimensions), dtype=bool)
    for face in triangles:
        tri = p[face]
        lo = np.maximum(0, np.floor((tri.min(axis=0) - origin) / pitch - .5).astype(int))
        hi = np.minimum(dimensions - 1, np.ceil((tri.max(axis=0) - origin) / pitch + .5).astype(int))
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    center = origin + (np.array([i, j, k]) + .5) * pitch
                    if _overlap(tri, center, pitch * .5):
                        shell[i, j, k] = True
    if not closed:
        return VoxelField(shell, origin, float(pitch))
    outside = np.zeros_like(shell)
    queue = deque()
    for axis in range(3):
        for side in (0, -1):
            sl = [slice(None)] * 3
            sl[axis] = side
            for ijk in np.argwhere(~shell[tuple(sl)]):
                cell = list(map(int, ijk))
                cell.insert(axis, 0 if side == 0 else int(dimensions[axis]) - 1)
                cell = tuple(cell)
                if not outside[cell]:
                    outside[cell] = True
                    queue.append(cell)
    while queue:
        x, y, z = queue.popleft()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            a, b, c = x + dx, y + dy, z + dz
            if (0 <= a < dimensions[0] and 0 <= b < dimensions[1] and 0 <= c < dimensions[2]
                    and not shell[a, b, c] and not outside[a, b, c]):
                outside[a, b, c] = True
                queue.append((a, b, c))
    return VoxelField(shell | ~outside, origin, float(pitch))
