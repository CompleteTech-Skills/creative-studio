"""Post-extraction Taubin smoothing for closed indexed triangle surfaces.

This module does not construct a voxel grid or extract a surface. The caller
owns connectivity and any attributes; this stage returns new positions only.
"""
from __future__ import annotations

import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_geometry import mesh_edges


def taubin_smooth(positions, triangles, iterations=4, *, limits=None):
    """Return float64 positions after synchronous (0.5, -0.53) steps.

    Each undirected edge contributes one neighbor in each direction. Inputs
    are not modified. Edge-closedness is checked, but self-intersections,
    vertex manifoldness and geometric quality are not established here.
    """
    budget = dict(DEFAULT_LIMITS)
    require(limits is None or isinstance(limits, dict), 'MODEL3D_TOPOLOGY_LIMIT',
            'Limits must be a mapping.')
    if limits is not None:
        for key, value in limits.items():
            require(key in budget and type(value) is int and 0 < value <= budget[key],
                    'MODEL3D_TOPOLOGY_LIMIT', 'Limits must be positive integers no greater than defaults.')
            budget[key] = value
    require(type(iterations) is int and 0 <= iterations <= budget['solver_iterations'],
            'MODEL3D_TOPOLOGY_LIMIT', 'Invalid smoothing iteration count.')
    require(isinstance(positions, np.ndarray) and isinstance(triangles, np.ndarray)
            and positions.ndim == triangles.ndim == 2
            and positions.shape[1:] == triangles.shape[1:] == (3,)
            and positions.dtype.kind in 'fiu' and triangles.dtype.kind in 'iu',
            'MODEL3D_TOPOLOGY', 'Expected numeric positions and integer triangles.')
    nv, nt = len(positions), len(triangles)
    # Includes conservative allowances for mesh_edges sorting, adjacency,
    # float64 work arrays, indices and inputs before any large allocation.
    require(nv <= budget['vertices'] and nt <= budget['triangles']
            and nv * 256 + nt * 2048 <= budget['memory_bytes'],
            'MODEL3D_TOPOLOGY_LIMIT', 'Smoothing exceeds the topology budget.')
    require(nv > 0 and nt > 0 and np.isfinite(positions).all()
            and np.all(triangles < nv) and np.all(triangles >= 0),
            'MODEL3D_TOPOLOGY', 'Positions and indices must be finite and valid.')
    require(np.all(triangles[:, 0] != triangles[:, 1])
            and np.all(triangles[:, 1] != triangles[:, 2])
            and np.all(triangles[:, 2] != triangles[:, 0]),
            'MODEL3D_TOPOLOGY', 'Triangles must have distinct indices.')
    faces = np.sort(triangles, axis=1)
    require(len(np.unique(faces, axis=0)) == nt,
            'MODEL3D_TOPOLOGY', 'Surface must not contain duplicate triangles.')
    edges, counts = mesh_edges(triangles)
    require(np.all(counts == 2), 'MODEL3D_TOPOLOGY', 'Surface must be closed along every edge.')
    degree = np.bincount(edges.ravel().astype(np.intp), minlength=nv)
    require(np.all(degree > 0), 'MODEL3D_TOPOLOGY', 'Isolated vertices cannot be smoothed.')
    with np.errstate(over='ignore', invalid='ignore'):
        result = positions.astype(np.float64, copy=True)
        require(np.isfinite(result).all(), 'MODEL3D_TOPOLOGY', 'Positions exceed float64 range.')
        for _ in range(iterations):
            for factor in (0.5, -0.53):
                # Differences reduce cancellation under translation. Accumulate
                # from the same source array for the entire half step.
                delta = result[edges[:, 1]] - result[edges[:, 0]]
                sums = np.zeros_like(result)
                np.add.at(sums, edges[:, 0], delta)
                np.add.at(sums, edges[:, 1], -delta)
                result = result + factor * (sums / degree[:, None])
                require(np.isfinite(result).all(), 'MODEL3D_TOPOLOGY',
                        'Smoothing produced nonfinite positions.')
    return result
