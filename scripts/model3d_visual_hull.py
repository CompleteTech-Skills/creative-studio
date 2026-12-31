"""Bounded calibrated silhouette intersection on an explicit metric voxel grid.

Occupancy is inferred from binary image evidence. This module does not estimate
cameras, build a surface, or contact an external reconstruction service.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

import camera3d_math
from rig_errors import require


DEFAULT_MAX_CELLS = 2_000_000
DEFAULT_MAX_VIEW_WORK = 20_000_000
DEFAULT_CHUNK_SIZE = 16_384


def _whole(value, name, minimum=1, maximum=2**53 - 1):
    require(isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)) and int(value) == value
            and minimum <= value <= maximum,
            'MODEL3D_VISUAL_HULL', f'{name} must be a whole number in [{minimum}, {maximum}].')
    return int(value)


def _bounds(value):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        result = np.empty((0,))
    require(result.shape == (2, 3) and np.isfinite(result).all()
            and np.all(result[1] > result[0]), 'MODEL3D_VISUAL_HULL',
            'bounds must be finite [[min x,y,z], [max x,y,z]] with positive extents.')
    return result


def _view(view, index):
    require(isinstance(view, dict), 'MODEL3D_VISUAL_HULL', 'Each view must be an object.')
    identifier = view.get('id')
    require(isinstance(identifier, str) and identifier and len(identifier) <= 128
            and '\x00' not in identifier, 'MODEL3D_VISUAL_HULL',
            'Each view needs a nonempty source identifier.')
    mask = np.asarray(view.get('mask'))
    require(mask.ndim == 2 and mask.size > 0 and mask.shape[0] <= 16384
            and mask.shape[1] <= 16384 and mask.dtype.kind == 'b',
            'MODEL3D_VISUAL_HULL', 'Each view mask must be a bounded 2D boolean array.')
    coverage_value = view.get('coverage')
    if coverage_value is None:
        coverage = None
    else:
        coverage = np.asarray(coverage_value)
        require(coverage.shape == mask.shape and coverage.dtype.kind == 'b',
                'MODEL3D_VISUAL_HULL', 'View coverage must be a boolean mask matching its image.')
    require('world_matrix' in view and 'projection_matrix' in view,
            'MODEL3D_VISUAL_HULL', 'Every view requires calibrated world and projection matrices.')
    try:
        world = camera3d_math._matrix(view['world_matrix'], rigid=True)
        projection = camera3d_math._matrix(view['projection_matrix'])
    except (TypeError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        require(False, 'MODEL3D_VISUAL_HULL_CALIBRATION',
                f'Invalid calibration for view {identifier}: {exc}')
    return {'id': identifier, 'mask': mask, 'coverage': coverage,
            'world': world, 'projection': projection, 'inverse_world': np.linalg.inv(world)}


def carve_visual_hull(bounds, grid_shape, views, *, max_cells=DEFAULT_MAX_CELLS,
                      max_view_work=DEFAULT_MAX_VIEW_WORK, chunk_size=DEFAULT_CHUNK_SIZE):
    """Intersect calibrated binary silhouettes over metric voxel centers.

    Raster coordinates follow :mod:`camera3d_math`: origin at the top-left image
    edge, +X right and +Y down. A projected point is sampled from the pixel whose
    half-open unit square contains it (`floor(x), floor(y)`); this is equivalent
    to comparing it with pixel centers at `(column + .5, row + .5)`. A point
    outside a camera frustum, raster, or true `coverage` pixel is unknown and
    supplies neither foreground nor background evidence. A false mask value in
    known coverage is background. Retention requires at least one foreground
    observation and no known background observation. The result is only inferred
    occupancy; camera calibration and visual quality remain external evidence.
    """
    box = _bounds(bounds)
    require(isinstance(grid_shape, (list, tuple, np.ndarray)) and len(grid_shape) == 3,
            'MODEL3D_VISUAL_HULL', 'grid_shape must contain three dimensions.')
    shape = tuple(_whole(v, 'grid dimension', 1, 1_000_000) for v in grid_shape)
    cell_count = math.prod(shape)
    cell_limit = _whole(max_cells, 'max_cells')
    work_limit = _whole(max_view_work, 'max_view_work')
    chunk = _whole(chunk_size, 'chunk_size', 1, 1_000_000)
    require(cell_count <= cell_limit, 'MODEL3D_VISUAL_HULL_LIMIT',
            'Grid cell budget exceeded before voxel allocation.')
    require(isinstance(views, (list, tuple)) and len(views) > 0,
            'MODEL3D_VISUAL_HULL', 'At least one calibrated view is required.')
    require(len(views) <= 4096, 'MODEL3D_VISUAL_HULL_LIMIT',
            'View count exceeds the calibrated evidence limit.')
    require(cell_count * len(views) <= work_limit, 'MODEL3D_VISUAL_HULL_LIMIT',
            'Grid-by-view work budget exceeded before voxel allocation.')
    calibrated = [_view(view, i) for i, view in enumerate(views)]
    require(len({v['id'] for v in calibrated}) == len(calibrated),
            'MODEL3D_VISUAL_HULL', 'View source identifiers must be unique.')

    # Count per-view foreground/background evidence and pairwise contradictions
    # while keeping temporary point arrays bounded by `chunk`.
    xs, ys, zs = shape
    extent = box[1] - box[0]
    require(np.isfinite(extent).all(), 'MODEL3D_VISUAL_HULL',
            'Metric bounds must have finite representable extents.')
    foreground_counts = np.zeros(cell_count, dtype=np.uint32)
    background_counts = np.zeros(cell_count, dtype=np.uint32)
    contradictions = np.zeros(len(calibrated), dtype=np.int64)
    for start in range(0, cell_count, chunk):
        stop = min(start + chunk, cell_count)
        flat = np.arange(start, stop, dtype=np.int64)
        ix = flat // (ys * zs)
        iy = (flat // zs) % ys
        iz = flat % zs
        centers = box[0] + (np.column_stack((ix, iy, iz)) + 0.5) * extent / np.asarray(shape)
        fg = np.zeros((len(calibrated), stop-start), dtype=bool)
        bg = np.zeros_like(fg)
        for vi, view in enumerate(calibrated):
            camera = (view['inverse_world'] @ np.column_stack((centers, np.ones(stop-start))).T).T
            clip = (view['projection'] @ camera.T).T
            valid_w = np.isfinite(clip[:, 3]) & (np.abs(clip[:, 3]) >= 1e-12)
            ndc = np.zeros((stop-start, 3), dtype=np.float64)
            ndc[valid_w] = clip[valid_w, :3] / clip[valid_w, 3, None]
            inside = valid_w & (camera[:, 2] < 0) & np.all(ndc >= -1, axis=1) & np.all(ndc <= 1, axis=1)
            h, w = view['mask'].shape
            px = (ndc[:, 0] + 1) * w / 2
            py = (1 - ndc[:, 1]) * h / 2
            col = np.floor(px).astype(np.int64)
            row = np.floor(py).astype(np.int64)
            inside &= (col >= 0) & (col < w) & (row >= 0) & (row < h)
            indices = np.flatnonzero(inside)
            if len(indices):
                if view['coverage'] is not None:
                    covered = view['coverage'][row[indices], col[indices]]
                    indices = indices[covered]
            if len(indices):
                is_foreground = view['mask'][row[indices], col[indices]]
                fg[vi, indices[is_foreground]] = True
                bg[vi, indices[~is_foreground]] = True
        total_fg = fg.sum(axis=0)
        total_bg = bg.sum(axis=0)
        # Contradiction means at least one view says foreground while another
        # says known background; attribute the count to each participating view.
        conflict = (total_fg > 0) & (total_bg > 0)
        for vi in range(len(calibrated)):
            contradictions[vi] += np.count_nonzero(conflict & (fg[vi] | bg[vi]))
        foreground_counts[start:stop] = total_fg
        background_counts[start:stop] = total_bg

    kept = np.flatnonzero((foreground_counts > 0) & (background_counts == 0))
    cells = np.column_stack((kept // (ys * zs), (kept // zs) % ys, kept % zs)).astype(np.int64)
    return {
        'occupancy_label': 'inferred',
        'grid_shape': list(shape),
        'retained_count': int(len(kept)),
        'retained_cells': [tuple(int(v) for v in cell) for cell in cells],
        'contradictions': [dict(view_id=view['id'], count=int(contradictions[i]))
                           for i, view in enumerate(calibrated)],
    }
