"""Bounded orthographic silhouette comparison for native indexed meshes."""
from __future__ import annotations

import math
import numpy as np

_DEFAULT_DIRECTIONS = ('x', 'y', 'z')
_MAX_PIXELS = 4_194_304
_DEFAULT_MAX_WORK = 100_000_000


def _validated_mesh(mesh):
    """Return private validated position/triangle arrays without changing input."""
    meshes = getattr(mesh, 'meshes', None)
    if meshes is None:
        meshes = (mesh,)
    if not isinstance(meshes, (tuple, list)) or not meshes:
        raise ValueError('Inputs must be native meshes or nonempty native geometries.')
    position_parts = []
    triangle_parts = []
    offset = 0
    for item in meshes:
        raw_positions = np.asarray(getattr(item, 'positions', None))
        raw_triangles = np.asarray(getattr(item, 'triangles', None))
        if raw_positions.dtype.kind not in 'iuf' or raw_triangles.dtype.kind not in 'iu':
            raise ValueError('Mesh positions must be real numbers and triangle indices must be integers.')
        try:
            positions = raw_positions.astype(np.float64, copy=False)
            triangles = raw_triangles.astype(np.int64, copy=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Inputs must have representable numeric positions and triangle indices.') from exc
        if positions.ndim != 2 or positions.shape[1:] != (3,) or triangles.ndim != 2 or triangles.shape[1:] != (3,):
            raise ValueError('Mesh positions and triangles must have shapes (n, 3) and (m, 3).')
        if not np.isfinite(positions).all():
            raise ValueError('Mesh positions must be finite.')
        if triangles.size and (int(triangles.min()) < 0 or int(triangles.max()) >= len(positions)):
            raise ValueError('Triangle indices must reference existing positions.')
        position_parts.append(positions.copy())
        triangle_parts.append(triangles.copy() + offset)
        offset += len(positions)
    return np.concatenate(position_parts), np.concatenate(triangle_parts)


def _rasterize(positions, triangles, axes, bounds, width, height):
    mask = np.zeros((height, width), dtype=bool)
    if not len(triangles):
        return mask
    lo, hi = bounds
    span = hi - lo
    # A zero projected span is an edge-on view, handled by the caller.
    points = (positions[:, axes] - lo) / span * np.array([width, height], dtype=float)
    xs = np.arange(width, dtype=float) + 0.5
    ys = np.arange(height, dtype=float) + 0.5
    for tri in triangles:
        p = points[tri]
        area = (p[1, 0]-p[0, 0])*(p[2, 1]-p[0, 1]) - (p[1, 1]-p[0, 1])*(p[2, 0]-p[0, 0])
        if abs(area) <= 1e-12:
            continue
        xmin = max(0, int(math.floor(float(p[:, 0].min()) - 0.5)))
        xmax = min(width - 1, int(math.ceil(float(p[:, 0].max()) - 0.5)))
        ymin = max(0, int(math.floor(float(p[:, 1].min()) - 0.5)))
        ymax = min(height - 1, int(math.ceil(float(p[:, 1].max()) - 0.5)))
        if xmin > xmax or ymin > ymax:
            continue
        xx, yy = np.meshgrid(xs[xmin:xmax+1], ys[ymin:ymax+1])
        e0 = (p[1, 0]-p[0, 0])*(yy-p[0, 1]) - (p[1, 1]-p[0, 1])*(xx-p[0, 0])
        e1 = (p[2, 0]-p[1, 0])*(yy-p[1, 1]) - (p[2, 1]-p[1, 1])*(xx-p[1, 0])
        e2 = (p[0, 0]-p[2, 0])*(yy-p[2, 1]) - (p[0, 1]-p[2, 1])*(xx-p[2, 0])
        inside = ((e0 >= -1e-10) & (e1 >= -1e-10) & (e2 >= -1e-10)) | ((e0 <= 1e-10) & (e1 <= 1e-10) & (e2 <= 1e-10))
        mask[ymin:ymax+1, xmin:xmax+1] |= inside
    return mask


def compare_silhouettes(source_mesh, simplified_mesh, resolution=(64, 64), directions=None,
                        max_work=_DEFAULT_MAX_WORK):
    """Compare two meshes in a shared orthographic frame.

    ``directions`` is a sequence drawn from ``x``, ``y`` and ``z``; each name
    denotes the view axis. Coverage metrics are fractions of the corresponding
    mesh's covered pixels. ``difference`` is an RGB uint8 image: source-only
    pixels are red, shared pixels white, and candidate-only pixels blue.
    """
    if (not isinstance(resolution, (tuple, list)) or len(resolution) != 2 or
            any(type(v) is not int or v < 1 or v > 2048 for v in resolution)):
        raise ValueError('resolution must contain integer width and height in 1..2048.')
    width, height = resolution
    pixels = width * height
    if pixels > _MAX_PIXELS:
        raise ValueError('Requested raster exceeds the pixel workload limit.')
    if type(max_work) is not int or max_work < 1:
        raise ValueError('max_work must be a positive integer.')
    if directions is None:
        directions = _DEFAULT_DIRECTIONS
    if not isinstance(directions, (tuple, list)) or not directions or any(d not in _DEFAULT_DIRECTIONS for d in directions) or len(set(directions)) != len(directions):
        raise ValueError('directions must be unique axis names from x, y and z.')
    a_pos, a_tri = _validated_mesh(source_mesh)
    b_pos, b_tri = _validated_mesh(simplified_mesh)
    work = pixels * (len(a_tri) + len(b_tri)) * len(directions)
    if work > max_work:
        raise ValueError('Silhouette raster workload exceeds max_work.')
    views = []
    for direction in directions:
        axes = {'x': (1, 2), 'y': (0, 2), 'z': (0, 1)}[direction]
        if not len(a_tri) and not len(b_tri):
            empty = np.zeros((height, width), dtype=bool)
            views.append(dict(direction=direction, status='empty', iou=1.0,
                              lost_coverage=0.0, added_coverage=0.0,
                              intersection=0, union=0, source_mask=empty,
                              simplified_mask=empty.copy(), difference=np.zeros((height,width,3),dtype=np.uint8)))
            continue
        all_positions = [p[:, axes] for p, t in ((a_pos,a_tri),(b_pos,b_tri)) if len(t)]
        joined = np.concatenate(all_positions, axis=0)
        lo, hi = joined.min(axis=0), joined.max(axis=0)
        span = hi - lo
        if np.any(span <= np.finfo(float).eps * np.maximum(1.0, np.maximum(np.abs(lo), np.abs(hi)))):
            empty = np.zeros((height, width), dtype=bool)
            views.append(dict(direction=direction, status='edge_on', iou=1.0,
                              lost_coverage=0.0, added_coverage=0.0,
                              intersection=0, union=0, source_mask=empty,
                              simplified_mask=empty.copy(), difference=np.zeros((height,width,3),dtype=np.uint8)))
            continue
        source = _rasterize(a_pos, a_tri, axes, (lo,hi), width, height)
        simplified = _rasterize(b_pos, b_tri, axes, (lo,hi), width, height)
        common = source & simplified
        lost, added = source & ~simplified, simplified & ~source
        n_intersection, n_union = int(common.sum()), int((source | simplified).sum())
        source_count, simplified_count = int(source.sum()), int(simplified.sum())
        diff = np.zeros((height,width,3), dtype=np.uint8)
        diff[common] = 255
        diff[lost, 0] = 255
        diff[added, 2] = 255
        edge_on = (bool(len(a_tri) and source_count == 0) or
                   bool(len(b_tri) and simplified_count == 0))
        views.append(dict(direction=direction, status='edge_on' if edge_on else 'ok',
                          iou=1.0 if n_union == 0 else n_intersection / n_union,
                          lost_coverage=0.0 if source_count == 0 else int(lost.sum()) / source_count,
                          added_coverage=0.0 if simplified_count == 0 else int(added.sum()) / simplified_count,
                          intersection=n_intersection, union=n_union,
                          source_mask=source, simplified_mask=simplified, difference=diff))
    return dict(resolution=(width,height), views=views)
