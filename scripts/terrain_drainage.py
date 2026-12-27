"""Priority-Flood conditioning and deterministic D8 drainage for heightfields.

Arrays are indexed (z, x). Boundary cells are outlets. Flow targets are absolute
(z, x) indices, with (-1, -1) at outlets; accumulation counts include the cell
itself. ``dx`` and ``dz`` are the physical distances between adjacent samples.
"""
from collections import deque
import heapq
import math

import numpy as np


_NEIGHBORS = tuple((z, x) for z in (-1, 0, 1) for x in (-1, 0, 1)
                   if (z, x) != (0, 0))


def _neighbors(z, x, rows, cols):
    for dz, dx in _NEIGHBORS:
        nz, nx = z + dz, x + dx
        if 0 <= nz < rows and 0 <= nx < cols:
            yield nz, nx


def _boundary(z, x, rows, cols):
    return z == 0 or x == 0 or z == rows - 1 or x == cols - 1


def fill_depressions(heightfield):
    """Return filled elevations and lake depths without changing the heightfield."""
    source = np.asarray(heightfield.heights, dtype=float)
    if source.ndim != 2 or min(source.shape) < 2 or not np.isfinite(source).all():
        raise ValueError('Heightfield must contain a finite grid at least 2 by 2.')
    filled = source.copy()
    rows, cols = source.shape
    visited = np.zeros(source.shape, dtype=bool)
    heap = []
    for z in range(rows):
        for x in range(cols):
            if _boundary(z, x, rows, cols):
                visited[z, x] = True
                heapq.heappush(heap, (filled[z, x], z, x))
    while heap:
        height, z, x = heapq.heappop(heap)
        for nz, nx in _neighbors(z, x, rows, cols):
            if not visited[nz, nx]:
                visited[nz, nx] = True
                filled[nz, nx] = max(source[nz, nx], height)
                heapq.heappush(heap, (filled[nz, nx], nz, nx))
    return filled, filled - source


def d8_flow_accumulation(filled_dem, *, dx=1.0, dz=1.0):
    """Return D8 targets and upstream cell counts for a conditioned DEM.

    Choose the steepest physical downhill slope, with row/column tie breaks.
    On flats, route towards the nearest lower spill or boundary, then break ties
    by row and column. A DEM with a closed flat or pit raises ValueError.
    """
    dem = np.asarray(filled_dem, dtype=float)
    if dem.ndim != 2 or min(dem.shape) < 2 or not np.isfinite(dem).all():
        raise ValueError('DEM must contain a finite grid at least 2 by 2.')
    if not (math.isfinite(dx) and dx > 0 and math.isfinite(dz) and dz > 0):
        raise ValueError('Cell spacing must be finite and positive.')
    rows, cols = dem.shape
    distance = np.full(dem.shape, -1, dtype=np.int64)
    queue = deque()
    for z in range(rows):
        for x in range(cols):
            if (_boundary(z, x, rows, cols) or
                    any(dem[nz, nx] < dem[z, x] for nz, nx in _neighbors(z, x, rows, cols))):
                distance[z, x] = 0
                queue.append((z, x))
    while queue:
        z, x = queue.popleft()
        for nz, nx in _neighbors(z, x, rows, cols):
            if distance[nz, nx] < 0 and dem[nz, nx] == dem[z, x]:
                distance[nz, nx] = distance[z, x] + 1
                queue.append((nz, nx))
    if (distance < 0).any():
        raise ValueError('DEM contains a closed depression; fill it first.')

    targets = np.full((rows, cols, 2), -1, dtype=np.int64)
    indegree = np.zeros(dem.shape, dtype=np.int64)
    for z in range(1, rows - 1):
        for x in range(1, cols - 1):
            lower = []
            flat = []
            for nz, nx in _neighbors(z, x, rows, cols):
                drop = dem[z, x] - dem[nz, nx]
                if drop > 0:
                    slope = drop / math.hypot((nx - x) * dx, (nz - z) * dz)
                    lower.append((-slope, nz, nx))
                elif drop == 0 and distance[nz, nx] < distance[z, x]:
                    flat.append((distance[nz, nx], nz, nx))
            _, nz, nx = min(lower or flat)
            targets[z, x] = (nz, nx)
            indegree[nz, nx] += 1
    counts = np.ones(dem.shape, dtype=np.int64)
    queue = deque((z, x) for z in range(rows) for x in range(cols) if not indegree[z, x])
    while queue:
        z, x = queue.popleft()
        nz, nx = targets[z, x]
        if nz >= 0:
            counts[nz, nx] += counts[z, x]
            indegree[nz, nx] -= 1
            if indegree[nz, nx] == 0:
                queue.append((nz, nx))
    return targets, counts
