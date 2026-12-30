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


def extract_stream_network(filled_dem, receivers, accumulation, request):
    """Extract deterministic basin IDs and connected D8 stream reaches.

    Grid arrays use the same ``(z, x)`` alignment as the DEM. ``request`` is
    validated against the watershed contract before any network is returned.
    """
    from terrain_hydrology_contracts import validate

    validate(request)
    if request.get('kind') != 'hydrology-watershed-spec':
        raise ValueError('Expected a hydrology-watershed-spec request.')
    dem = np.asarray(filled_dem, dtype=float)
    target = np.asarray(receivers)
    counts = np.asarray(accumulation)
    if dem.ndim != 2 or min(dem.shape) < 2 or not np.isfinite(dem).all():
        raise ValueError('DEM must contain a finite grid at least 2 by 2.')
    rows, cols = dem.shape
    if request['grid_width'] != cols or request['grid_height'] != rows:
        raise ValueError('Watershed request dimensions must match the DEM.')
    if target.shape != (rows, cols, 2) or not np.issubdtype(target.dtype, np.integer):
        raise ValueError('Receivers must be an integer (rows, columns, 2) grid.')
    if counts.shape != dem.shape or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError('Accumulation must be an integer grid matching the DEM.')

    indegree = np.zeros(dem.shape, dtype=np.int64)
    invalid = np.zeros(dem.shape, dtype=bool)
    for z in range(rows):
        for x in range(cols):
            nz, nx = map(int, target[z, x])
            if (nz, nx) == (-1, -1):
                continue
            if not (0 <= nz < rows and 0 <= nx < cols and max(abs(nz-z), abs(nx-x)) == 1):
                invalid[z, x] = True
                continue
            indegree[nz, nx] += 1
    queue = deque((z, x) for z in range(rows) for x in range(cols) if indegree[z, x] == 0)
    topo = []
    while queue:
        z, x = queue.popleft()
        topo.append((z, x))
        nz, nx = map(int, target[z, x])
        if 0 <= nz < rows and 0 <= nx < cols and max(abs(nz-z), abs(nx-x)) == 1:
            indegree[nz, nx] -= 1
            if indegree[nz, nx] == 0:
                queue.append((nz, nx))
    cyclic = indegree > 0
    outlets = sorted((z, x) for z in range(rows) for x in range(cols)
                     if tuple(target[z, x]) == (-1, -1) and _boundary(z, x, rows, cols))
    id_for_outlet = {point: i for i, point in enumerate(outlets)}
    basin_ids = np.full(dem.shape, -1, dtype=np.int64)
    for z, x in reversed(topo):
        nz, nx = map(int, target[z, x])
        if invalid[z, x] or cyclic[z, x]:
            continue
        if (nz, nx) == (-1, -1):
            if (z, x) in id_for_outlet:
                basin_ids[z, x] = id_for_outlet[(z, x)]
        elif 0 <= nz < rows and 0 <= nx < cols:
            basin_ids[z, x] = basin_ids[nz, nx]
    outlet_totals = {outlet: int(counts[outlet]) for outlet in outlets}
    covered = (basin_ids >= 0) & ~invalid & ~cyclic
    for outlet, total in outlet_totals.items():
        basin = id_for_outlet[outlet]
        cells = basin_ids == basin
        if int(np.count_nonzero(cells)) != total:
            covered[cells] = False
            basin_ids[cells] = -1

    stream_mask = (counts >= request['min_stream_accumulation']) & covered
    child_count = np.zeros(dem.shape, dtype=np.int64)
    for z, x in topo:
        nz, nx = map(int, target[z, x])
        if stream_mask[z, x] and 0 <= nz < rows and 0 <= nx < cols:
            child_count[nz, nx] += 1
    boundary = np.fromfunction(lambda z, x: (z == 0) | (x == 0) |
                               (z == rows - 1) | (x == cols - 1), dem.shape,
                               dtype=int).astype(bool)
    vertices = stream_mask & ((child_count != 1) | boundary)
    reaches = []
    for z, x in zip(*np.nonzero(vertices)):
        nz, nx = map(int, target[z, x])
        if not (0 <= nz < rows and 0 <= nx < cols and stream_mask[nz, nx]):
            continue
        points = [(int(z), int(x))]
        current = (nz, nx)
        while True:
            points.append(current)
            if vertices[current]:
                break
            cz, cx = current
            tz, tx = map(int, target[cz, cx])
            if not (0 <= tz < rows and 0 <= tx < cols and stream_mask[tz, tx]):
                break
            current = (tz, tx)
        reaches.append({'points': points, 'basin_id': int(basin_ids[z, x]),
                        'accumulation': int(counts[points[-1]])})

    strahler = None
    if request['export_strahler_order']:
        strahler = np.zeros(dem.shape, dtype=np.int64)
        incoming = [[] for _ in range(rows * cols)]
        for z, x in topo:
            if not stream_mask[z, x]:
                continue
            orders = incoming[z * cols + x]
            high = max(orders, default=0)
            strahler[z, x] = high + 1 if high and orders.count(high) > 1 else max(1, high)
            nz, nx = map(int, target[z, x])
            if 0 <= nz < rows and 0 <= nx < cols and stream_mask[nz, nx]:
                incoming[nz * cols + nx].append(int(strahler[z, x]))
        for reach in reaches:
            reach['strahler_order'] = int(strahler[reach['points'][-1]])
    return {'basin_ids': basin_ids, 'outlet_totals': outlet_totals,
            'stream_mask': stream_mask, 'reaches': reaches,
            'strahler_order': strahler, 'unresolved_mask': ~covered,
            'covered': covered}
