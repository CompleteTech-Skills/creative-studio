"""Bounded offline numerical inspection for already decoded gas grids."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any


class GasMetricsError(ValueError):
    """Invalid domain, samples, coverage, or inspection budget."""


def _grid_values(grid: Any, resolution: tuple[int, int, int]):
    """Yield flat or nested z/y/x grids without making a second grid copy."""
    nx, ny, nz = resolution
    shape = getattr(grid, 'shape', None)
    if shape is not None:
        if tuple(shape) not in ((nz, ny, nx), (nx * ny * nz,)):
            raise GasMetricsError('grid shape does not match domain resolution')
        flat = getattr(grid, 'flat', None)
        if flat is not None:
            yield from flat
            return
    if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes, bytearray)):
        raise GasMetricsError('grid must be a sequence')
    count = nx * ny * nz
    if len(grid) == count and (not grid or not isinstance(grid[0], Sequence)):
        yield from grid
        return
    yield from _nested(grid, (nz, ny, nx))


def _nested(value, shape):
    if not shape:
        yield value
        return
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or len(value) != shape[0]:
        raise GasMetricsError('grid shape does not match domain resolution')
    for item in value:
        yield from _nested(item, shape[1:])


def _value(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise GasMetricsError(name + ' values must be finite and nonnegative')
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise GasMetricsError(name + ' values must be finite and nonnegative')
    return result


def _validate_grid(grid: Any, resolution: tuple[int, int, int], name: str) -> None:
    count = math.prod(resolution)
    seen = 0
    for raw in _grid_values(grid, resolution):
        if seen >= count:
            raise GasMetricsError('grid contains too many cells')
        _value(raw, name)
        seen += 1
    if seen != count:
        raise GasMetricsError('grid cell count does not match domain resolution')


def inspect_gas_cache(domain: Mapping[str, Any], samples, expected_sample_times,
                      *, max_cells_per_frame: int, max_total_cells: int) -> dict:
    """Inspect ordered decoded density and optional flame grids.

    `domain` has `resolution`, `size`, `transform.translation`, and
    `combustion`. Grids are flat sequences or nested z/y/x sequences. Expected
    sample times must match exactly and in order. Budgets count density cells
    and every supplied flame grid before any field reduction. Only the previous
    density grid and current grid are retained. Density change is the absolute
    L1 difference integrated over cell volume. Y centroids are canonical world
    coordinates including the domain translation.
    """
    try:
        resolution = tuple(domain['resolution'])
        size = tuple(float(v) for v in domain['size'])
        transform = domain['transform']
        translation = tuple(float(v) for v in transform['translation'])
        rotation = tuple(float(v) for v in transform.get('rotation', (0, 0, 0, 1)))
        combustion = domain['combustion']
    except (KeyError, TypeError, ValueError) as exc:
        raise GasMetricsError('invalid gas domain metadata') from exc
    if len(resolution) != 3 or any(type(n) is not int or n <= 0 for n in resolution):
        raise GasMetricsError('resolution must contain three positive integers')
    if len(size) != 3 or len(translation) != 3 or len(rotation) != 4 or any(not math.isfinite(v) or v <= 0 for v in size) or any(not math.isfinite(v) for v in translation + rotation) or type(combustion) is not bool:
        raise GasMetricsError('invalid gas domain metadata')
    qnorm = math.sqrt(math.fsum(v * v for v in rotation))
    if qnorm == 0:
        raise GasMetricsError('domain rotation must be a nonzero quaternion')
    qx, qy, qz, qw = (v / qnorm for v in rotation)
    world_y_x = 2 * (qx * qy + qz * qw)
    world_y_y = 1 - 2 * (qx * qx + qz * qz)
    world_y_z = 2 * (qy * qz - qx * qw)
    if type(max_cells_per_frame) is not int or type(max_total_cells) is not int or min(max_cells_per_frame, max_total_cells) < 0:
        raise GasMetricsError('cell budgets must be nonnegative integers')
    expected = tuple(expected_sample_times)
    if any(not isinstance(t, Real) or not math.isfinite(float(t)) for t in expected):
        raise GasMetricsError('expected sample times must be finite numbers')
    count = math.prod(resolution)
    if count > max_cells_per_frame or count * len(expected) > max_total_cells:
        raise GasMetricsError('gas inspection cell budget exceeded')
    # Preflight coverage, budgets, and every input value before reductions.
    # Re-iterating keeps grid memory constant instead of retaining the cache.
    if iter(samples) is samples:
        raise GasMetricsError('samples must be a re-iterable ordered stream')
    flame_frames = 0
    seen_frames = 0
    for sample, time in zip(samples, expected):
        seen_frames += 1
        if not isinstance(sample, Mapping) or sample.get('time') != time:
            raise GasMetricsError('sample times must match expected ordered times')
        if 'density' not in sample:
            raise GasMetricsError('density grid is required for every sample')
        has_flame = sample.get('flame') is not None
        flame_frames += has_flame
        if count * (1 + int(has_flame)) > max_cells_per_frame:
            raise GasMetricsError('gas inspection cell budget exceeded')
        _validate_grid(sample['density'], resolution, 'density')
        if has_flame:
            _validate_grid(sample['flame'], resolution, 'flame')
    if seen_frames != len(expected) or sum(1 for _ in samples) != len(expected):
        raise GasMetricsError('sample coverage does not match expected times')
    measured_cells = count * len(expected) + count * flame_frames
    if measured_cells > max_total_cells:
        raise GasMetricsError('gas inspection cell budget exceeded')

    nx, ny, nz = resolution
    cell_volume = math.prod(size) / count
    dx, dy, dz = size[0] / nx, size[1] / ny, size[2] / nz
    output, previous, previous_flame = [], None, None
    any_density = False
    for sample in samples:
        total = weighted_y = 0.0
        current = []
        nonzero = 0
        for index, raw in enumerate(_grid_values(sample['density'], resolution)):
            value = _value(raw, 'density')
            current.append(value)
            total += value
            if value:
                nonzero += 1
                ix = index % nx
                iy = (index // nx) % ny
                iz = index // (nx * ny)
                local_x, local_y, local_z = (ix + .5) * dx, (iy + .5) * dy, (iz + .5) * dz
                world_y = (translation[1] + world_y_x * local_x + world_y_y * local_y + world_y_z * local_z)
                weighted_y += value * world_y
        if len(current) != count:
            raise GasMetricsError('grid cell count does not match domain resolution')
        any_density |= bool(nonzero)
        change = None if previous is None else math.fsum(abs(a-b) for a, b in zip(current, previous)) * cell_volume
        previous = current
        flame = sample.get('flame')
        flame_change = None
        if flame is None:
            flame_status, flame_activity = ('missing', None) if combustion else ('not-required', None)
            previous_flame = None
        else:
            flame_total = 0.0
            flame_values = []
            seen = 0
            for raw in _grid_values(flame, resolution):
                flame_value = _value(raw, 'flame')
                flame_values.append(flame_value)
                flame_total += flame_value
                seen += 1
            if seen != count:
                raise GasMetricsError('grid cell count does not match domain resolution')
            flame_activity = flame_total * cell_volume
            flame_status = 'active' if flame_total else 'empty'
            if previous_flame is not None:
                flame_change = math.fsum(abs(a-b) for a, b in zip(flame_values, previous_flame)) * cell_volume
            previous_flame = flame_values
        output.append(dict(time=sample['time'], density_integral=total * cell_volume,
                           vertical_centroid=weighted_y / total if total else None,
                           flame_activity=flame_activity, flame_status=flame_status, flame_change=flame_change,
                           density_status='measurable' if nonzero else 'empty', density_change=change))
    evolving = any(row['density_change'] not in (None, 0) or row['flame_change'] not in (None, 0) for row in output)
    missing_flame = combustion and any(row['flame_status'] == 'missing' for row in output)
    status = 'missing-flame-data' if missing_flame else 'evolving' if evolving else 'unchanged' if any_density else 'empty'
    return dict(status=status, frames=output, volume_status='measurable' if any_density else 'empty',
                cell_count=count, inspected_cells=measured_cells)
