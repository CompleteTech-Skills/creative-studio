"""Bounded, conservative thermal relaxation of existing terrain samples."""
from dataclasses import dataclass
import math
import random

import numpy as np

from scene3d_terrain import Heightfield
from terrain_hydrology_contracts import validate as validate_hydrology_settings


@dataclass(frozen=True)
class ThermalErosionResult:
    """Independent height and signed delta arrays; slope is rise/run, not degrees."""
    heights: np.ndarray
    delta: np.ndarray
    residual_slope: float
    converged: bool
    iterations: int


def thermal_erosion(terrain, talus_angle_deg, *, max_iterations=1000, transfer_divisor=8):
    """Relax four-neighbor slopes with closed boundaries and no source mutation.

    Each simultaneous sweep transfers a bounded fraction of each edge's excess
    height difference, with the threshold scaled by physical edge length. The stricter
    per-axis threshold ensures both components of each terrain triangle can
    satisfy its talus limit. Stop as soon as the actual triangle slope does so;
    the iteration budget can instead leave an explicitly reported residual.
    """
    if not isinstance(terrain, Heightfield):
        raise ValueError('terrain must be a Heightfield')
    if (type(talus_angle_deg) not in (int, float) or
            not math.isfinite(talus_angle_deg) or not 0 <= talus_angle_deg < 89):
        raise ValueError('talus angle must be finite and in [0, 89) degrees')
    if type(max_iterations) is not int or not 0 <= max_iterations <= 10000:
        raise ValueError('iteration budget must be an integer in [0, 10000]')
    if type(transfer_divisor) is not int or not 4 <= transfer_divisor <= 8:
        raise ValueError('transfer divisor must be an integer in [4, 8]')
    h = np.array(terrain.heights, dtype=np.float64, copy=True)
    if h.shape != (terrain.resolution, terrain.resolution) or not np.isfinite(h).all():
        raise ValueError('heightfield samples must be finite and match its resolution')
    original = h.copy()
    dx = terrain.width / (terrain.resolution - 1)
    dz = terrain.depth / (terrain.resolution - 1)
    limit = math.tan(math.radians(talus_angle_deg))
    threshold_x = limit * dx / math.sqrt(2)
    threshold_z = limit * dz / math.sqrt(2)

    def steepest():
        first = np.hypot((h[:-1, 1:] - h[:-1, :-1]) / dx,
                         (h[1:, :-1] - h[:-1, :-1]) / dz)
        second = np.hypot((h[1:, 1:] - h[1:, :-1]) / dx,
                          (h[1:, 1:] - h[:-1, 1:]) / dz)
        return float(max(first.max(), second.max()))

    slope = steepest()
    iterations = 0
    while slope > limit + 1e-12 and iterations < max_iterations:
        change = np.zeros_like(h)
        for a, b, threshold in (( (slice(None), slice(None, -1)), (slice(None), slice(1, None)), threshold_x),
                                ( (slice(None, -1), slice(None)), (slice(1, None), slice(None)), threshold_z)):
            difference = h[a] - h[b]
            transfer = (np.sign(difference) *
                        np.maximum(np.abs(difference) - threshold, 0) / transfer_divisor)
            change[a] -= transfer
            change[b] += transfer
        h += change
        iterations += 1
        slope = steepest()
    return ThermalErosionResult(h, h - original, slope, slope <= limit + 1e-12, iterations)


@dataclass(frozen=True)
class HydraulicErosionResult:
    """Hydraulic and thermal output; wear records sediment removed by droplets."""
    heights: np.ndarray
    delta: np.ndarray
    flow_wear: np.ndarray
    converged: bool


def hydraulic_erosion(terrain, settings):
    """Run a seeded, bounded droplet pass followed by thermal stabilization.

    ``settings`` is a validated ``terrain-erosion-spec`` request. Droplet
    coordinates use grid units; gradients divide by the corresponding physical
    sample spacing so rectangular terrain behaves correctly.
    """
    if not isinstance(terrain, Heightfield):
        raise ValueError('terrain must be a Heightfield')
    validate_hydrology_settings(settings)
    n = terrain.resolution
    if settings['grid_width'] != n or settings['grid_height'] != n:
        raise ValueError('erosion grid dimensions must match Heightfield samples')
    # Bound total interpreted work before allocating per-grid scratch arrays.
    # 32 steps limits 50k droplets to 1.6m samples while allowing gullies.
    max_steps = 32
    if settings['droplet_count'] * max_steps > 1_600_000 or n * n > 2048 * 2048:
        raise ValueError('hydraulic erosion work budget exceeded')
    if n * n * 3 * 8 > 128 * 1024 * 1024:
        raise ValueError('hydraulic erosion scratch budget exceeded')
    original = np.asarray(terrain.heights, dtype=np.float64).copy()
    if original.shape != (n, n) or not np.isfinite(original).all():
        raise ValueError('heightfield samples must be finite and match its resolution')
    h = original.copy()
    wear = np.zeros_like(h)
    dx, dz = terrain.width / (n - 1), terrain.depth / (n - 1)
    rng = random.Random(settings['seed'])
    inertia = float(settings['inertia'])
    capacity_scale = float(settings['sediment_capacity'])
    erode_speed = float(settings['erode_speed'])
    deposit_speed = float(settings['deposit_speed'])
    evaporation = float(settings['evaporation'])

    def sample(x, z):
        ix = min(int(x), n - 2); iz = min(int(z), n - 2)
        tx, tz = x - ix, z - iz
        a, b = h[iz, ix], h[iz, ix + 1]
        c, d = h[iz + 1, ix], h[iz + 1, ix + 1]
        height = (a * (1 - tx) * (1 - tz) + b * tx * (1 - tz) +
                  c * (1 - tx) * tz + d * tx * tz)
        gx = ((b - a) * (1 - tz) + (d - c) * tz) / dx
        gz = ((c - a) * (1 - tx) + (d - b) * tx) / dz
        return height, gx, gz, ix, iz, tx, tz

    def deposit_grid(ix, iz, tx, tz, amount):
        h[iz, ix] += amount * (1-tx) * (1-tz)
        h[iz, ix+1] += amount * tx * (1-tz)
        h[iz+1, ix] += amount * (1-tx) * tz
        h[iz+1, ix+1] += amount * tx * tz

    for _ in range(settings['droplet_count']):
        x, z = rng.uniform(0, n - 1), rng.uniform(0, n - 1)
        vx = vz = water = 1.0
        sediment = 0.0
        for _step in range(max_steps):
            height, gx, gz, ix, iz, tx, tz = sample(x, z)
            # Convert physical gradients back to grid-coordinate direction
            # components; a cell can have a different X and Z world length.
            vx = vx * inertia - gx * dx * (1 - inertia)
            vz = vz * inertia - gz * dz * (1 - inertia)
            length = math.hypot(vx, vz)
            if length < 1e-12:
                # A tiny seeded perturbation lets flat starts move without
                # turning direction into a grid-axis preference.
                angle = rng.random() * math.tau
                vx, vz = math.cos(angle), math.sin(angle)
            else:
                vx /= length; vz /= length
            nx, nz = x + vx, z + vz
            if nx < 0 or nz < 0 or nx >= n - 1 or nz >= n - 1:
                deposit_grid(ix, iz, tx, tz, sediment)
                break
            next_height, _, _, _, _, _, _ = sample(nx, nz)
            drop = height - next_height
            capacity = min(capacity_scale, max(drop, 0.0) * capacity_scale) * water
            if sediment > capacity or drop <= 0:
                amount = min(sediment, (sediment - capacity) * deposit_speed)
                deposit_grid(ix, iz, tx, tz, amount)
                sediment -= amount
            elif drop > 0:
                amount = min(drop * erode_speed, max(capacity - sediment, 0.0))
                if amount:
                    take = amount / 4
                    h[iz, ix] -= take; h[iz, ix+1] -= take
                    h[iz+1, ix] -= take; h[iz+1, ix+1] -= take
                    wear[iz:iz+2, ix:ix+2] += take
                    sediment += amount
            x, z = nx, nz
            water *= 1 - evaporation
            if water <= 1e-4:
                _, _, _, ix, iz, tx, tz = sample(x, z)
                deposit_grid(ix, iz, tx, tz, sediment)
                break
        else:
            _, _, _, ix, iz, tx, tz = sample(x, z)
            deposit_grid(ix, iz, tx, tz, sediment)

    # Hydraulic deposition can redistribute material beyond Heightfield's
    # construction envelope. Hand the finite work grid to the existing thermal
    # solver without clipping or discarding sediment.
    interim = object.__new__(Heightfield)
    interim.width, interim.depth, interim.resolution = terrain.width, terrain.depth, n
    interim.elevation_limit, interim.heights = terrain.elevation_limit, h
    thermal = thermal_erosion(interim, settings['talus_angle_deg'],
                              max_iterations=10000, transfer_divisor=4)
    final = thermal.heights.astype(np.float32)
    delta = (final.astype(np.float64) - original).astype(np.float32)
    wear32 = wear.astype(np.float32)
    if not np.isfinite(final).all() or not np.isfinite(delta).all() or not np.isfinite(wear32).all():
        raise ValueError('hydraulic erosion produced non-finite samples')
    return HydraulicErosionResult(final, delta, wear32, thermal.converged)
