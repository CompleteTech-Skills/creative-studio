"""Bounded, conservative thermal relaxation of existing terrain samples."""
from dataclasses import dataclass
import math

import numpy as np

from scene3d_terrain import Heightfield


@dataclass(frozen=True)
class ThermalErosionResult:
    """Independent height and signed delta arrays; slope is rise/run, not degrees."""
    heights: np.ndarray
    delta: np.ndarray
    residual_slope: float
    converged: bool
    iterations: int


def thermal_erosion(terrain, talus_angle_deg, *, max_iterations=1000):
    """Relax four-neighbor slopes with closed boundaries and no source mutation.

    Each simultaneous sweep transfers one eighth of each edge's excess height
    difference, with the threshold scaled by physical edge length. The stricter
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
            transfer = np.sign(difference) * np.maximum(np.abs(difference) - threshold, 0) / 8
            change[a] -= transfer
            change[b] += transfer
        h += change
        iterations += 1
        slope = steepest()
    return ThermalErosionResult(h, h - original, slope, slope <= limit + 1e-12, iterations)
