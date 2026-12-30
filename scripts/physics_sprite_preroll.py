"""Run persistent spring-chain pre-roll cycles and measure a blended loop seam."""
from dataclasses import dataclass
from collections.abc import Sequence
import math
import operator
import numpy as np

@dataclass(frozen=True)
class SpringPrerollResult:
    previous_positions: np.ndarray
    final_positions: np.ndarray
    raw_seam_error: float
    blended_seam_error: float
    passed: bool
    blend_result: object


def preroll_spring_chain(root_period, rest_segments, *, warmup_cycles, fps,
                         substeps, stiffness, drag, damping, max_angle_rad,
                         gravity, blend_window_frames, position_threshold):
    """Solve repeated root periods continuously and measure the final seam.

    For a warm start, the immediately preceding and final N-sample periods are
    returned in root-to-tip entity order. A cold start returns the same cycle
    as its previous reference. ``passed`` keeps failed convergence visible.
    """
    if isinstance(warmup_cycles, bool):
        raise ValueError('warmup_cycles must be a nonnegative integer')
    try:
        warmup_cycles = operator.index(warmup_cycles)
    except TypeError as exc:
        raise ValueError('warmup_cycles must be a nonnegative integer') from exc
    if warmup_cycles < 0:
        raise ValueError('warmup_cycles must be a nonnegative integer')
    if (isinstance(position_threshold, bool)
            or not isinstance(position_threshold, (int, float))
            or not math.isfinite(position_threshold) or position_threshold < 0):
        raise ValueError('position_threshold must be finite and nonnegative')
    # Bound the input before converting it: a small view or a large Python
    # sequence must not trigger unbounded allocation during normalization.
    if isinstance(root_period, np.ndarray):
        if root_period.ndim != 2 or root_period.shape[1:] != (3,) or not 3 <= root_period.shape[0] <= 10000:
            raise ValueError('root_period must contain 3 to 10000 3D samples')
    elif (not isinstance(root_period, Sequence) or isinstance(root_period, (str, bytes))
          or not 3 <= len(root_period) <= 10000
          or any(not isinstance(row, (Sequence, np.ndarray)) or len(row) != 3
                 for row in root_period)):
        raise ValueError('root_period must contain 3 to 10000 3D samples')
    try:
        roots = np.asarray(root_period, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('root_period must be a finite vector sequence') from exc
    if roots.ndim != 2 or roots.shape[1:] != (3,) or roots.shape[0] < 3:
        raise ValueError('root_period must contain at least three 3D samples')
    if not np.isfinite(roots).all():
        raise ValueError('root_period must be finite')
    cycles = warmup_cycles + 1
    if cycles > 10000 // roots.shape[0]:
        raise ValueError('repeated root samples exceed solver frame limit')
    if (isinstance(blend_window_frames, bool) or not isinstance(blend_window_frames, int)
            or not 2 <= blend_window_frames < roots.shape[0]):
        raise ValueError('blend window must be between 2 and period length minus 1')

    # Optional solver and blend imports stay isolated until called.
    from physics_spring_chain import solve_chain
    from physics_sprite_loop_bake import blend_sampled_cycles

    trajectory = solve_chain(np.tile(roots, (cycles, 1)), rest_segments,
                             fps=fps, substeps=substeps, stiffness=stiffness,
                             drag=drag, damping=damping,
                             max_angle_rad=max_angle_rad, gravity=gravity)
    period = roots.shape[0]
    if warmup_cycles:
        previous = trajectory[(warmup_cycles - 1) * period:warmup_cycles * period].copy()
    else:
        # A cold start has no penultimate cycle; compare the final cycle with
        # itself so it remains an unblended baseline with measurable raw seam.
        previous = trajectory[:period].copy()
    final = trajectory[warmup_cycles * period:(warmup_cycles + 1) * period].copy()
    raw_error = max((math.dist(a, b) for a, b in zip(final[-1], final[0])), default=0.)
    # Reuse the shared positional crossfade with a constant identity rotation.
    rotations = np.zeros((period, 1, 4), dtype=np.float64)
    rotations[:, 0, 3] = 1.
    blend = blend_sampled_cycles(
        rotations, previous, rotations, final,
        blend_window_frames=blend_window_frames,
        rotation_threshold_rad=0., position_threshold=position_threshold)
    return SpringPrerollResult(previous, final, raw_error, blend.position_error,
                               blend.passed, blend)
