"""Crossfade already sampled cycles; no simulation or renderer is involved.

Inputs are corresponding samples in the same order and coordinate space:
rotations have shape (frames, bones, 4), in XYZW order, and positions have
shape (frames, vertices, 3), in the caller's distance units. The pre-roll
cycle immediately precedes the final cycle and has the same sampling layout.
All components must be real integers or floats exactly representable in float64.

The last ``blend_window_frames`` of the final cycle are crossfaded to the
same-index pre-roll samples, with weights from zero to one inclusive. Earlier
samples remain exact. The output contains the same number of frames; its last
and first *stored* samples are compared, not an invented terminal sample.
A failed measurement is returned to the caller, not treated as convergence.
"""
from dataclasses import dataclass
import math

import numpy as np

from rig_math import EPS, qangle, slerp


@dataclass(frozen=True)
class LoopBlendResult:
    rotations: np.ndarray
    positions: np.ndarray
    rotation_error_rad: float
    position_error: float
    passed: bool


def _sample_array(values):
    # Preserve individual types in mixed sequences until integers have been checked.
    source = np.asarray(values, dtype=None if isinstance(values, np.ndarray) else object)
    if source.dtype.kind not in 'iufO':
        raise ValueError('samples must be real numbers')
    if source.dtype.kind == 'O':
        for value in source.flat:
            if isinstance(value, (int, np.integer)):
                # NumPy integer/float comparisons can round both operands.
                value = int(value)
            elif not isinstance(value, (float, np.floating)):
                raise ValueError('samples must be real numbers')
            if float(value) != value:
                raise ValueError('inexact float64 sample')
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        result = source.astype(np.float64, copy=False)
        if (source.dtype.kind in 'iu' and source.itemsize >= 8
                or source.dtype.kind == 'f' and source.itemsize > 8):
            if not np.array_equal(result.astype(source.dtype), source):
                raise ValueError('inexact float64 sample')
    return result


def blend_sampled_cycles(pre_rotations, pre_positions, final_rotations, final_positions,
                         *, blend_window_frames, rotation_threshold_rad, position_threshold):
    """Return a blended copy and maximum last-to-first errors (radians and distance).

    Thresholds are separate, finite nonnegative quantities in their respective
    units. Correspondence of bone/vertex identity and timing is the caller's
    responsibility; matching array shapes alone cannot establish it.
    """
    try:
        pr, pp, fr, fp = (_sample_array(a) for a in
                          (pre_rotations, pre_positions, final_rotations, final_positions))
    except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
        raise ValueError('samples must be rectangular real arrays exactly representable in float64') from exc
    if (fr.ndim != 3 or fp.ndim != 3 or fr.shape[-1] != 4 or fp.shape[-1] != 3
            or pr.shape != fr.shape or pp.shape != fp.shape
            or fr.shape[0] != fp.shape[0] or fr.shape[0] < 3
            or fr.shape[1] + fp.shape[1] == 0):
        raise ValueError('cycles must have matching frame and entity layouts')
    if any(not np.isfinite(a).all() for a in (pr, pp, fr, fp)):
        raise ValueError('samples must be finite')
    for rotations in (pr, fr):
        for q in rotations.reshape(-1, 4):
            norm = math.hypot(*q)
            if not math.isfinite(norm) or norm <= EPS or abs(norm - 1.) >= 1e-5:
                raise ValueError('rotations must be unit quaternions')
    if (isinstance(blend_window_frames, bool) or not isinstance(blend_window_frames, int)
            or not 2 <= blend_window_frames < fr.shape[0]):
        raise ValueError('blend window must be between 2 and frame count minus 1')
    for threshold in (rotation_threshold_rad, position_threshold):
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
            raise ValueError('thresholds must be finite and nonnegative')

    rotations, positions = fr.copy(), fp.copy()
    start = fr.shape[0] - blend_window_frames
    for i in range(start + 1, fr.shape[0]):
        weight = (i - start) / (blend_window_frames - 1)
        for j in range(fr.shape[1]):
            if not np.array_equal(fr[i, j], pr[i, j]):
                if i == fr.shape[0] - 1:
                    rotations[i, j] = -pr[i, j] if np.dot(fr[i, j], pr[i, j]) < 0 else pr[i, j]
                else:
                    rotations[i, j] = slerp(fr[i, j], pr[i, j], weight)
        # Convex combination avoids overflow from subtracting opposing extremes.
        for j in range(fp.shape[1]):
            if not np.array_equal(fp[i, j], pp[i, j]):
                positions[i, j] = (1. - weight) * fp[i, j] + weight * pp[i, j]
    rotation_error = max((qangle(a, b) for a, b in zip(rotations[-1], rotations[0])), default=0.)
    position_error = max((math.dist(a, b) for a, b in zip(positions[-1], positions[0])), default=0.)
    return LoopBlendResult(rotations, positions, rotation_error, position_error,
                           rotation_error <= rotation_threshold_rad and position_error <= position_threshold)
