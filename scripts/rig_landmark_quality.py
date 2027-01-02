"""Quality checks for principal axes estimated from semantic mesh regions.

The first principal axis is useful only when the largest two singular values
are separated. ``DEFAULT_AXIS_GAP_RATIO`` expresses that separation relative
to the region's own scale, so uniformly rescaling the mesh does not change the
decision. PCA also leaves the sign of an axis arbitrary; the template direction
must provide a non-orthogonal reference before the axis is oriented.
"""
from __future__ import annotations

import numpy as np


# Require a 5% singular-value gap. Below this, small sampling changes can rotate
# the leading axis substantially, so bounds-based placement is safer.
DEFAULT_AXIS_GAP_RATIO = 0.05
# A dot product closer to zero leaves the PCA sign effectively undecidable.
DEFAULT_DIRECTION_ALIGNMENT = 0.05


def reliable_oriented_axis(points, reference_direction, *,
                           gap_ratio=DEFAULT_AXIS_GAP_RATIO,
                           min_alignment=DEFAULT_DIRECTION_ALIGNMENT):
    """Return a unit principal axis, or ``None`` when its fit is ambiguous.

    ``points`` is an ``(N, 3)`` point array. The leading singular value must
    exceed the second by at least ``gap_ratio`` of the leading value. The
    resulting axis is signed toward ``reference_direction`` only when their
    absolute dot product is at least ``min_alignment``. Both checks are
    dimensionless, making the decision invariant to uniform scale and vertex
    ordering. Invalid shapes, non-finite values, degenerate point clouds,
    invalid tolerances and unresolved axes all return ``None``.
    """
    values = np.asarray(points, dtype=float)
    reference = np.asarray(reference_direction, dtype=float)
    if (values.ndim != 2 or values.shape[1:] != (3,) or len(values) < 2 or
            reference.shape != (3,) or not np.isfinite(values).all() or
            not np.isfinite(reference).all()):
        return None
    if (not np.isfinite(gap_ratio) or not 0 <= gap_ratio < 1 or
            not np.isfinite(min_alignment) or not 0 <= min_alignment <= 1):
        return None

    centered = values - values.mean(axis=0)
    _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
    if len(singular_values) < 2 or singular_values[0] <= 0:
        return None
    if (singular_values[0] - singular_values[1]) / singular_values[0] < gap_ratio:
        return None

    ref_length = np.linalg.norm(reference)
    if not np.isfinite(ref_length) or ref_length <= 0:
        return None
    axis = axes[0]
    alignment = float(np.dot(axis, reference / ref_length))
    if abs(alignment) < min_alignment:
        return None
    if alignment < 0:
        axis = -axis
    return axis
