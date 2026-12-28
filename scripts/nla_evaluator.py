"""Compose already sampled NLA rotations, without interpreting a timeline.

Rotations are finite unit XYZW quaternions in the rig's right-handed,
column-vector convention. For ADD, the local delta is inverse(base) * edited;
we SLERP identity to that delta and postmultiply underlying by the result.
Thus the delta acts in the underlying rotation's local frame. REPLACE SLERPs
underlying to edited on the shortest arc. Quaternion signs are immaterial.
At an exact half-turn, choose the local axis whose first nonzero XYZ
component is positive.
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Sequence

import numpy as np

from rig_errors import require
from rig_math import qmul, quaternion, vector


def _local_delta(reference: np.ndarray, edited: np.ndarray) -> np.ndarray:
    # Positive normalization factors cancel when we normalize the product.
    # Keep the original components until the arc and axis are decided.
    conjugate = reference * [-1, -1, -1, 1]
    delta = qmul(conjugate, edited)
    # For near-unit inputs the sum of absolute dot terms is at most
    # 1.00001 squared. Eight ulps safely cover product and addition errors.
    if abs(delta[3]) <= 8 * math.ulp(1.0):
        exact = qmul([Fraction(v) for v in conjugate.tolist()],
                     [Fraction(v) for v in edited.tolist()])
        # Decide before conversion, even if a product underflows in float64.
        if next(exact[i] for i in (3, 0, 1, 2) if exact[i]) < 0:
            exact = -exact
        delta = exact.astype(float)
    return quaternion(delta)


def _weighted_delta(delta: np.ndarray, weight: float) -> np.ndarray:
    # Interpolate identity to the local delta on the shortest arc. atan2
    # retains small angles even when the scalar component rounds to one.
    if delta[3] < 0:
        delta = -delta
    angle = math.atan2(math.hypot(*delta[:3]), delta[3])

    def sinc(value: float) -> float:
        return math.sin(value) / value if value else 1.0

    scale = weight * sinc(weight * angle) / sinc(angle)
    return np.r_[delta[:3] * scale, math.cos(weight * angle)]


def compose_rotation(underlying: Sequence[float], edited: Sequence[float],
                     weight: float, mode: str, *, base: Sequence[float] | None = None) -> np.ndarray:
    """Return a unit rotation for one sampled layer and a weight in [0, 1].

    ADD requires the sampled reference rotation in ``base``; REPLACE uses
    only ``underlying`` and ``edited``. Sampling and weight envelopes belong
    to the caller. Inputs are validated even at the weight endpoints.
    """
    require(mode in ('ADD', 'REPLACE'), 'RIG_NLA_MODE', 'Unsupported rotation blend mode.')
    require(isinstance(weight, (int, float, np.integer, np.floating))
            and math.isfinite(weight) and 0 <= weight <= 1,
            'RIG_NLA_WEIGHT', 'Blend weight must be finite and in [0, 1].')
    weight = float(weight)  # Keep NumPy scalars from rounding the angle to float16 or float32.
    reference = vector(underlying, 4)
    underlying = quaternion(reference, strict=True)
    edited = vector(edited, 4)
    quaternion(edited, strict=True)
    if mode == 'ADD':
        require(base is not None, 'RIG_NLA_BASE', 'Additive rotation requires a base sample.')
        reference = vector(base, 4)
        quaternion(reference, strict=True)
    delta = _local_delta(reference, edited)
    return quaternion(qmul(underlying, _weighted_delta(delta, weight)))
