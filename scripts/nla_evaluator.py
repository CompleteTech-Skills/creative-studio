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

import math
from typing import Sequence

import numpy as np

from rig_errors import require
from rig_math import IDENTITY_Q, qmul, quaternion, slerp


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
    underlying = quaternion(underlying, strict=True)
    edited = quaternion(edited, strict=True)
    reference = underlying
    if mode == 'ADD':
        require(base is not None, 'RIG_NLA_BASE', 'Additive rotation requires a base sample.')
        reference = quaternion(base, strict=True)
    # Sum each component accurately: cancellation in either the scalar or
    # an axis component can otherwise reverse an exact half-turn's midpoint.
    x, y, z, w = reference
    a, b, c, d = edited
    delta = quaternion([
        math.fsum((w*a, -x*d, -y*c, z*b)),
        math.fsum((w*b, x*c, -y*d, -z*a)),
        math.fsum((w*c, -x*b, y*a, -z*d)),
        math.fsum((w*d, x*a, y*b, z*c)),
    ])
    if delta[3] == 0 and next(c for c in delta[:3] if c != 0) < 0:
        delta = -delta
    return quaternion(qmul(underlying, slerp(IDENTITY_Q, delta, weight)))
