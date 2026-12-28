"""Compose already sampled NLA rotations, without interpreting a timeline.

Rotations are finite unit XYZW quaternions in the rig's right-handed,
column-vector convention. For ADD, the local delta is inverse(base) * edited;
we SLERP identity to that delta and postmultiply underlying by the result.
Thus the delta acts in the underlying rotation's local frame. REPLACE SLERPs
underlying to edited on the shortest arc. Quaternion signs are immaterial.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from rig_errors import require
from rig_math import IDENTITY_Q, qinverse, qmul, quaternion, slerp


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
    if mode == 'REPLACE':
        return slerp(underlying, edited, weight)
    require(base is not None, 'RIG_NLA_BASE', 'Additive rotation requires a base sample.')
    base = quaternion(base, strict=True)
    delta = quaternion(qmul(qinverse(base), edited))
    return quaternion(qmul(underlying, slerp(IDENTITY_Q, delta, weight)))
