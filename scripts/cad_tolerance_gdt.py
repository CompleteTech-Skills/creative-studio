"""True position of a measured cylinder already expressed in a datum frame.

All lengths are in metres. The caller supplies the largest inscribed and
smallest circumscribed cylinder diameters; this module does not fit points.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TruePositionResult:
    deviation_m: float
    bonus_m: float
    allowed_tolerance_m: float
    passed: bool


def evaluate_true_position(*, largest_inscribed_m, smallest_circumscribed_m,
                           minimum_m, maximum_m, surface, modifier,
                           dx_m, dy_m, nominal_tolerance_m):
    """Evaluate diametral position and size against the given tolerance.

    MMC uses the inscribed diameter for a hole and the circumscribed diameter
    for a shaft; LMC uses the other diameter. RFS has no bonus and requires
    both supplied sizes to be within limits. Limit and tolerance boundaries
    are inclusive. Malformed inputs raise ValueError.
    """
    values = (largest_inscribed_m, smallest_circumscribed_m, minimum_m,
              maximum_m, dx_m, dy_m, nominal_tolerance_m)
    try:
        valid = all(not isinstance(value, bool) and math.isfinite(value) for value in values)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError("measurements must be finite numbers")
    if (minimum_m <= 0 or maximum_m < minimum_m or largest_inscribed_m <= 0
            or smallest_circumscribed_m <= 0 or nominal_tolerance_m < 0):
        raise ValueError("invalid size limits, measured sizes or tolerance")
    if surface not in ("hole", "shaft") or modifier not in ("MMC", "LMC", "RFS"):
        raise ValueError("invalid surface or material modifier")

    deviation = 2 * math.hypot(dx_m, dy_m)
    if modifier == "RFS":
        in_limits = all(minimum_m <= size <= maximum_m for size in
                        (largest_inscribed_m, smallest_circumscribed_m))
        bonus = 0.0
    else:
        use_inscribed = (surface == "hole") == (modifier == "MMC")
        size = largest_inscribed_m if use_inscribed else smallest_circumscribed_m
        in_limits = minimum_m <= size <= maximum_m
        bonus = (size - minimum_m if use_inscribed else maximum_m - size) if in_limits else 0.0
    allowed = nominal_tolerance_m + bonus
    if not math.isfinite(deviation) or not math.isfinite(allowed):
        raise ValueError("calculated result is not finite")
    return TruePositionResult(deviation, bonus, allowed, in_limits and deviation <= allowed)
