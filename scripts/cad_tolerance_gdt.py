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
    for a shaft; LMC uses the other diameter. RFS has no bonus. Both supplied
    sizes must be within limits for every modifier. Limit and tolerance boundaries
    are inclusive. Inputs are treated as their supplied floating-point values;
    deviations up to two ulps of the computed allowed tolerance above the
    boundary pass to account for rounding in the sum and distance. No allowance
    is made for uncertainty in the measured diameters. Malformed inputs raise
    ValueError.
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
            or largest_inscribed_m > smallest_circumscribed_m or nominal_tolerance_m < 0):
        raise ValueError("invalid size limits, measured sizes or tolerance")
    if surface not in ("hole", "shaft") or modifier not in ("MMC", "LMC", "RFS"):
        raise ValueError("invalid surface or material modifier")

    deviation = 2 * math.hypot(dx_m, dy_m)
    in_limits = minimum_m <= largest_inscribed_m <= smallest_circumscribed_m <= maximum_m
    bonus = 0.0
    if in_limits and modifier != "RFS":
        use_inscribed = (surface == "hole") == (modifier == "MMC")
        if use_inscribed:
            upper, lower = largest_inscribed_m, minimum_m
        else:
            upper, lower = maximum_m, smallest_circumscribed_m
        bonus = upper - lower
    allowed = nominal_tolerance_m + bonus
    if not math.isfinite(deviation) or not math.isfinite(allowed):
        raise ValueError("calculated result is not finite")
    # Do not turn diameter-scale input uncertainty into extra position tolerance.
    rounding = 2 * math.ulp(allowed) if allowed else 0.0
    passed = in_limits and deviation - allowed <= rounding
    return TruePositionResult(deviation, bonus, allowed, passed)
