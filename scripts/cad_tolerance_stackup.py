"""Analytical 1D tolerance stacks, independent of any input schema.

Each contributor has a signed sensitivity, nominal value, and lower/upper
signed deviations from nominal. Worst-case bounds use those deviations exactly.
For RSS, contributors are independent Gaussian variables centered at their
nominals; sigma is (upper - lower) / (2 * tolerance_sigma), with a default
of 3. Asymmetric bounds therefore affect worst case but do not shift the
assumed Gaussian mean. The Gaussian has unbounded tails; the reject estimate
is a model, not a guarantee that actual dimensions follow that distribution.
All dimensions and gap limits must use the same units.
"""

import math
import sys
from fractions import Fraction


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a finite number')
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f'{label} must be a finite number') from exc
    if not finite:
        raise ValueError(f'{label} must be a finite number')
    return value


def _standardized_gap(gap, spread):
    if not math.isfinite(float(gap)):
        raise ValueError('gap exceeds finite numerical range')
    try:
        return float(gap / spread)
    except OverflowError:
        # A distant limit can have a vanishing tail even with finite Cpk.
        return math.inf if gap > 0 else -math.inf


def _round_rss(variance, unit):
    # Floats in the selected exponent range are integer multiples of unit.
    # Compare squared values to avoid rounding the square root prematurely.
    unit = Fraction(unit)
    squared_units = variance / unit ** 2
    lower = math.isqrt(squared_units.numerator // squared_units.denominator)
    midpoint_squared = Fraction((2 * lower + 1) ** 2, 4)
    if squared_units > midpoint_squared or (squared_units == midpoint_squared and lower % 2):
        lower += 1
    return float(lower * unit)


def _scaled_tail_ppm(z):
    # Keep 32 extra exponent bits until both tails have been added.
    scale = 1_000_000 * 2**32
    if z < 37:
        return (scale / 2) * math.erfc(z / math.sqrt(2))
    if z > 40:
        return 0.0
    # Laplace's continued fraction for the Mills ratio. At z >= 37,
    # six levels bound the relative truncation error by 6! / z**12.
    denominator = z
    for level in range(6, 0, -1):
        denominator = z + level / denominator
    half_exponential = math.exp(-z*z / 4)
    return (scale * half_exponential / (math.sqrt(2 * math.pi) * denominator)
            * half_exponential)


def analyze_1d(contributors, *, min_gap, max_gap, cpk_target=None,
               tolerance_sigma=3):
    """Return worst case, Gaussian RSS, capability, PPM and variance ranking.

    Limits are inclusive. For zero spread Cpk is undefined (None): its target
    passes exactly when the deterministic value is within both limits. Variance
    percentages are zero when total variance is zero. Invalid or numerically
    unrepresentable inputs raise ValueError rather than emitting nonfinite JSON.
    """
    low = _number(min_gap, 'min_gap')
    high = _number(max_gap, 'max_gap')
    sigma = _number(tolerance_sigma, 'tolerance_sigma')
    target = None if cpk_target is None else _number(cpk_target, 'cpk_target')
    if low > high or sigma <= 0 or (target is not None and target < 0):
        raise ValueError('invalid limits, tolerance_sigma or cpk_target')

    mean_exact = min_exact = max_exact = Fraction(0)
    variance_exact = Fraction(0)
    variances = []
    scale = Fraction(0)
    names = set()
    try:
        for item in contributors:
            name = item['name']
            if not isinstance(name, str) or not name or name in names:
                raise ValueError('contributor names must be unique nonempty strings')
            names.add(name)
            nominal = _number(item['nominal'], 'nominal')
            sensitivity = _number(item['sensitivity'], 'sensitivity')
            lower = _number(item['lower'], 'lower')
            upper = _number(item['upper'], 'upper')
            if lower > 0 or upper < 0 or lower > upper:
                raise ValueError('tolerance deviations must bracket zero')
            sens = Fraction(sensitivity)
            center = sens * Fraction(nominal)
            ends = (sens * Fraction(lower), sens * Fraction(upper))
            mean_exact += center
            min_exact += center + min(ends)
            max_exact += center + max(ends)
            spread_exact = abs(sens) * (Fraction(upper) - Fraction(lower)) / (2 * Fraction(sigma))
            if spread_exact and float(spread_exact) == 0:
                raise ValueError('spread exceeds finite numerical range')
            scale = max(scale, spread_exact)
            variance = spread_exact ** 2
            variance_exact += variance
            variances.append((name, variance))
        mean, wc_min, wc_max = map(float, (mean_exact, min_exact, max_exact))
        # In units of the largest spread, variance lies between 1 and
        # the contributor count. Keep the scale exact through division.
        spread = Fraction(0)
        if scale:
            scaled_std = math.sqrt(variance_exact / scale ** 2)
            spread = scale * Fraction(scaled_std)
        if variance_exact >= (1 << 2046):
            # At or above 2**1023 the float spacing is fixed up to overflow.
            std = _round_rss(variance_exact, math.ulp(sys.float_info.max))
        elif scale and spread <= sys.float_info.min:
            std = _round_rss(variance_exact, math.ulp(0.0))
        else:
            std = float(spread)
        if not all(math.isfinite(x) for x in (mean, wc_min, wc_max, std)):
            raise ValueError('stack exceeds finite numerical range')
        lower_gap_exact = mean_exact - Fraction(low)
        upper_gap_exact = Fraction(high) - mean_exact
        in_spec = lower_gap_exact >= 0 and upper_gap_exact >= 0
        if not variance_exact:
            cpk = None
            reject_ppm = 0.0 if in_spec else 1_000_000.0
            cpk_pass = None if target is None else in_spec
        else:
            lower_z = _standardized_gap(lower_gap_exact, spread)
            upper_z = _standardized_gap(upper_gap_exact, spread)
            gap = min(lower_gap_exact, upper_gap_exact)
            # A rounded spread can put Cpk on either side of the overflow
            # midpoint. Round its magnitude directly from the exact square.
            cpk_squared = gap ** 2 / (9 * variance_exact)
            if cpk_squared >= (1 << 2046):
                magnitude = _round_rss(cpk_squared, math.ulp(sys.float_info.max))
                cpk = -magnitude if gap < 0 else magnitude
            else:
                cpk = float(gap / (3 * spread))
            reject_ppm = math.ldexp(_scaled_tail_ppm(lower_z) + _scaled_tail_ppm(upper_z), -32)
            if target is None:
                cpk_pass = None
            else:
                cpk_pass = gap >= 0 and cpk_squared >= Fraction(target) ** 2
            if not math.isfinite(cpk):
                raise ValueError('capability exceeds finite numerical range')
        variances.sort(key=lambda row: row[1], reverse=True)
        shares = [dict(name=name, percent=float(100 * variance / variance_exact)
                       if variance_exact else 0.0)
                  for name, variance in variances]
        wc_pass = min_exact >= Fraction(low) and max_exact <= Fraction(high)
        return dict(wc_min=wc_min, wc_max=wc_max, rss_mean=mean, rss_std=std,
                    cpk=cpk, reject_ppm=reject_ppm, variance_shares=shares,
                    diagnostics={'worst_case_pass': wc_pass, 'cpk_pass': cpk_pass,
                                 'pass': wc_pass and cpk_pass is not False})
    except (OverflowError, KeyError, TypeError) as exc:
        raise ValueError('invalid or numerically unrepresentable contributor') from exc
