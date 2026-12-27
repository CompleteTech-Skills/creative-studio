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
from fractions import Fraction


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a finite number')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f'{label} must be a finite number') from exc
    if not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return value


def _spread(sensitivity, lower, upper, sigma):
    """Scale the half-width without overflowing or losing a positive spread."""
    if sensitivity == 0 or lower == upper:
        return 0.0
    exponent = max(math.frexp(value)[1] for value in (upper, -lower) if value)
    width = math.ldexp(upper, -exponent) - math.ldexp(lower, -exponent)
    factor, factor_exp = math.frexp(abs(sensitivity))
    divisor, divisor_exp = math.frexp(sigma)
    result = math.ldexp((width * factor / divisor) / 2,
                        exponent + factor_exp - divisor_exp)
    if result == 0 or not math.isfinite(result):
        raise ValueError('spread exceeds finite numerical range')
    return result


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
    deviations = []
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
            variance_exact += spread_exact ** 2
            deviations.append((name, _spread(sensitivity, lower, upper, sigma)))
        mean, wc_min, wc_max = map(float, (mean_exact, min_exact, max_exact))
        std = math.hypot(*(value for _, value in deviations))
        if not all(math.isfinite(x) for x in (mean, wc_min, wc_max, std)):
            raise ValueError('stack exceeds finite numerical range')
        lower_gap_exact = mean_exact - Fraction(low)
        upper_gap_exact = Fraction(high) - mean_exact
        in_spec = lower_gap_exact >= 0 and upper_gap_exact >= 0
        if std == 0:
            cpk = None
            reject_ppm = 0.0 if in_spec else 1_000_000.0
            cpk_pass = None if target is None else in_spec
        else:
            lower_gap = float(lower_gap_exact)
            upper_gap = float(upper_gap_exact)
            if not math.isfinite(lower_gap) or not math.isfinite(upper_gap):
                raise ValueError('gap exceeds finite numerical range')
            lower_z = lower_gap / std
            upper_z = upper_gap / std
            cpk = min(lower_z, upper_z) / 3
            reject_ppm = 500_000 * (math.erfc(lower_z / math.sqrt(2)) +
                                    math.erfc(upper_z / math.sqrt(2)))
            if target is None:
                cpk_pass = None
            else:
                gap = min(lower_gap_exact, upper_gap_exact)
                cpk_pass = gap >= 0 and gap ** 2 >= 9 * Fraction(target) ** 2 * variance_exact
            if not math.isfinite(cpk):
                raise ValueError('capability exceeds finite numerical range')
        scale = max((value for _, value in deviations), default=0.0)
        weights = [(name, (value / scale) ** 2 if scale else 0.0)
                   for name, value in deviations]
        total_weight = math.fsum(weight for _, weight in weights)
        shares = [dict(name=name, percent=100 * (weight / total_weight) if total_weight else 0.0)
                  for name, weight in weights]
        shares.sort(key=lambda row: -row['percent'])
        wc_pass = min_exact >= Fraction(low) and max_exact <= Fraction(high)
        return dict(wc_min=wc_min, wc_max=wc_max, rss_mean=mean, rss_std=std,
                    cpk=cpk, reject_ppm=reject_ppm, variance_shares=shares,
                    diagnostics={'worst_case_pass': wc_pass, 'cpk_pass': cpk_pass,
                                 'pass': wc_pass and cpk_pass is not False})
    except (OverflowError, KeyError, TypeError) as exc:
        raise ValueError('invalid or numerically unrepresentable contributor') from exc
