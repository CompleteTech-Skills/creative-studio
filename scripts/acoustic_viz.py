"""Broadband numerical analysis of supplied mono impulse-response samples.

The largest absolute sample defines the direct arrival. Times and clarity
windows start there; earlier samples are excluded. Decay times are least-squares
fits of the Schroeder energy curve, extrapolated to  60 dB. A finite recording
cannot prove its tail has decayed, so fits require the final 10 ms RMS to be at
least 10 dB below the bottom of the fitted window relative to the peak. This
conservative check does not compensate for noise or an abruptly gated tail.
No room simulation, filtering or plotting is performed here.
"""

import math


# Subtracting logarithms can shift an exact fit boundary by a few ulps.
_DB_TOLERANCE = 1e-10


def _snap_level(level, upper, lower):
    if abs(level - upper) <= _DB_TOLERANCE:
        return upper
    if abs(level - lower) <= _DB_TOLERANCE:
        return lower
    return level


def _log_add(a, b):
    """Return the log of a sum from the logs of its nonnegative terms."""
    if a < b:
        a, b = b, a
    if a == -math.inf:
        return a
    return a + math.log1p(math.exp(b - a))


def analyze_impulse_response(samples, sample_rate):
    """Analyze a finite, nonempty sequence of mono samples at *sample_rate* Hz.

    Return the direct sample index, the arrival-relative EDC in dB, EDT/T20/T30
    in seconds, and C50/C80 in dB. Unavailable estimates are None; clarity is
    positive infinity when the measured late energy is zero. EDC values after
    the last nonzero sample are negative infinity. A threshold sample belongs
    to the late window. Recordings shorter than a clarity window cannot yield
    that clarity estimate.
    """
    try:
        rate = float(sample_rate)
        values = [float(value) for value in samples]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('samples and sample rate must be finite numbers') from exc
    if not math.isfinite(rate) or rate <= 0 or not values or not all(map(math.isfinite, values)):
        raise ValueError('samples must be nonempty and finite; sample rate must be positive and finite')

    result = dict(direct_sample=None, edc_db=[], edt=None, t20=None, t30=None, c50=None, c80=None)
    direct = max(range(len(values)), key=lambda i: abs(values[i]))
    peak = abs(values[direct])
    if peak == 0:
        return result
    result['direct_sample'] = direct
    log_peak = math.log(peak)
    energy = [2 * (math.log(abs(value)) - log_peak) if value else -math.inf
              for value in values[direct:]]
    cumulative = [-math.inf] * len(energy)
    total = -math.inf
    for i in range(len(energy) - 1, -1, -1):
        total = _log_add(total, energy[i])
        cumulative[i] = total
    db_factor = 10 / math.log(10)
    edc = [db_factor * (value - total) for value in cumulative]
    result['edc_db'] = edc

    tail_count = min(len(energy), max(1, math.ceil(rate * 0.01)))
    tail_db = db_factor * (cumulative[-tail_count] - math.log(tail_count))
    for key, upper, lower in (('edt', 0, -10), ('t20', -5, -25), ('t30', -5, -35)):
        # A fit needs both limits and enough dynamic range beyond the window.
        if tail_db > lower - 10 + _DB_TOLERANCE:
            continue
        finite_edc = [(i, _snap_level(level, upper, lower))
                      for i, level in enumerate(edc) if math.isfinite(level)]
        if finite_edc[0][1] < upper or finite_edc[-1][1] > lower:
            continue

        def crossing_index(limit):
            if finite_edc[0][1] == limit:
                return finite_edc[0][0]
            for (i, level), (j, next_level) in zip(finite_edc, finite_edc[1:]):
                if level >= limit >= next_level and level != next_level:
                    return i + (level - limit) / (level - next_level) * (j - i)

        # Keep plateau samples between the first crossings, counting each
        # endpoint once whether measured or interpolated.
        start = crossing_index(upper)
        end = crossing_index(lower)
        points = [(start / rate, upper)]
        points.extend((i / rate, level) for i, level in finite_edc if start < i < end)
        points.append((end / rate, lower))
        mean_t = sum(t for t, _ in points) / len(points)
        mean_db = sum(level for _, level in points) / len(points)
        variance = sum((t - mean_t) ** 2 for t, _ in points)
        if variance:
            slope = sum((t - mean_t) * (level - mean_db) for t, level in points) / variance
            if slope < 0:
                result[key] = -60 / slope

    for key, seconds in (('c50', 0.05), ('c80', 0.08)):
        boundary = math.ceil(rate * seconds)
        if len(energy) < boundary:
            continue
        early = -math.inf
        for value in energy[:boundary]:
            early = _log_add(early, value)
        late = cumulative[boundary] if boundary < len(energy) else -math.inf
        result[key] = db_factor * (early - late) if late != -math.inf else math.inf
    return result
