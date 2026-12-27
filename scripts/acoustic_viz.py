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
    energy = [(value / peak) ** 2 for value in values[direct:]]
    cumulative = [0.0] * len(energy)
    total = 0.0
    for i in range(len(energy) - 1, -1, -1):
        total += energy[i]
        cumulative[i] = total
    log_total = math.log10(total)
    edc = [10 * (math.log10(value) - log_total) if value else -math.inf for value in cumulative]
    result['edc_db'] = edc

    tail_count = min(len(energy), max(1, math.ceil(rate * 0.01)))
    tail_mean = sum(energy[-tail_count:]) / tail_count
    tail_db = 10 * math.log10(tail_mean) if tail_mean else -math.inf
    finite_edc = [(i, level) for i, level in enumerate(edc) if math.isfinite(level)]
    for key, upper, lower in (('edt', 0, -10), ('t20', -5, -25), ('t30', -5, -35)):
        # A fit needs both limits and enough dynamic range beyond the window.
        if finite_edc[0][1] < upper or finite_edc[-1][1] > lower or tail_db > lower - 10:
            continue
        def crossing(limit):
            for (i, level), (j, next_level) in zip(finite_edc, finite_edc[1:]):
                if level >= limit >= next_level and level != next_level:
                    return (i + (level - limit) / (level - next_level) * (j - i)) / rate
            # A limit can also coincide with the first finite level.
            return finite_edc[0][0] / rate

        points = [(crossing(upper), upper)]
        points.extend((i / rate, level) for i, level in finite_edc if lower < level < upper)
        points.append((crossing(lower), lower))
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
        early = sum(energy[:boundary])
        late = sum(energy[boundary:])
        result[key] = 10 * (math.log10(early) - math.log10(late)) if late else math.inf
    return result
