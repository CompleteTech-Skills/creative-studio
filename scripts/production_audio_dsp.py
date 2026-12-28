"""Optional sample-domain processing of an *unclipped* floating-point mix.

Samples are normalized to full scale (1.0), either mono scalars or mono/stereo
frames. process returns samples in the same shape and a JSON-safe report; it
never quantizes PCM or modifies a WAV. Silence is reported as None dB. Loudness
is a K-weighted, ungated whole-program approximation, not a certified LUFS or
true-peak measurement. The linked soft knee and ceiling are sample-domain only.
"""
import math


def _frames(samples, sample_rate):
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError('sample_rate must be an integer between 8000 and 192000')
    frames = []
    channels = None
    scalar = None
    for item in samples:
        is_scalar = not isinstance(item, (tuple, list))
        values = (item,) if is_scalar else tuple(item)
        if scalar is None:
            scalar, channels = is_scalar, len(values)
        if is_scalar != scalar or len(values) != channels or channels not in (1, 2):
            raise ValueError('samples must have consistent mono or stereo frames')
        if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e6 for v in values):
            raise ValueError('samples must be finite and within the supported range')
        frames.append(tuple(float(v) for v in values))
    return frames, bool(scalar)


def _db(value):
    return 20 * math.log10(value) if value > 0 else None


def _coefficients(rate):
    # ITU-R BS.1770 K-weighting shelf and high-pass, evaluated at the input rate.
    f, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f / rate)
    vh = 10 ** (gain / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = ((vh + vb*k/q + k*k)/a0, 2*(k*k-vh)/a0,
             (vh-vb*k/q+k*k)/a0, 2*(k*k-1)/a0, (1-k/q+k*k)/a0)
    f, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f / rate)
    a0 = 1 + k/q + k*k
    highpass = (1, -2, 1, 2*(k*k-1)/a0, (1-k/q+k*k)/a0)
    return shelf, highpass


def _measure(frames, rate):
    if not frames:
        return {'peak_dbfs': None, 'rms_dbfs': None, 'lufs_approx': None}
    channels = len(frames[0])
    peak = max(abs(v) for frame in frames for v in frame)
    rms = math.sqrt(math.fsum(v*v for frame in frames for v in frame) / (len(frames)*channels))
    filters = _coefficients(rate)
    states = [[[0.0]*4 for _ in filters] for _ in range(channels)]
    energies = [0.0] * channels
    for frame in frames:
        for channel, value in enumerate(frame):
            for stage, (b0, b1, b2, a1, a2) in enumerate(filters):
                state = states[channel][stage]
                x1, x2, y1, y2 = state
                y = b0*value + b1*x1 + b2*x2 - a1*y1 - a2*y2
                state[:] = [value, x1, y, y1]
                value = y
            energies[channel] += value*value
    weighted = sum(energies) / len(frames)
    loudness = -0.691 + 10*math.log10(weighted) if weighted > 0 else None
    return {'peak_dbfs': _db(peak), 'rms_dbfs': _db(rms), 'lufs_approx': loudness}


def measure(samples, sample_rate):
    """Measure peak, RMS and approximate ungated K-weighted loudness."""
    frames, _ = _frames(samples, sample_rate)
    return _measure(frames, sample_rate)


def process(samples, sample_rate, *, enabled=False, target_lufs=-16.0, ceiling_dbfs=-1.0):
    """Return (samples, report); disabled processing is a lossless bypass.

    With processing enabled, apply loudness-derived gain then a stereo-linked
    soft knee with a final sample ceiling. Limiting can prevent reaching target.
    """
    if type(enabled) is not bool:
        raise ValueError('enabled must be a boolean')
    for name, value in (('target_lufs', target_lufs), ('ceiling_dbfs', ceiling_dbfs)):
        if type(value) not in (int, float) or not math.isfinite(value) or not -120 <= value <= 0:
            raise ValueError(name + ' must be finite and between -120 and 0 dB')
    frames, scalar = _frames(samples, sample_rate)
    before = _measure(frames, sample_rate)
    gain = 1.0
    output = frames
    if enabled and before['lufs_approx'] is not None:
        gain = 10 ** ((target_lufs - before['lufs_approx']) / 20)
        ceiling = 10 ** (ceiling_dbfs / 20)
        knee = .8 * ceiling
        output = []
        for frame in frames:
            scaled = tuple(v * gain for v in frame)
            peak = max(abs(v) for v in scaled)
            if peak > knee:
                distance = min(peak - knee, 2 * (ceiling - knee))
                limited = knee + distance - distance*distance / (4 * (ceiling-knee))
                factor = min(ceiling, limited) / peak
                scaled = tuple(v * factor for v in scaled)
            output.append(scaled)
    after = _measure(output, sample_rate) if enabled else before.copy()
    result = [frame[0] if scalar else tuple(frame) for frame in output]
    return result, {'enabled': enabled, 'gain_db': _db(gain), 'before': before, 'after': after}
