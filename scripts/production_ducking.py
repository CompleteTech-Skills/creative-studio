"""Offline sidechain ducking for already aligned floating-point audio frames."""
import math
from numbers import Real


def _number(value, name, *, minimum=0, strict=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < minimum
            or (strict and float(value) == minimum)):
        raise ValueError(f"invalid {name}")
    return float(value)


def _frames(frames, name):
    """Copy and validate frame-major, consistently interleaved channels."""
    try:
        frames = list(frames)
        result = []
        channels = None
        for frame in frames:
            frame = list(frame)
            if not frame or (channels is not None and len(frame) != channels):
                raise ValueError(f"inconsistent {name} channels")
            channels = len(frame)
            result.append([_sample(sample, name) for sample in frame])
        return result
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"invalid {name} frames") from exc


def _sample(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"invalid {name} sample")
    return float(value)


def duck_effects(dialogue, effects, sample_rate, *, attack_ms=20, release_ms=200,
                 duck_db=6, threshold=0.05, state=0.0):
    """Return (ducked effects, state) without changing either input.

    Inputs are frame-major sequences of finite samples; each stream must have a
    fixed, nonzero channel count, which may differ between streams. The threshold
    must be finite and strictly positive as a float so silence can trigger release.
    The detector compares it with RMS averaged across channels and time using
    a 10 ms mean-square time constant. The binary detector drives an envelope
    with exponential attack/release time constants in milliseconds. State is a
    pair (normalized envelope, detector RMS), reusable for the next aligned
    block with the same parameters. A numeric initial state sets the envelope
    and starts the detector at zero. Output frames are lists of floats.
    """
    rate = _number(sample_rate, 'sample_rate', strict=True)
    attack = _number(attack_ms, 'attack_ms', strict=True)
    release = _number(release_ms, 'release_ms', strict=True)
    reduction = _number(duck_db, 'duck_db')
    threshold = _number(threshold, 'threshold', strict=True)
    if isinstance(state, (tuple, list)) and len(state) == 2:
        envelope = _number(state[0], 'state')
        detector = _number(state[1], 'state')
    else:
        envelope = _number(state, 'state')
        detector = 0.0
    if envelope > 1:
        raise ValueError('invalid state')
    dialogue = _frames(dialogue, 'dialogue')
    effects = _frames(effects, 'effects')
    if len(dialogue) != len(effects):
        raise ValueError('dialogue and effects lengths differ')

    if not dialogue:
        return [], state

    detector_coeff = math.exp(-1000.0 / rate / 10.0)
    detector_old = math.sqrt(detector_coeff)
    detector_new = math.sqrt(-math.expm1(-1000.0 / rate / 10.0))
    attack_coeff = math.exp(-(1000.0 / rate) / attack)
    release_coeff = math.exp(-(1000.0 / rate) / release)
    minimum_gain = 10.0 ** (-reduction / 20.0)
    output = []
    for voice, frame in zip(dialogue, effects):
        # Scale before squaring so finite high-amplitude inputs cannot overflow.
        peak = max(map(abs, voice))
        rms = peak * math.sqrt(sum((sample / peak) ** 2 for sample in voice) / len(voice)) if peak else 0.0
        decayed = detector_old * detector
        # In silence, rounding can hold a subnormal RMS above a tiny threshold.
        if not peak and decayed == detector:
            decayed = 0.0
        # The weighted RMS cannot exceed either input's maximum; rounding in
        # the weights and hypot can otherwise overflow at the largest float.
        detector = min(max(detector, rms), math.hypot(decayed, detector_new * rms))
        target = 1.0 if detector > threshold else 0.0
        coeff = attack_coeff if target > envelope else release_coeff
        envelope = coeff * envelope + (1.0 - coeff) * target
        gain = 1.0 - envelope * (1.0 - minimum_gain)
        output.append([sample * gain for sample in frame])
    return output, (envelope, detector)
