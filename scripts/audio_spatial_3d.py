"""Offline mono-to-stereo propagation for sampled listener-relative motion.

Positions are metres in a right-handed, Y-up listener frame, with +X right.
One position per input sample describes the source at emission time; the
listener and ears are stationary in that frame. Output has the input length.
Linear interpolation is used between samples; sound before the first arrival
and after the last arrival is zero (the output does not include a delay tail).
This is a simple head-shadow model, not a measured HRTF or a scene mixer.
"""
import math
import numbers

SPEED_OF_SOUND = 343.0
HEAD_RADIUS = 0.0875


def render_stereo(samples, sample_rate, positions):
    """Return an (N, 2) left/right array for N mono samples and positions.

    Trajectories must be finite and subsonic between adjacent samples. Gain
    follows inverse-square distance, clamped to one metre near the listener.
    Each far ear receives attenuation and a one-pole low-pass head shadow.
    NumPy is optional until this function is called.
    """
    import numpy as np

    if (isinstance(sample_rate, bool) or not isinstance(sample_rate, numbers.Real)
            or not math.isfinite(sample_rate) or sample_rate <= 0):
        raise ValueError('sample_rate must be finite and positive')
    try:
        signal = np.asarray(samples, dtype=float)
        path = np.asarray(positions, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('samples and positions must be numeric arrays') from exc
    if (signal.ndim != 1 or len(signal) < 2 or path.shape != (len(signal), 3)
            or not np.isfinite(signal).all() or not np.isfinite(path).all()):
        raise ValueError('expected finite mono samples and one finite 3D position per sample')
    # Bound coordinates and samples to keep intermediate calculations finite.
    if np.max(np.abs(path)) > 1e9 or np.max(np.abs(signal)) > 1e9:
        raise ValueError('samples or positions exceed numerical bounds')
    if np.any(np.linalg.norm(np.diff(path, axis=0), axis=1) * sample_rate >= SPEED_OF_SOUND):
        raise ValueError('trajectory must be subsonic')

    times = np.arange(len(signal), dtype=float) / sample_rate
    distance = np.linalg.norm(path, axis=1)
    direction = np.divide(path[:, 0], distance, out=np.zeros_like(distance), where=distance > 0)
    gain = 1 / np.maximum(distance, 1.0)**2
    result = np.zeros((len(signal), 2))
    for channel, ear_x in enumerate((-HEAD_RADIUS, HEAD_RADIUS)):
        offset = path.copy()
        offset[:, 0] -= ear_x
        arrival = times + np.linalg.norm(offset, axis=1) / SPEED_OF_SOUND
        if np.any(np.diff(arrival) <= 0):
            raise ValueError('trajectory arrival times must increase')
        far = np.maximum(direction if channel == 0 else -direction, 0)
        # Attenuation and filtering increase continuously toward the far ear.
        source = signal * gain * (1 - 0.7 * far)
        sampled = np.interp(times, arrival, source, left=0.0, right=0.0)
        shadow = np.interp(times, arrival, far, left=0.0, right=0.0)
        state = 0.0
        for i in range(len(signal)):
            # Unshadowed ear is transparent; the far ear receives mild LPF.
            alpha = 1.0 - 0.65 * shadow[i]
            state += alpha * (sampled[i] - state)
            result[i, channel] = state
    return result
