"""Deterministic, looping wind and rain beds encoded as PCM16 WAV.

``duration`` and ``overlap`` are seconds. The output has
``round(duration * sample_rate)`` frames; the overlap is generated in
addition to those frames and folded into their beginning. Synthesis is bounded
to 60 seconds and 2,880,000 frames to avoid unbounded allocations.
The rounded overlap must span at least 10 milliseconds and less than half
the loop.
"""

import array
import io
import math
import random
import wave


def synthesize_wav(kind, *, duration, sample_rate, channels, seed, overlap=0.1):
    """Return a seeded wind or rain loop as little-endian PCM16 WAV bytes."""
    if kind not in ('wind', 'rain'):
        raise ValueError('kind must be wind or rain')
    if (isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(duration) or not 0 < duration <= 60):
        raise ValueError('duration must be finite and between 0 and 60 seconds')
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 96000:
        raise ValueError('sample_rate must be an integer from 8000 to 96000')
    if type(channels) is not int or channels not in (1, 2):
        raise ValueError('channels must be 1 or 2')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    frames = round(duration * sample_rate)
    if not 4 <= frames <= 2880000:
        raise ValueError('requested frame count is outside the supported range')
    if (isinstance(overlap, bool) or not isinstance(overlap, (int, float))
            or not math.isfinite(overlap) or overlap <= 0):
        raise ValueError('overlap must be positive and finite')
    fade = round(overlap * sample_rate)
    if fade < (sample_rate + 99) // 100 or 2 * fade >= frames:
        raise ValueError('overlap must cover at least 10 ms and be less than half the loop')

    tracks = []
    for channel in range(channels):
        rng = random.Random(f'{seed}:{channel}:{kind}')
        # Two low-pass stages make a smooth, wind-like filtered noise bed.
        slow = fast = 0.0
        fast_alpha = 1 - math.exp(-2 * math.pi * 650 / sample_rate)
        slow_alpha = 1 - math.exp(-2 * math.pi * 160 / sample_rate)
        drop = phase = 0.0
        decay = math.exp(-1 / (0.035 * sample_rate))
        values = []
        for _ in range(frames + fade):
            fast += fast_alpha * (rng.uniform(-1, 1) - fast)
            slow += slow_alpha * (fast - slow)
            value = slow
            if kind == 'rain':
                # A Bernoulli approximation of a Poisson event stream.
                if rng.random() < 1 - math.exp(-25 / sample_rate):
                    drop += rng.uniform(0.02, 0.11)
                    phase = rng.uniform(0, 2 * math.pi)
                value = 0.7 * fast + drop * math.sin(phase)
                phase += 2 * math.pi * 1800 / sample_rate
                drop *= decay
            values.append(value)
        for i in range(fade):
            angle = math.pi * i / (2 * (fade - 1))
            values[i] = values[frames + i] * math.cos(angle) + values[i] * math.sin(angle)
        del values[frames:]
        mean = sum(values) / frames
        tracks.append([value - mean for value in values])

    peak = max(abs(value) for track in tracks for value in track)
    scale = 0.8 * 32767 / peak if peak else 0
    pcm = array.array('h', (round(tracks[channel][frame] * scale)
                            for frame in range(frames) for channel in range(channels)))
    output = io.BytesIO()
    with wave.open(output, 'wb') as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return output.getvalue()
