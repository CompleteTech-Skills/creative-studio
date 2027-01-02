"""Offline mouth motion from bounded PCM WAV files with optional transcripts.

This is an energy, spectral-band and zero-crossing heuristic, not phoneme
recognition: tones, music, noise, accents and recording levels can be
misclassified. Word alignment is available only through the optional transcript
path, which uses a bounded pronunciation approximation rather than speech
recognition; the audio-only path does not align words. Neither path infers
geometry or judges performance. Only authored viseme and optional jaw-open
morph bindings are used. The caller should review and edit the result for the
intended character and dialogue.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
import os
import wave

import numpy as np

from rig_animation import clip_from_poses
from rig_errors import RigError, require
from rig_facial import VISEMES, expression_catalog
from rig_skeleton import neutral_pose

_MAX_BYTES = 64 * 1024 * 1024
_SCORED_VISEMES = ('viseme-oh', 'viseme-aa', 'viseme-SS', 'viseme-PP')
_SPEECH_VISEMES = tuple('viseme-' + v for v in VISEMES if v != 'sil')


def _read_pcm(path, duration_limit):
    try:
        with open(path, 'rb') as handle:
            size = os.fstat(handle.fileno()).st_size
            require(size <= _MAX_BYTES,
                    'RIG_LIPSYNC_AUDIO', 'WAV file exceeds the size limit.')
            with wave.open(handle, 'rb') as source:
                # wave stops at the PCM payload, but getnframes() rounds down.
                # Read the selected chunk's exact length and restore the cursor.
                start = handle.tell()
                handle.seek(4)
                riff_end = 8 + int.from_bytes(handle.read(4), 'little')
                handle.seek(start - 4)
                data_size = int.from_bytes(handle.read(4), 'little')
                frame_size = source.getnchannels() * source.getsampwidth()
                require(data_size == source.getnframes() * frame_size
                        and start + data_size <= min(riff_end, size),
                        'RIG_LIPSYNC_AUDIO', 'WAV PCM data is incomplete or outside the container.')
                return _decode_pcm(source, duration_limit)
    except OSError as exc:
        reason = os.strerror(exc.errno) if exc.errno is not None else 'I/O error'
    except (wave.Error, EOFError, RuntimeError):
        # wave can raise RuntimeError when skipping a chunk past the RIFF end.
        reason = 'Invalid or incomplete WAV container.'
    # Leave the handler so the original filename cannot leak through __context__.
    raise RigError('RIG_LIPSYNC_AUDIO', 'Cannot read PCM WAV: ' + reason)


def _decode_pcm(source, duration_limit):
    channels, width, rate, count = (source.getnchannels(), source.getsampwidth(),
                                    source.getframerate(), source.getnframes())
    require(source.getcomptype() == 'NONE' and channels in (1, 2) and width in (1, 2, 3, 4)
            and 0 < rate <= 192000 and 0 < count <= duration_limit * rate
            and count * channels * width <= _MAX_BYTES,
            'RIG_LIPSYNC_AUDIO', 'WAV must be bounded nonempty mono or stereo PCM.')
    raw = source.readframes(count)
    require(len(raw) == count * channels * width, 'RIG_LIPSYNC_AUDIO', 'WAV PCM data is truncated.')
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) / 128
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        samples = ((values ^ 0x800000) - 0x800000).astype(np.float64) / 8388608
    else:
        samples = np.frombuffer(raw, dtype={2: '<i2', 4: '<i4'}[width]).astype(np.float64) / (2 ** (8 * width - 1))
    return samples.reshape(-1, channels), rate


def _bindings(rig, speech_visemes):
    catalog = expression_catalog(rig)['controls']
    authored = rig.manifest['facial']['expressions']
    meshes = rig.geometry.meshes
    result = {}
    for semantic in ('viseme-sil', *_SPEECH_VISEMES, 'jaw-open'):
        control = authored.get(semantic, catalog.get(semantic))
        if not control:
            continue
        require(not control['bones'], 'RIG_LIPSYNC_BINDING', 'Lip sync requires morph-only authored controls.')
        targets = []
        for target, weight in control['morphs'].items():
            qualifier, name = target.split('::', 1) if '::' in target else (None, target)
            matches = [(m.id, name, weight) for m in meshes if name in m.morphs and (qualifier is None or m.id == qualifier)]
            require(matches and math.isfinite(weight) and 0 <= weight <= 1, 'RIG_LIPSYNC_BINDING',
                    'Lip sync morph bindings must exist and have weights in [0,1].')
            targets.extend(matches)
        if targets:
            result[semantic] = targets
    require('viseme-sil' in result and any(any(weight > 0 for _, _, weight in result.get(name, ()))
                                           for name in speech_visemes),
            'RIG_LIPSYNC_BINDING', 'Lip sync needs authored silence and at least one speech viseme morph.')
    owners = [pair[:2] for targets in result.values() for pair in targets]
    require(len(owners) == len(set(owners)), 'RIG_LIPSYNC_BINDING', 'Lip sync controls cannot share a morph target.')
    return result, {name: authored.get(name, catalog.get(name))['incompatible'] for name in result}


def _energy(window):
    rms = float(np.sqrt(np.mean(window * window)))
    return rms, min(1., max(0., (rms - .008) / .16))


def _speech_windows(samples, rate):
    """Join consecutive active PCM blocks, including a partial final block."""
    block = max(1, round(rate * .005))
    windows = []
    start = None
    for offset in range(0, len(samples), block):
        _, activity = _energy(samples[offset:offset + block])
        if activity > .04:
            if start is None:
                start = offset
        elif start is not None:
            windows.append((start / rate, offset / rate))
            start = None
    if start is not None:
        windows.append((start / rate, len(samples) / rate))
    return windows


def _features(window, rate):
    rms, activity = _energy(window)
    if not activity:
        return activity, np.zeros(4)
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))[:, None], axis=0)) ** 2
    frequencies = np.fft.rfftfreq(len(window), 1 / rate)
    power = spectrum.sum(axis=1)
    total = float(power.sum()) + 1e-20
    low = float(power[frequencies < 700].sum()) / total
    high = float(power[frequencies >= 2000].sum()) / total
    crossings = float(np.mean((window[1:] >= 0) != (window[:-1] >= 0))) if len(window) > 1 else 0.
    # Broad overlapping categories, not estimates of actual spoken phonemes.
    scores = np.array([.15 + low, .2 + max(0., 1 - low - high),
                       .05 + 2 * high + crossings, .1 + max(0., .25 - rms)])
    return activity, scores / scores.sum()


def _key_count(meshes, bindings, frames):
    # Each target has one owner and nonnegative weights, so its peak
    # determines whether clip_from_poses sees any nonzero sample.
    peaks = {}
    for semantic, targets in bindings.items():
        peak = max(frame.get(semantic, 0.) for frame in frames)
        for mesh, name, weight in targets:
            peaks[mesh, name] = peak * weight

    keys = 0
    for mesh in meshes:
        if not mesh.morphs:
            continue
        if any(peaks.get((mesh.id, name), mesh.morph_defaults.get(name, 0.))
               for name in mesh.morphs):
            keys += len(frames)
        elif any(mesh.morph_defaults.values()):
            keys += 2  # Explicit zero overrides a nonzero default.
    return keys or 2  # Neutral rotation when all morph tracks are omitted.


def _frame_times(duration, fps):
    times = [i / fps for i in range(math.ceil(duration * fps))]
    # glTF stores sampler inputs as float32. Prefer the exact PCM endpoint
    # when the last regular frame would export at the same time.
    if len(times) > 1 and np.float32(times[-1]) == np.float32(duration):
        times.pop()
    return times + [duration]


def generate_lipsync(rig, audio, *, fps=24, identifier='audio-lipsync', transcript=None):
    """Build a validated clip with exact sample-count duration at integer FPS.

    Transcript alignment measures activity in 5 ms blocks independent of FPS.
    Audio-only analysis uses 30 ms windows centered on frame times and a causal
    60 ms envelope that decays through silence. Both use per-channel power so
    opposite-polarity stereo does not cancel. Partial bindings are allowed;
    missing categories are omitted, never synthesized. Input is limited to 64
    MiB, two channels, 192 kHz and the rig's animation duration/key budgets.
    """
    limits = rig.manifest.get('limits')
    from rig_contracts import DEFAULT_LIMITS
    limits = limits or DEFAULT_LIMITS
    require(type(fps) is int and 1 <= fps <= min(60, limits['fps']), 'RIG_LIPSYNC_FPS', 'FPS must be a supported positive integer.')
    if transcript is None:
        bindings, incompatible = _bindings(rig, _SCORED_VISEMES)
    samples, rate = _read_pcm(audio, min(120, limits['duration']))
    duration = len(samples) / rate
    if transcript is not None:
        from rig_lipsync_alignment import align_transcript
        windows = _speech_windows(samples, rate)
        try:
            cues, _warnings = align_transcript(transcript, duration, windows, _sample_rate=rate)
        except (TypeError, ValueError):
            raise RigError('RIG_LIPSYNC_TRANSCRIPT', 'Transcript is malformed or unsupported.') from None
        return timed_cues_to_clip(rig, cues, duration, fps=fps, identifier=identifier)

    times = _frame_times(duration, fps)
    state = np.zeros(4)
    frames = []
    previous = 0.
    half = max(1, round(rate * .015))
    for time in times:
        center = min(len(samples) - 1, int(time * rate))
        window = samples[max(0, center - half):min(len(samples), center + half)]
        activity, scores = _features(window, rate)
        target = activity * scores
        alpha = 1. if not frames else 1 - math.exp(-(time - previous) / .06)
        state += alpha * (target - state)
        state[state < 1e-5] = 0.
        # Normalized scores can sum to a few ulps below full activity.
        silence = 1. - float(state.sum())
        if silence <= 8 * math.ulp(1.):
            silence = 0.
        amounts = {'viseme-sil': silence, **dict(zip(_SCORED_VISEMES, map(float, state))),
                   'jaw-open': min(1., float(state[0] + state[1]))}
        frames.append(amounts)
        previous = time

    return _clip_from_frames(rig, identifier, fps, times, frames, bindings, incompatible, limits)


def generate_lipsync_from_cues(rig, audio, cues, *, fps=24, identifier='cue-lipsync'):
    """Build a validated clip from explicit timed viseme cues and a PCM WAV.

    Measures the actual WAV duration through the shared PCM reader and delegates
    cue validation, expression conflict checks, key-budget enforcement and clip
    construction to ``timed_cues_to_clip``.
    """
    from rig_contracts import DEFAULT_LIMITS
    limits = rig.manifest.get('limits') or DEFAULT_LIMITS
    require(type(fps) is int and 1 <= fps <= min(60, limits['fps']),
            'RIG_LIPSYNC_FPS', 'FPS must be a supported positive integer.')
    samples, rate = _read_pcm(audio, min(120, limits['duration']))
    duration = len(samples) / rate
    return timed_cues_to_clip(rig, cues, duration, fps=fps, identifier=identifier)


def _cue_weight(start, end, time):
    return min(1., (time - start) / .04, (end - time) / .04)


def timed_cues_to_clip(rig, cues, duration, *, fps=24, identifier='transcript-lipsync'):
    """Convert timed ``{start, end, viseme}`` cues into a validated rig clip.

    Speech cues ramp at their edges within the windows supplied by the caller.
    Explicit silence and gaps hold full silence, including between frames.
    If playback frames miss the ramp peak, a midpoint key preserves it when
    the midpoint is distinct from both cue boundaries at glTF precision.
    The final key is exactly duration, which must remain positive in float32.
    """
    from rig_contracts import DEFAULT_LIMITS
    limits = rig.manifest.get('limits') or DEFAULT_LIMITS
    require(type(fps) is int and 1 <= fps <= min(60, limits['fps']),
            'RIG_LIPSYNC_FPS', 'FPS must be a supported positive integer.')
    require(type(duration) in (int, float) and 0 < duration <= min(120, limits['duration'])
            and np.float32(duration) > 0, 'RIG_LIPSYNC_DURATION',
            'Cue duration is invalid or exceeds the animation limit.')
    bindings, incompatible = _bindings(rig, _SPEECH_VISEMES)
    validated = []
    require(isinstance(cues, (list, tuple)), 'RIG_LIPSYNC_TRANSCRIPT', 'Cues must be an ordered list.')
    for cue in cues:
        require(isinstance(cue, dict) and set(cue) == {'start', 'end', 'viseme'}
                and type(cue['start']) in (int, float) and type(cue['end']) in (int, float)
                and 0 <= cue['start'] < cue['end'] <= duration
                and isinstance(cue['viseme'], str) and cue['viseme'] in VISEMES,
                'RIG_LIPSYNC_TRANSCRIPT', 'Timed cue is malformed or outside the audio duration.')
        require(not validated or cue['start'] >= validated[-1]['end'], 'RIG_LIPSYNC_TRANSCRIPT',
                'Timed cues must be ordered and non-overlapping.')
        validated.append(cue)
    times = _frame_times(duration, fps)
    # Index by exported time, but keep native times for playback and duration.
    exported = np.asarray(times, dtype=np.float32)
    silence = {'viseme-sil': 1.}
    keys = {key: (time, silence) for key, time in zip(exported, times)}
    gaps = []
    previous_end = 0.
    for cue in validated:
        start, end, viseme = cue['start'], cue['end'], cue['viseme']
        if viseme == 'sil':
            continue
        # Stop LINEAR interpolation at gaps, but let adjacent phones blend.
        if start > previous_end:
            gaps.append((previous_end, start))
        previous_end = end
        # An interior sample must survive rounding separately from both edges.
        left, right = np.float32(start), np.float32(end)
        first = bisect_right(exported, left)
        last = bisect_left(exported, right)
        samples = [(time, _cue_weight(start, end, time)) for time in times[first:last]]
        midpoint = (start + end) / 2
        peak = _cue_weight(start, end, midpoint)
        if left < np.float32(midpoint) < right and all(value < peak for _, value in samples):
            samples.append((midpoint, peak))
        for time, value in samples:
            amounts = {'viseme-' + viseme: value, 'viseme-sil': 1. - value}
            if viseme in ('aa', 'E', 'ih', 'oh', 'ou'):
                amounts['jaw-open'] = value
            keys[np.float32(time)] = (time, amounts)

    gaps.append((previous_end, duration))
    for start, end in gaps:
        left, right = np.float32(start), np.float32(end)
        # Keep both sides of a very short gap silent even if they round
        # together. Widen the hold by one float32 step toward speech.
        if start < end and left == right:
            if left > 0:
                left = np.nextafter(left, np.float32(0))
                start = float(left)
            else:
                right = np.nextafter(right, np.float32(duration))
                end = float(right)
        keys[left] = (0. if left == 0 else start, silence)
        keys[right] = (end, silence)
    times, frames = zip(*sorted(keys.values()))
    return _clip_from_frames(rig, identifier, fps, times, frames, bindings, incompatible, limits)


def _clip_from_frames(rig, identifier, fps, times, frames, bindings, incompatible, limits):
    """Check conflicts and key budget only on the frames selected for playback."""
    previous = set()
    for amounts in frames:
        active = {name for name in bindings if amounts.get(name, 0.) > 0
                  and any(weight > 0 for _, _, weight in bindings[name])}
        # Test both endpoints because LINEAR interpolation activates controls
        # between samples as well.
        segment = previous | active
        for name in segment:
            require(not set(incompatible[name]) & segment, 'RIG_EXPRESSION_CONFLICT',
                    'Incompatible facial expressions were combined.', asset=name)
        previous = active
    require(_key_count(rig.geometry.meshes, bindings, frames) <= limits['keyframes'],
            'RIG_LIMIT_KEYFRAMES', 'Lip sync exceeds the clip key budget.')
    poses = []
    for amounts in frames:
        pose = neutral_pose(rig.skeleton)
        for semantic, targets in bindings.items():
            for mesh, name, weight in targets:
                pose['morphs'].setdefault(mesh, {})[name] = amounts.get(semantic, 0.) * weight
        poses.append(pose)
    return clip_from_poses(rig, identifier, times, poses, fps=fps)
