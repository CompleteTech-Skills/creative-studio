"""Export aligned dialogue, ducked effects and master WAV stems offline.

The dialogue WAV contains only the input dialogue gain. The SFX WAV contains
the dialogue-triggered ducking gain. The master WAV sums dialogue and ducked
effects, then receives only the optional master level processing. Therefore
ducking is audible in SFX and master, while master level changes are audible
only in master. Publication writes all three WAVs to a private staging folder
and moves that folder into a destination that must not already exist.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import tempfile
import wave

from atomic_publish import _rename_no_replace
from production_audio_dsp import process
from production_ducking import duck_effects


def _frames(samples, sample_rate, name):
    """Validate and normalize a nonempty mono/stereo frame sequence."""
    normalized, _ = process(samples, sample_rate, enabled=False)
    if not normalized:
        raise ValueError(f'{name} must contain at least one frame')
    frames = []
    channels = None
    for item in normalized:
        frame = (item,) if isinstance(item, (int, float)) else tuple(item)
        if channels is None:
            channels = len(frame)
        if len(frame) != channels or channels not in (1, 2):
            raise ValueError(f'{name} must use a consistent mono or stereo channel count')
        if any(not math.isfinite(value) or abs(value) > 1 for value in frame):
            raise ValueError(f'{name} samples must be normalized between -1 and 1')
        frames.append(tuple(float(value) for value in frame))
    return frames, channels


def _wav_bytes(frames):
    """Encode normalized frames as little-endian signed 16-bit PCM."""
    result = bytearray()
    for start in range(0, len(frames), 16384):
        block = frames[start:start + 16384]
        flat = [max(-32768, min(32767, round(sample * 32767)))
                for frame in block for sample in frame]
        result.extend(struct.pack('<' + 'h' * len(flat), *flat))
    return bytes(result)


def _write_wav(path, frames, sample_rate):
    channels = len(frames[0])
    with wave.open(str(path), 'wb') as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(_wav_bytes(frames))


def export_stems(dialogue, effects, sample_rate, destination, *, attack_ms=20,
                 release_ms=200, duck_db=6, threshold=0.05,
                 master_enabled=False, target_lufs=-16.0, ceiling_dbfs=-1.0):
    """Export three frame-aligned mono/stereo 16-bit PCM WAVs.

    ``dialogue`` and ``effects`` are normalized frame-major PCM floats. Their
    rates, channel counts and lengths must match. ``destination`` must be a
    new directory. The result maps ``dialogue``, ``sfx`` and ``master`` to the
    published paths. A write, validation or publication error leaves no
    partially published destination.
    """
    dialogue, dialogue_channels = _frames(dialogue, sample_rate, 'dialogue')
    effects, effects_channels = _frames(effects, sample_rate, 'effects')
    if dialogue_channels != effects_channels:
        raise ValueError('dialogue and effects channel counts differ')
    if len(dialogue) != len(effects):
        raise ValueError('dialogue and effects lengths differ')

    ducked, _ = duck_effects(dialogue, effects, sample_rate,
                             attack_ms=attack_ms, release_ms=release_ms,
                             duck_db=duck_db, threshold=threshold)
    mixed = [tuple(voice + effect for voice, effect in zip(line, foley))
             for line, foley in zip(dialogue, ducked)]
    master, _ = process(mixed, sample_rate, enabled=master_enabled,
                        target_lufs=target_lufs, ceiling_dbfs=ceiling_dbfs)
    master_frames = [(frame,) if isinstance(frame, (int, float)) else tuple(frame)
                     for frame in master]
    if any(not math.isfinite(sample) or abs(sample) > 1
           for frame in master_frames for sample in frame):
        raise ValueError('master would clip; enable master level processing or lower the input')

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = destination.parent.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='.production-stems-', dir=parent) as temporary:
        stage = Path(temporary) / 'stems'
        stage.mkdir()
        for name, frames in (('dialogue', dialogue), ('sfx', ducked), ('master', master_frames)):
            _write_wav(stage / (name + '.wav'), frames, sample_rate)
        _rename_no_replace(stage, parent / destination.name)
    return {name: destination / (name + '.wav') for name in ('dialogue', 'sfx', 'master')}
