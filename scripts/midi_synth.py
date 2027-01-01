"""Deterministic pure-NumPy polyphonic MIDI arrangement synthesizer.

Combines the validated voice engines (``additive``, ``two_op_fm``,
``subtractive_svf``, ``karplus_strong``, and ``drum_kit``) according to
in-memory ``score-arrangement-spec``, ``midi-sequence-spec``, and ordered
``synth-patch-spec`` records. Has no MIDI import, score creation, playback, or
external synthesizer dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import wave

import numpy as np

from midi_contracts import (
    ADDITIVE,
    Clock,
    DRUMS,
    FM,
    LOOP,
    STOLEN_VOICE_FADE_S,
    STRING,
    SUBTRACTIVE,
    check_arrangement,
    fall,
    pan_gains,
    sample_count,
    velocity_gain,
)
from midi_synth_percussion import DrumVoice, PluckedString, resolve_drum
from midi_synth_subtractive import SubtractiveVoice
from midi_synth_voices import render_voice

MAX_MIX_BYTES = 256 * 1024 * 1024
MAX_WORK_SAMPLES = 200_000_000
CHUNK_SAMPLES = 65_536
PCM16_SCALE = 32767.0
SUPPORTED_WAV_FORMATS = ('int16',)


@dataclass
class _ScheduledVoice:
    patch: dict
    pitch: int
    velocity: int
    channel: int
    start_sample: int
    note_off_sample: int | None
    end_sample: int
    seed: int
    left_scale: float
    right_scale: float
    steal_sample: int | None = None

    def effective_end(self, fade_samples: int) -> int:
        if self.steal_sample is None:
            return self.end_sample
        return min(self.end_sample, self.steal_sample + fade_samples)


def _derive_seed(arrangement_seed: int, track: str, channel: int, tick: int, pitch: int) -> int:
    payload = json.dumps([arrangement_seed, track, channel, tick, pitch],
                         ensure_ascii=True, separators=(',', ':')).encode('ascii')
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, 'little')


def _positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _schedule_part(
    part: dict,
    patch: dict,
    notes: list[dict],
    clock: Clock,
    sample_rate: int,
    arrangement_seed: int,
) -> list[_ScheduledVoice]:
    channel_filter = part['channel']
    selected = [note for note in notes if channel_filter is None or note['channel'] == channel_filter]
    if not selected:
        return []

    part_gain = 10.0 ** (part['gain_db'] / 20.0)
    left_gain, right_gain = pan_gains(part['pan'])
    left_scale = part_gain * left_gain
    right_scale = part_gain * right_gain

    engine = patch['engine']
    max_voices = patch['max_voices']
    fade_samples = sample_count(STOLEN_VOICE_FADE_S, sample_rate)
    if engine == DRUMS:
        drums_by_pitch = {item['pitch']: item for item in patch[DRUMS]['drums']}
        decays = {pitch: sample_count(item['decay_s'], sample_rate) for pitch, item in drums_by_pitch.items()}
        release_samples = 0
    else:
        decays = None
        release_samples = sample_count(patch['envelope']['release_s'], sample_rate)

    scheduled: list[_ScheduledVoice] = []
    active: list[_ScheduledVoice] = []

    for note in selected:
        pitch = note['pitch']
        start_sample = clock.sample(note['tick'], sample_rate)
        if engine == DRUMS:
            note_off_sample = None
            end_sample = start_sample + decays[pitch]
        else:
            note_off_sample = clock.sample(note['tick'] + note['duration_ticks'], sample_rate)
            end_sample = note_off_sample + release_samples

        # Remove voices that have already finished by this note's onset.
        active = [voice for voice in active if voice.effective_end(fade_samples) > start_sample]

        # Released voices give way first, followed by the oldest held voice.
        live = [voice for voice in active if voice.steal_sample is None]
        while len(live) >= max_voices:
            def priority(voice: _ScheduledVoice) -> tuple:
                released = voice.note_off_sample is not None and voice.note_off_sample <= start_sample
                return (0 if released else 1,
                        voice.note_off_sample if released else voice.start_sample,
                        voice.start_sample, voice.pitch, voice.channel)

            victim = min(live, key=priority)
            live.remove(victim)
            victim.steal_sample = start_sample

        voice = _ScheduledVoice(
            patch=patch,
            pitch=pitch,
            velocity=note['velocity'],
            channel=note['channel'],
            start_sample=start_sample,
            note_off_sample=note_off_sample,
            end_sample=end_sample,
            seed=_derive_seed(arrangement_seed, part['track'], note['channel'], note['tick'], pitch),
            left_scale=left_scale,
            right_scale=right_scale,
        )
        scheduled.append(voice)
        active.append(voice)

    return scheduled


def _mix_into(mix: np.ndarray, start_pos: int, mono: np.ndarray, left_scale: float, right_scale: float,
              loop: bool) -> None:
    count = mono.shape[0]
    if count == 0:
        return
    total_frames = mix.shape[0]
    if not loop:
        if start_pos >= total_frames:
            return
        usable = min(count, total_frames - start_pos)
        block = mono[:usable]
        mix[start_pos:start_pos + usable, 0] += block * left_scale
        mix[start_pos:start_pos + usable, 1] += block * right_scale
        return

    offset = 0
    dest = start_pos % total_frames
    while offset < count:
        take = min(count - offset, total_frames - dest)
        block = mono[offset:offset + take]
        mix[dest:dest + take, 0] += block * left_scale
        mix[dest:dest + take, 1] += block * right_scale
        offset += take
        dest = 0


def _apply_steal_fade(mono: np.ndarray, block_start: int, steal_sample: int | None,
                      fade_samples: int) -> np.ndarray:
    if steal_sample is None or fade_samples <= 0:
        return mono
    block_end = block_start + mono.shape[0]
    if block_end <= steal_sample:
        return mono
    indices = np.arange(block_start, block_end, dtype=np.int64)
    rel = indices - steal_sample
    mask = rel >= 0
    if not np.any(mask):
        return mono
    out = mono.copy()
    gains = np.fromiter((fall(int(i) / fade_samples) for i in rel[mask]), dtype=np.float64)
    out[mask] *= gains
    return out


def _render_voice_into_mix(mix: np.ndarray, voice: _ScheduledVoice, sample_rate: int,
                           fade_samples: int, loop: bool) -> None:
    effective_end = voice.effective_end(fade_samples)
    total_samples = effective_end - voice.start_sample
    if total_samples <= 0:
        return

    patch = voice.patch
    engine = patch['engine']

    if engine in (ADDITIVE, FM):
        rel_note_off = None if voice.note_off_sample is None else voice.note_off_sample - voice.start_sample
        phase = 0.0
        pos = 0
        while pos < total_samples:
            count = min(CHUNK_SAMPLES, total_samples - pos)
            block, phase = render_voice(
                patch,
                voice.pitch,
                voice.velocity,
                sample_rate,
                pos,
                count,
                note_off_sample=rel_note_off,
                phase=phase,
            )
            block = _apply_steal_fade(block, voice.start_sample + pos, voice.steal_sample, fade_samples)
            _mix_into(mix, voice.start_sample + pos, block, voice.left_scale, voice.right_scale, loop)
            pos += count
        return

    if engine == SUBTRACTIVE:
        held_s = None if voice.note_off_sample is None else (voice.note_off_sample - voice.start_sample) / sample_rate
        synth = SubtractiveVoice(patch, voice.pitch, voice.velocity, sample_rate, held_s=held_s)
        pos = 0
        while pos < total_samples:
            count = min(CHUNK_SAMPLES, total_samples - pos)
            block = synth.render(count)
            block = _apply_steal_fade(block, voice.start_sample + pos, voice.steal_sample, fade_samples)
            _mix_into(mix, voice.start_sample + pos, block, voice.left_scale, voice.right_scale, loop)
            pos += count
        return

    if engine == STRING:
        held_s = (voice.note_off_sample - voice.start_sample) / sample_rate
        synth = PluckedString(patch, voice.pitch, sample_rate, seed=voice.seed,
                              velocity=voice.velocity, held_s=held_s)
        pos = 0
        while pos < total_samples:
            count = min(CHUNK_SAMPLES, total_samples - pos)
            block = np.asarray(synth.render(count), dtype=np.float64)
            block = _apply_steal_fade(block, voice.start_sample + pos, voice.steal_sample, fade_samples)
            _mix_into(mix, voice.start_sample + pos, block, voice.left_scale, voice.right_scale, loop)
            pos += count
        return

    if engine == DRUMS:
        drum = resolve_drum(patch[DRUMS], voice.pitch)
        synth = DrumVoice(drum, sample_rate, seed=voice.seed)
        vel = velocity_gain(voice.velocity, patch['velocity_sensitivity'])
        pos = 0
        while pos < total_samples:
            count = min(CHUNK_SAMPLES, total_samples - pos)
            block = np.asarray(synth.render(count), dtype=np.float64) * vel
            block = _apply_steal_fade(block, voice.start_sample + pos, voice.steal_sample, fade_samples)
            _mix_into(mix, voice.start_sample + pos, block, voice.left_scale, voice.right_scale, loop)
            pos += count
        return

    raise ValueError(f'unsupported patch engine: {engine!r}')


def render_arrangement(
    arrangement: dict,
    sequence: dict,
    patches: list[dict] | tuple[dict, ...],
    *,
    max_mix_bytes: int = MAX_MIX_BYTES,
    max_work_samples: int = MAX_WORK_SAMPLES,
) -> np.ndarray:
    """Render validated in-memory arrangement, sequence, and ordered patches to stereo float64."""
    _positive_int(max_mix_bytes, 'max_mix_bytes')
    _positive_int(max_work_samples, 'max_work_samples')

    if arrangement.get('output_mode') != 'stereo':
        raise ValueError(f"unsupported output_mode: {arrangement.get('output_mode')!r}")

    info = check_arrangement(arrangement, sequence, patches)
    total_frames = info['samples']
    sample_rate = arrangement['sample_rate']
    loop = arrangement['ending'] == LOOP
    fade_samples = sample_count(STOLEN_VOICE_FADE_S, sample_rate)

    mix_bytes = total_frames * 2 * 8
    if mix_bytes > max_mix_bytes:
        raise ValueError(f'mix buffer requires {mix_bytes} bytes, exceeding limit {max_mix_bytes}')

    clock = Clock(sequence)
    tracks = {track['id']: track['notes'] for track in sequence['tracks']}

    all_voices: list[_ScheduledVoice] = []
    for part, patch in zip(arrangement['parts'], patches, strict=True):
        notes = tracks[part['track']]
        all_voices.extend(
            _schedule_part(part, patch, notes, clock, sample_rate, arrangement['seed'])
        )

    total_work = sum(max(0, voice.effective_end(fade_samples) - voice.start_sample) for voice in all_voices)
    if total_work > max_work_samples:
        raise ValueError(f'rendering requires {total_work} voice samples, exceeding limit {max_work_samples}')

    mix = np.zeros((total_frames, 2), dtype=np.float64)
    for voice in all_voices:
        _render_voice_into_mix(mix, voice, sample_rate, fade_samples, loop)

    peak_dbfs = arrangement.get('peak_dbfs')
    if peak_dbfs is not None and mix.size > 0:
        peak = float(np.max(np.abs(mix)))
        if peak > 0.0:
            target = 10.0 ** (peak_dbfs / 20.0)
            mix *= target / peak

    return mix


def encode_wav_bytes(stereo: np.ndarray, sample_rate: int, *, sample_format: str = 'int16') -> bytes:
    """Encode a ``(frames, 2)`` float64 stereo buffer into deterministic PCM WAV bytes."""
    if sample_format not in SUPPORTED_WAV_FORMATS:
        raise ValueError(f'unsupported WAV output format: {sample_format!r}; only int16 is supported')
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError('sample_rate must be a positive integer')
    array = np.asarray(stereo, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError('stereo buffer must have shape (frames, 2)')
    if not np.isfinite(array).all():
        raise ValueError('stereo buffer contains non-finite samples')

    clipped = np.clip(array, -1.0, 1.0)
    pcm = np.rint(clipped * PCM16_SCALE).astype('<i2')
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.reshape(-1).tobytes())
    return buffer.getvalue()


def render_wav_bytes(
    arrangement: dict,
    sequence: dict,
    patches: list[dict] | tuple[dict, ...],
    *,
    max_mix_bytes: int = MAX_MIX_BYTES,
    max_work_samples: int = MAX_WORK_SAMPLES,
) -> bytes:
    """Render an arrangement directly into deterministic stereo int16 PCM WAV bytes."""
    sample_format = arrangement.get('sample_format')
    if sample_format not in SUPPORTED_WAV_FORMATS:
        raise ValueError(f'unsupported WAV output format: {sample_format!r}; only int16 is supported')
    stereo = render_arrangement(
        arrangement,
        sequence,
        patches,
        max_mix_bytes=max_mix_bytes,
        max_work_samples=max_work_samples,
    )
    return encode_wav_bytes(stereo, arrangement['sample_rate'], sample_format=sample_format)


def write_wav(
    path: str | Path,
    arrangement: dict,
    sequence: dict,
    patches: list[dict] | tuple[dict, ...],
    *,
    max_mix_bytes: int = MAX_MIX_BYTES,
    max_work_samples: int = MAX_WORK_SAMPLES,
) -> dict:
    """Render an arrangement and write deterministic stereo int16 PCM WAV to ``path``."""
    sample_format = arrangement.get('sample_format')
    if sample_format not in SUPPORTED_WAV_FORMATS:
        raise ValueError(f'unsupported WAV output format: {sample_format!r}; only int16 is supported')
    info = check_arrangement(arrangement, sequence, patches)
    stereo = render_arrangement(
        arrangement,
        sequence,
        patches,
        max_mix_bytes=max_mix_bytes,
        max_work_samples=max_work_samples,
    )
    wav_bytes = encode_wav_bytes(stereo, arrangement['sample_rate'], sample_format=sample_format)
    target = Path(path)
    target.write_bytes(wav_bytes)
    peak = float(np.max(np.abs(stereo))) if stereo.size > 0 else 0.0
    return {
        'samples': info['samples'],
        'duration_s': info['duration_s'],
        'sample_rate': arrangement['sample_rate'],
        'channels': 2,
        'sample_format': sample_format,
        'peak': peak,
        'notes_played': info['notes_played'],
        'notes_left_out': info['notes_left_out'],
        'bytes': len(wav_bytes),
    }
