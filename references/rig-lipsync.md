# Lip-sync CLI (`rig.py generate-lipsync`)

Generates a validated `AnimationClip` JSON with morph-target viseme tracks from
a local PCM WAV file. It does not generate audio, synthesize speech or call
network services. The rig run directory is read-only and is preserved unchanged.

## Command

```bash
python scripts/rig.py generate-lipsync --run-dir DIR --audio FILE.wav \
  [--transcript TEXT | --cues CUES.json] \
  [--fps 24] [--id CLIP_ID] [--output CLIP.json]
```

Modes are mutually exclusive:

- **Audio-only** (neither `--transcript` nor `--cues`): derives mouth energy
  and broad spectral-band shapes directly from the WAV file.
- **Transcript** (`--transcript TEXT`): aligns explicit ARPAbet phones or a
  broad English grapheme approximation across measured speech windows.
- **Explicit cues** (`--cues CUES.json`): converts caller-supplied timed viseme
  intervals against the actual WAV duration.

Passing both `--transcript` and `--cues` is rejected.

When `--output` is supplied, the resulting `AnimationClip` is validated with
`validate_animation` before writing a fresh file exclusively. Existing files
(including symlinks) are not overwritten, and errors leave no output file.

## Input Bounds

- **Audio (`--audio`)**: uncompressed (`NONE`) PCM WAV, mono or stereo,
  8/16/24/32-bit, sample rate up to 192 kHz, nonempty, at most 64 MiB and
  duration within `min(120, limits.duration)` seconds. Per-channel power is
  used so opposite-polarity stereo does not cancel.
- **Transcript (`--transcript`)**: UTF-8 text up to 4096 characters containing
  at least one token. Supports bracketed or space-separated ARPAbet symbols
  with optional vowel stress (`0`/`1`/`2`), plus a broad English grapheme
  fallback.
- **Cue JSON (`--cues`)**: regular UTF-8 JSON file up to 1 MiB containing an
  array of at most 10,000 objects with exact keys `start`, `end` and `viseme`.
  - Duplicate JSON keys, booleans, `NaN`, `Infinity` and extra keys are
    rejected.
  - Times must be finite numbers satisfying `0 <= start < end <= actual_wav_duration`.
  - Intervals must be ordered and non-overlapping (`start >= previous_end`).
  - `viseme` must be one of the 15 symbols in `rig_facial.VISEMES`:
    `sil`, `PP`, `FF`, `TH`, `DD`, `kk`, `CH`, `SS`, `nn`, `RR`, `aa`, `E`,
    `ih`, `oh`, `ou`.

## Timing

- The clip duration equals the exact PCM sample count divided by sample rate
  (`len(samples) / rate`).
- Integer FPS is bounded to `1 <= fps <= min(60, limits.fps)`.
- The final key is placed at the exact PCM endpoint. When the last regular
  frame would round to the same `float32` glTF timestamp, the endpoint replaces
  it so exported sampler inputs remain strictly increasing.
- **Audio-only mode** evaluates 30 ms windows centered on frame times with a
  causal 60 ms smoothing envelope that decays back to `sil`.
- **Transcript mode** detects speech windows in 5 ms blocks independent of FPS
  so words never animate silence.
- **Cue and transcript conversion** applies 40 ms linear edge ramps inside
  speech intervals. If playback frames miss the ramp peak, an interior midpoint
  key preserves it when distinct from both boundaries in `float32`. Explicit
  `sil` cues and gaps hold full silence, including between frames.

## Binding Requirements

- Lip-sync uses morph-only authored controls; bone tracks are rejected.
- `viseme-sil` is required, plus at least one positive-weight speech viseme
  morph:
  - Audio-only mode requires at least one of `viseme-oh`, `viseme-aa`,
    `viseme-SS`, `viseme-PP`.
  - Transcript and cue modes accept any speech viseme in `rig_facial.VISEMES`
    other than `sil`.
- `jaw-open` is optional and is driven alongside vowel shapes (`aa`, `E`, `ih`,
  `oh`, `ou`) in transcript/cue modes and low/mid energy in audio-only mode.
- Qualified `mesh::morph` targets are supported. Morph weights must be finite
  and in `[0, 1]`. No two lip-sync controls may share the same `(mesh, morph)`
  target.
- Manifest-authored `incompatible` expression pairs are checked on both
  endpoints of every linearly interpolated segment across all modes.
- Resulting keyframe counts must fit within `limits.keyframes`.

## Heuristic Limitations

- **Not phoneme recognition or neural ASR**: audio-only mode uses RMS energy,
  FFT spectral bands and zero-crossing rate. Tones, music, noise, accents and
  recording levels can be misclassified.
- **Approximate transcript alignment**: grapheme-to-phoneme rules are a small
  English fallback; silent letters, foreign words and exceptions are not
  inferred.
- **No audio generation or geometry inference**: the command only maps existing
  audio/text/cues to existing authored morph bindings. Output clips should be
  reviewed and edited for the intended character and dialogue.
