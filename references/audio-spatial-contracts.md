# Beat, 3D sound and soundscape contracts

Three strict, versioned records describe musical beats, moving sounds around a listener and
looping ambient beds. This foundation only validates them. It finds no beat, mixes no sound
and synthesizes nothing. [Silent video](silent-video.md) uses none of this and still refuses
every audio stream.

```sh
python scripts/audio_spatial.py capabilities
python scripts/audio_spatial.py validate --file examples/audio-spatial/beat-grid.json
python scripts/audio_spatial.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the sample rates, names,
constants and limits below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record, then
the size and SHA-256 of every file the record declares. It does not read the sound in a WAV
file. Paths start from `--root`, which defaults to the record's folder. Failures print a JSON
error to stderr and exit with status 2. An error names the place in the record. It never
repeats a rejected value, an unknown field name or a local path.

## Records

Definitions live in `scripts/audio_spatial_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example in `examples/audio-spatial/` |
| --- | --- | --- |
| `audio-beat-grid` | Tempo, beats, downbeats and how to snap to them | `beat-grid.json` |
| `spatial-audio-scene` | A moving listener, sounds that move around it, and the output | `drone-pass.json` |
| `ambient-soundscape-spec` | Seeded layers of a looping ambient bed | `soundscape.json` |

- Every field is required except `extensions`, a list of namespaced payload files as in the
  Model3D records. A part that does not apply is null.
- Whole numbers must be written without a decimal point.
- Field names end in their unit: `_s` seconds, `_m` meters, `_hz` hertz, `_db` decibels,
  `_dbfs` decibels relative to full scale. `sample_rate` is in hertz, as in the 2D
  production records. It is one of the rates that `capabilities` lists, 8000 to 192000.
- No time or length exceeds 3600 seconds. A length holds the whole number of samples nearest
  to seconds times `sample_rate`, and a half rounds up.
- A WAV reference holds `path`, `sha256` and `bytes`, at most 512 MiB for one file and 1 GiB
  for all files of a record.

Version 1 can grow only by optional fields, so that existing records stay valid. The absence
of such a field means "not stated", not zero or a default. Anything else needs a new
`schema_version`.

Validation does not limit how much work a record asks for. An hour at 192000 Hz with 64
sounds is valid, so each consumer has to set its own limits.

## `audio-beat-grid`

| Field | Meaning |
| --- | --- |
| `sample_rate` | Rate of the WAV file, or the rate that an authored grid is meant for |
| `wav_ref` | The WAV file that the grid belongs to. Null only for an authored grid |
| `tempo_source` | `detected` in the WAV file, or `authored` by a person |
| `bpm` | Beats per minute, 1 to 1000 |
| `time_signature` | `numerator` is the number of beats in a bar, `denominator` the note that one beat stands for |
| `beat_times_s` | Time of every beat, rising, counted from the first sample |
| `downbeats` | Positions in `beat_times_s`, counted from 0, of the first beat of every bar |
| `snap_policy` | `nearest` or `next_downbeat` |

- One entry of `beat_times_s` is one beat of `bpm` and of `time_signature`. A 6/8 bar that is
  counted in six therefore has six entries and a `bpm` that counts eighth notes.
- The tempo may drift. `bpm` must lie between the slowest and the fastest tempo of the grid,
  with 5 % to spare. This refuses half and double tempo on a steady grid.
- Beats before the first downbeat are a pickup. Single bars may be shorter or longer than the
  time signature, and then `downbeats` counts. The numerator must lie between the shortest and
  the longest bar.
- `downbeats` may be empty when the bars are unknown, but not with `next_downbeat`.
- `nearest` moves an event to the closest beat, and to the earlier one of two equally close
  beats. `next_downbeat` moves it to the first downbeat at or after it. An event after the
  last downbeat has no target: leave it in place and report it.

## `spatial-audio-scene`

| Field | Meaning |
| --- | --- |
| `sample_rate`, `duration_s` | Rate and length of the output |
| `output_mode` | `binaural_hrtf`, `stereo_vbap` or `ambisonics_foa` |
| `listener.trajectory` | Keys with `time_s`, `position_m`, `forward` and `up` |
| `emitters` | 1 to 64 sounds, see below |

| Field of an emitter | Meaning |
| --- | --- |
| `wav_ref` | A mono WAV file at the rate of the scene, which the mixer has to check |
| `start_s` | Moment at which the first sample leaves the emitter. The file plays once |
| `gain_db` | Gain at `ref_distance_m`, -120 to 24 |
| `ref_distance_m`, `rolloff` | Loss over distance, see below |
| `air_absorption` | Loss of high frequencies, see below |
| `doppler_scale` | 0 for no Doppler effect, 1 for the physical one, at most 10 |
| `trajectory` | Keys with `time_s` and `position_m` |

### Axes and movement

Positions are in the right-handed Scene3D world, in meters with +Y up. `forward` and `up` have
length 1 and are at a right angle, both within 0.000001. The listener's right is
`forward x up`. To follow a Camera3D camera, use its position, its local -Z axis as `forward`
and its local +Y axis as `up`, all in world space.

Key times rise and lie within the scene. Between two keys a position moves in a straight line
at constant speed, and the listener turns at constant speed around one axis, the shorter way.
A turn of more than 179 degrees between two keys is refused, because its direction would be
unclear. Before the first key and after the last one nothing moves, so one key describes
something that stands still.

A scene is one continuous take. A cut would make the listener jump, so start a new scene there.

### What the listener hears

With `d` as the distance between an emitter and the listener at one moment:

- **Delay and Doppler:** what leaves the emitter at time `t` is heard at
  `t + doppler_scale * d / 343`, with the distance and direction of time `t`. An emitter that
  comes closer at `v` meters per second is then heard at `343 / (343 - doppler_scale * v)`
  times its pitch. What would arrive after the scene is cut off.
- **Speed:** the relative speed of emitter and listener times `doppler_scale` must stay below
  343 m/s at every moment. With `doppler_scale` 0 any speed is accepted.
- **Distance:** the amplitude is multiplied by `(ref_distance_m / max(d, ref_distance_m)) ^ rolloff`.
  Rolloff 1 is the inverse-square law for energy, 6 dB for every doubling of the distance. An
  emitter never gets louder than `gain_db` when it comes closer than `ref_distance_m`.
- **Air:** a one-pole low-pass filter that loses `air_absorption * 0.023 * d` dB at 4000 Hz.
  With 1 this is about the loss at 20 degrees Celsius and 70 % humidity.
- **At the same place:** with `d` 0 there is no direction. Play the sound centered.

### Output

| `output_mode` | Channels in file order | Layout |
| --- | --- | --- |
| `binaural_hrtf` | left, right | Headphones; the head has a radius of 0.0875 m |
| `stereo_vbap` | left, right | Speakers 30 degrees to the left and right of `forward` |
| `ambisonics_foa` | W, Y, Z, X | First order, ACN order, SN3D |

Ambisonic axes turn with the listener: X is `forward`, Y is the listener's left and Z is `up`.
A sound in front has only W and X, and a sound on the left has a positive Y.

## `ambient-soundscape-spec`

| Field | Meaning |
| --- | --- |
| `sample_rate`, `channels`, `sample_format` | Output WAV: 1 or 2 channels, `int16` or `float32` |
| `seed` | 0 to 4294967295. The same record always gives the same sound |
| `duration_s` | Length of the finished loop, 0.001 or more |
| `loop_crossfade_s` | Length of the crossfade at the seam, at most `duration_s` |
| `layers` | 1 to 16 layers that are added together |

| Field of a layer | Meaning |
| --- | --- |
| `bed` | `wind`, `rain`, `room_tone` or `ocean_surf` |
| `level_dbfs` | RMS level of the noise and droplets, before the swell |
| `noise_color` | `white`, `pink` or `brown` |
| `low_cut_hz`, `high_cut_hz` | Removes what is below or above, or null |
| `swell` | Slow change of level: `rate_hz` and `depth`, or null. Required for `ocean_surf` |
| `droplets_per_s` | Average number of drops in a second for `rain`, null for every other bed |
| `tone` | A steady sine, such as the hum of a room: `frequency_hz` and its own `level_dbfs`, or null |

- A level of 0 dBFS is an RMS of 1.0, where 1.0 is full scale. A full-scale sine is at
  -3.01 dBFS.
- **Seam:** make the noise and droplets longer than the loop by the crossfade. The extra end fades out
  over the start of the loop, which fades in, with equal power (cosine and sine). The last
  sample then runs into the first one.
- **Whole cycles:** the swell and the tone use the nearest rate that fits a whole number of
  cycles into the loop, so they repeat without a crossfade. A loop that is too short for one
  cycle is refused. One percent short still counts as one cycle.
- The swell multiplies the noise and droplets of its layer by a factor between `1 - depth`
  and 1. It does not change the tone.
- Every frequency is below half the sample rate, and `low_cut_hz` is below `high_cut_hz`.
- Take the random numbers of a layer from `seed` and the layer's `id`, not from its place in
  the list. Then adding a layer leaves the others as they were.
- The levels do not promise that the sum fits. A synthesizer must turn the whole mix down and
  report by how much, or refuse it. It must never clip.

## What a consumer must still check

A valid record is a consistent request. It does not show that a WAV file can be read, that its
rate, channels and length fit the record, that detected beats match the music or that a mix
was made. Settings without a field, such as the shadow of the head, the slope of a filter or
the fade of a swell, are choices of the consumer, which should report them.
