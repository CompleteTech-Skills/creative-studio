# MIDI sequence, synth and arrangement contracts

Three strict, versioned records describe a piece of music as notes, the synthetic instruments
that can play it, and which instrument plays what, how loud and from where. This foundation only
validates them. A separate reader imports MIDI files; it composes nothing and makes no sound.
[Silent video](silent-video.md) uses none of this and still refuses every audio stream.

```sh
python scripts/midi_seq.py capabilities
python scripts/midi_seq.py validate --file examples/midi/night-shift-loop.json
python scripts/midi_seq.py validate --file SPEC.json --root PROJECT_ROOT
```

Piano rolls are available through the Python functions `midi_viz.render_svg` and
`midi_viz.render_png` (the latter needs Pillow). The legend uses the first track color to show how
notes shade from light at velocity 1 to full color at velocity 127.
There is no piano-roll CLI command.

`capabilities` needs only the Python standard library. It lists the names, conventions and limits
below and what the validation CLI does not implement. MIDI file reading is available separately
through the Python reader described below; it is not a CLI operation.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record and the
records it links to, and the size and SHA-256 of every file that any of them declares. Two kinds of
file are only counted and hashed, and `files_only_hashed` in the report counts them: extensions, and
a beat grid, of which only the `kind` is read. Paths, also those in a linked record, start from
`--root`, which defaults to the folder of `--file`. Failures print a JSON error to stderr and exit
with status 2. An error names the place in the record, and `/sequence#/tracks/0/notes/3` is a place
in the linked sequence. It never repeats a rejected text, an unknown field name or a local path.

## Records

Definitions live in `scripts/midi_contracts.py`. `python scripts/generate_schemas.py` writes the
matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example in `examples/midi/` |
| --- | --- | --- |
| `midi-sequence-spec` | Tempo, time signatures, keys and tracks of notes | `night-shift.json` |
| `synth-patch-spec` | One instrument: how it makes its sound | `bell.json`, `pluck.json`, `organ.json`, `bass.json`, `kit.json` |
| `score-arrangement-spec` | Which patch plays which track, level, pan and output | `night-shift-loop.json` |

- An arrangement names its sequence and its patches by path, size and SHA-256. So it always says
  exactly what it plays. The music of the example was written for it.
- Every field is required except `extensions`, a list of namespaced payload files as in the
  Model3D records. A part that does not apply is null.
- `conventions` is a fixed block that repeats the units and rules below.
- Whole numbers must be written without a decimal point.
- Field names end in their unit: `_ticks` ticks, `_s` seconds, `_hz` hertz, `_db` decibels, `_dbfs`
  decibels relative to full scale. `tick` is in ticks, `bpm` in quarter notes per minute and
  `sample_rate` in hertz.

Version 1 may accept more later: a new optional field, one more name or a wider limit. It never
refuses a record that it accepts now, and never changes what such a record means. The absence of a
field that was added later means "not stated", not zero or a default. Anything else needs a new
`schema_version`.

## `midi-sequence-spec`

| Field | Meaning |
| --- | --- |
| `ppqn` | Ticks in a quarter note, 48 to 960 |
| `length_ticks` | Length of the piece, silence at the end included |
| `tempo_events` | `tick` and `bpm`, 4 to 1000 |
| `time_signatures` | `tick`, `numerator` and `denominator` |
| `keys` | `tick`, `tonic` and `scale`. Empty when no key is known |
| `tracks` | 1 to 64 tracks with `id`, `name`, `notes`, `controls` and `programs` |
| `beat_grid` | The beats of a recording that the piece follows, or null |

| List of a track | Fields |
| --- | --- |
| `notes` | `tick`, `duration_ticks`, `channel`, `pitch`, `velocity` |
| `controls` | `tick`, `channel`, `controller`, `value` |
| `programs` | `tick`, `channel`, `program` |

All lists of a sequence together hold at most 50000 entries. A note is one entry, although a MIDI
file needs two events for it.

A track's `name` is null or 1 to 128 Unicode code points. A MIDI reader replaces each control
character (U+0000–001F and U+007F–009F), line or paragraph separator (U+2028 and U+2029) and
unpaired surrogate (U+D800–DFFF) with a space. Trim surrounding spaces, keep the first 128 code
points and use null if nothing remains. Report changes to the name.

### Numbers

- **Channels** count from 0 to 15, as in the bytes of a MIDI file. Devices and programs usually show
  1 to 16, so their drum channel 10 is 9 here.
- **Programs** count from 0 to 127, as in the file. Printed lists of General MIDI sounds count from
  1, so their 11, a music box, is 10 here.
- **Pitch** 60 is middle C and 69 is the A above it, usually 440 Hz. This guide calls middle C "C4".
  Some makers call it C3, so go by the number.
- **Velocity** is 1 to 127. A note-on with velocity 0 is [a note-off in
  MIDI](https://www.cs.cmu.edu/~music/cmp/archives/cmsip/readings/davids-midi-spec.htm), so no note
  can have it.
- **Controllers** are 0 to 119. The numbers 120 to 127 are commands, such as "all notes off", and
  have no place here because every note has its own end.

### Time

- **Zero:** tick 0 is second 0 of the piece. Silence before the first note is part of the piece. It
  is kept and never cut.
- **Tempo:** `bpm` counts quarter notes per minute, whatever the time signature. An
  `audio-beat-grid` counts its own beats instead, so its tempo is `bpm * denominator / 4`.
- **Whole microseconds:** a MIDI file stores a tempo as whole microseconds per quarter note. So the
  time follows from `floor(60000000 / bpm + 0.5)` using the exact JSON decimal. 90 bpm lasts 666667
  microseconds. A reader writes `60000000 / microseconds`, and gets the same number back.
- **Changes:** a tempo holds from its tick until the next entry. There are no gradual changes: a
  slowdown is a row of entries.
- **Seconds and samples:** count from the start of the piece, never from the event before, so that
  rounding does not add up. A tick falls on the nearest sample, and a half rounds up. `Clock` in
  `midi_contracts.py` does this with whole numbers, so the result has no rounding of its own.

```text
quarter  = floor(60000000 / bpm + 0.5)
seconds  = sum over tempos of (ticks at this tempo * quarter) / (ppqn * 1000000)
sample   = floor(seconds * sample_rate + 0.5)
```

An example with 480 ticks per quarter note, 120 bpm from tick 0 and 90 bpm from tick 1920:

| Tick | Seconds | Sample at 48000 Hz |
| --- | --- | --- |
| 480 | 0.5 | 24000 |
| 1920 | 2 | 96000 |
| 2400 | 2.666667 | 128000 |
| 2401 | 2.668056 | 128067 |

A piece lasts at most 3600 seconds.

### Bars

- `denominator` is the note that is one beat, and `numerator` the number of beats in a bar. A beat
  must be a whole number of ticks.
- The first tempo and the first time signature are at tick 0. Nothing is assumed: where a MIDI file
  has none, a reader writes the [defaults of the
  format](https://www.music.mcgill.ca/~ich/classes/mumt306/StandardMIDIfileformat.html), 120 bpm and
  4/4.
- Every time signature starts a new bar at its tick, even in the middle of a bar, which is then cut
  short. So a pickup is a short first bar with a time signature of its own.
- `bar_starts(sequence)` gives the tick of every bar line. The first bar is bar 0 here. The last bar
  may be cut short by `length_ticks`.

### Notes

- A note sounds from `tick` up to, but not at, `tick + duration_ticks`. So a note can start at the
  tick at which another one ends. It ends no later than `length_ticks`.
- Within a track, notes are in the order of tick, then channel, then pitch. The same pitch on the same
  channel cannot start again while it is still held, because a MIDI file could not say which of the
  two a note-off ends. A sequence can hold such overlaps on separate tracks, but
  `write_smf` refuses them in both formats.
- **At one tick,** first notes end, then controllers and programs change in the order of the tracks
  and lists, and then notes start. Bank select belongs before its program, so controllers come first.
- **Not applied:** controllers and programs are kept for other programs. A renderer of version 1
  ignores them, the sustain pedal and channel volume included, until a later field says otherwise.

### Keys

`tonic` is one of 18 names from `Cb` to `A#`. `scale` is `major`, `minor`, `harmonic_minor`,
`dorian`, `phrygian`, `lydian`, `mixolydian`, `major_pentatonic` or `minor_pentatonic`. A key holds
until the next entry. It is a label: notes outside the scale are valid.

`scale_pitch_classes(tonic, scale)` gives the notes of a key, and `key_sharps(tonic, scale)` the
sharps of its signature, or minus the flats. A key that needs more than seven is refused, because no
MIDI file can hold it.

### Following a recording

`beat_grid.file` names an `audio-beat-grid`, and `tick_0_s` says at which second of that grid tick 0
lies. A negative number means that the piece starts before the recording. `validate` does not check
that the grid is valid or that the tempo of the piece fits it.

### From and to a MIDI file

`scripts/midi_smf.py` provides `read_smf(path)`, returning `(sequence, notices)`.
It reads regular, non-symlinked files of at most 8 MiB, with a budget of 50000
input events and the sequence event limit. Input paths must not contain `..`
components. It raises a path-free `ValueError`
for malformed or unsupported input. Notices describe discarded or changed data,
including dangling notes and conflicting map events. When the division is below
48 PPQN, the reader emits one `ppqn-rescaled` notice per file with `source_ppqn`
and `result_ppqn`. All notice ticks use the sequence's PPQN. Sequence and track
names (`FF 03`) must occur at tick 0. The reader decodes them as UTF-8 with
replacement for invalid bytes. It keeps the last name on each track and reports
each displaced name by track and tick. The reader skips unknown chunks by their declared
length and reports the number skipped. Missing tempo or meter at tick 0 becomes 120 bpm
or 4/4 respectively. Type 1 track 0 without musical events is omitted unless
it is needed to provide the required track. `write_smf(sequence, fmt=1)` returns bytes, with format 0 or 1 selected explicitly;
the caller saves them. It uses whole-microsecond tempos, deterministic event ordering,
and an end-of-track at the sequence length on every track. Format 1 writes a separate
conductor track. Players can merge simultaneous events from different tracks in any
order. For that reason, if several tracks use one channel at the same tick, format 1
accepts only a group of note starts or a group of note ends on that channel. Keep
ordered events such as bank select and program change together on one track.
Format 0 merges tracks and retains only the first track name. Both formats refuse
overlapping notes of the same pitch on the same channel across tracks. When a player
sends tracks to a shared MIDI output, a note-off cannot identify the track that
started the note. Track IDs, beat-grid links, extensions,
and sequence identity have no SMF representation. Both formats enforce the 8 MiB,
50000 encoded-event and four-byte delta limits. Names that the reader would trim are
refused. No audio is produced. `midi_seq.py` remains a record-validation CLI.

`quantize_starts(sequence, division, swing=0)` is separate and returns a copy. Division
is 4, 8, 16 or 32; swing ranges from 0 to 1 and delays each odd grid line by up to half
one grid step. Nearest-grid ties and fractional-tick ties go later. Within each track,
repeated notes on the same channel and pitch start at least one tick apart. Earlier
notes are shortened if needed. A collision without room before the end is refused.
Quantization can create overlaps between tracks that `write_smf` will refuse.
Other events and the sequence length are unchanged.


This is how a [standard MIDI file](https://www.music.mcgill.ca/~ich/classes/mumt306/StandardMIDIfileformat.html)
and a sequence correspond. Read types 0 and 1. Refuse type 2 because its tracks have independent
timelines. Refuse any conversion that cannot meet the sequence limits.

| In the file | In the sequence |
| --- | --- |
| Division, 1 to 32767 | `ppqn`. Below 48, multiply the division and all ticks by the smallest integer that brings the division to at least 48. Above 960, or when it counts film frames, version 1 cannot hold the file exactly, so refuse it |
| Note-on and its note-off | One entry of `notes` |
| Note-on that never gets a note-off | A note that ends at `length_ticks`. Report it. Without a tick left, leave it out and report that |
| Note-on while the same note is held | The earlier note ends there. Of two at one tick, keep the later one in the file. Report it |
| Note-off at the tick of its note-on | `duration_ticks` 1. Some files write drums that way. Apply the end-of-track rule below |
| Velocity of a note-off | Not kept |
| Controllers 0 to 119 and program changes | Keep in `controls` and `programs`, preserving file order within each list at a tick |
| Channel mode commands (controllers 120 to 127) | Omit and report each command. Do not treat it as a note-off |
| Set tempo, 24 bits | Convert 60000 to 15000000 microseconds per quarter to `bpm` in `tempo_events`. Refuse values outside that range |
| First track of a type 1 file | On export, put all tempos, time signatures and keys here. It becomes a track of the sequence only if it also has notes, controllers or programs |
| Time signature | `time_signatures`. Metronome clicks are not kept. A file whose quarter note does not hold 8 thirty-seconds cannot be held |
| Key signature | `keys` with `major` or `minor`. Export both bytes as described below |
| End of track | Use the latest end as the initial `length_ticks`, then allow for same-tick hits below |
| Pitch bend, pressure, lyrics, markers and system messages | No field. Report what was left out |

For a key signature (`FF 59 02 sf mi`), export the signed `key_sharps(tonic, scale)` count
and the mode byte below. Other scales cannot be represented exactly and are refused.
Import recovers the conventional major or minor name for those bytes.

| Scale | Mode byte |
| --- | --- |
| `major` | 0 |
| `minor` | 1 |
| `harmonic_minor` | Refused |
| `dorian` | Refused |
| `phrygian` | Refused |
| `lydian` | Refused |
| `mixolydian` | Refused |
| `major_pentatonic` | Refused |
| `minor_pentatonic` | Refused |

On import, collect tempos, time signatures and keys from every track. Report any in later tracks
of a type 1 file. Sort by tick, then track number, then order within the track. At each tick keep
only the last tempo, last time signature and last key, reporting discarded entries. Supply the
defaults above for tempo and meter missing at tick 0.

For each same-tick hit it keeps, the reader extends the duration from zero to one tick and
emits a `note-duration-extended` notice with the zero-based source `track`, sequence `tick`,
`channel` and `pitch`. This applies even when silence follows the hit.

If a same-tick hit starts at the latest track end, extend the sequence by one tick for all such
hits and report the extension. For example, if the hit and track both end at tick 1920, set `length_ticks` to 1921.
Refuse the file if that would exceed 268435455 ticks or 3600 seconds. Use the resulting length
when closing notes without a note-off. If the length is still zero, refuse the file.

## `synth-patch-spec`

| Field | Meaning |
| --- | --- |
| `engine` | `additive`, `two_op_fm`, `subtractive_svf`, `karplus_strong` or `drum_kit` |
| `max_voices` | Notes that one part can sound at once, releases included, 1 to 32 |
| `velocity_sensitivity` | How much the velocity matters, 0 to 1 |
| `a4_hz` | Frequency of pitch 69, 380 to 480 |
| `envelope` | `attack_s`, `decay_s`, `sustain_level` and `release_s` |
| `filter` | `cutoff_hz` and `resonance_q`, only for `subtractive_svf` |
| `additive`, `two_op_fm`, `subtractive_svf`, `karplus_strong`, `drum_kit` | Settings of the engine. The other four are null |

For a drum kit, `a4_hz` and `envelope` are null too.

- **Pitch:** `a4_hz * 2 ^ ((pitch - 69) / 12)`. With 440, middle C is 261.626 Hz.
- **Velocity:** the amplitude is `(velocity / 127) ^ (2 * velocity_sensitivity)`. With 1, half the
  velocity is 12 dB quieter. MIDI itself does not define this. The square is [the curve of the DLS
  format for sound
  banks](https://midi.org/community/midi-specifications/how-do-controllers-calculate-velocity).
- **Envelope:** the amplitude rises in a straight line for `attack_s`, falls to `sustain_level`
  during `decay_s`, stays there until the note ends, and falls to zero during `release_s`. A note that
  ends earlier is released from the level it has reached. No time can be zero, because a jump clicks.
- **Fall:** decay and release have the shape of a sound that loses 60 dB, moved a little so that they
  end exactly on time. With `x` as the share of the time that has passed, the fall is
  `(1000 ^ (1 - x) - 1) / 999`. `envelope_gain(envelope, held_s, time_s)` gives the whole envelope.
- **Order:** wave, filter, envelope, velocity, then the gain and pan of the part.
- **Too many notes:** when a note needs a voice and none is free, the voice that was released first
  gives way. If none is released, take the earliest start. A drum stays active until its decay
  ends. Break ties by earliest start, then lowest pitch, then lowest channel. The stolen voice
  fades with the same fall within 0.005 s, ending no later than it would have without stealing.
  The fade does not count as a voice.

### Engines

`f` is the frequency of the note and `t` the time since its start. The ideal wave at
velocity 127 stays between -1 and 1. Removing high harmonics can push a saw or square beyond
that range even before filtering. Preserve overshoot through mixing. Do not clip individual
voices, parts or the mix before applying the final level.

| Engine | Settings | Wave |
| --- | --- | --- |
| `additive` | 1 to 64 `partials` with `ratio` and `level`, in the order of ratio | Sum of `level * sin(2 pi * ratio * f * t)`, divided by the sum of the levels |
| `two_op_fm` | `modulator_ratio`, `modulation_index` | `sin(2 pi * f * t + index * sin(2 pi * ratio * f * t))` |
| `subtractive_svf` | `waveform`, `saw` or `square` | A saw that rises from 0 at the start, or a square that starts with its high half. Then the low-pass filter |
| `karplus_strong` | `ring_s`, `brightness` | A loop of one period that starts with noise |
| `drum_kit` | 1 to 128 `drums` | See below |

- **Filter:** a state-variable low-pass of 12 dB per octave. `resonance_q` is its gain at `cutoff_hz`:
  1 is 0 dB and 2 is 6 dB. The cutoff is the same for every note. A voice can exceed 1 after it.
- **String:** each time around the loop, a sample becomes `(1 - d) * new + d * previous` with
  `d = (1 - brightness) / 2`, and is multiplied by one gain. With brightness 0 this is the classic
  average of two samples.
  - **Tuning:** the whole loop, this filter included, is as long as one period. With brightness 0 the
    filter takes exactly half a sample, so `sample_rate / f - 0.5` samples are left for the delay. That
    is rarely a whole number, so the delay needs a part for fractions.
  - **Ringing:** the gain makes the fundamental fall by 60 dB in `ring_s`, but it is never above 1. The
    filter alone can be faster on high notes: with brightness 0 at 48000 Hz, C6 rings for at most
    2.8 s and C7 for 0.35 s. Such a string rings shorter than `ring_s`.
  - **Start:** the noise has no constant part, and holds enough of the fundamental to make it the
    strongest partial. How is a choice of the synthesizer.
- **Frequency modulation** can make a pitch meter read the octave. The crossover depends on the
  modulator ratio. At ratio 1, negative frequencies reflect onto positive harmonics with reversed
  sine sign. Add coincident sidebands with their signs before taking the magnitude. The octave
  overtakes the fundamental between indices 1.18 and 1.19 in this case.

| Index at ratio 1 | Amplitude at `f` | Amplitude at `2f` |
| --- | --- | --- |
| 1.18 | 0.526 | 0.524 |
| 1.19 | 0.519 | 0.528 |
| 1.30 | 0.437 | 0.563 |

- **Aliases:** leave out every partial at or above half the sample rate. How to keep a saw, a square
  and frequency modulation clean is a choice of the synthesizer.

| Field of a drum | Meaning |
| --- | --- |
| `pitch` | The note that plays it. General MIDI has a kick at 36, a snare at 38 and a closed hihat at 42 |
| `sound` | `kick`, `snare` or `hihat` |
| `tone` | `start_hz`, `end_hz` and `sweep_s`: the frequency falls from the first to the second with the fall above, then stays. Null for a hihat |
| `decay_s` | From the hit to silence, with the fall above |
| `gain_db` | Level within the kit, -60 to 0 |

A drum rings for its `decay_s`, however long its note is. How much noise a sound contains is a choice
of the synthesizer.

## `score-arrangement-spec`

| Field | Meaning |
| --- | --- |
| `sequence` | The piece |
| `parts` | 1 to 64 parts with `track`, `channel`, `patch`, `gain_db` and `pan` |
| `sample_rate` | One of the rates that `capabilities` lists, 8000 to 192000 |
| `sample_format` | `int16` or `float32` |
| `output_mode` | `stereo`: left, right |
| `ending` | `loop` or `ring_out` |
| `peak_dbfs` | Level of the largest sample of both channels, -60 to 0, or null to leave the level alone |
| `seed` | 0 to 4294967295. The same records always give the same sound |

- **Parts:** a part plays the notes of one track, or with `channel` only those on that channel, as a
  type 0 file with all channels in one track needs. A numbered channel must have at least one note
  on that track. Otherwise validation lists the channels with notes. Use `null` for the whole track,
  even when it is empty. No note can belong to two parts. Notes without a
  part are silent, so an arrangement with one part gives a stem. The report counts them in
  `notes_left_out`. Each part has its own voices, also when two parts share a patch.
- **Start:** sample 0 is tick 0. A note starts at the sample of its tick, with the attack at zero.
- **End:** a note is released at the sample of its end, and is silent after the whole number of
  samples nearest to `release_s`. A drum is silent `decay_s` after its hit.
- **`ring_out`** counts every selected note in full, even after voice stealing. Take the latest
  of the sequence end, each pitched note's end sample plus its full release, and each drum's
  start sample plus its full decay. Round each tail separately to the nearest sample, halves up.
  Use the exact JSON duration. At 44100 Hz, 0.175 s gives 7717.5 samples and rounds to 7718,
  while 0.17499999999999999 s rounds to 7717.
  Simultaneous notes all count. Keep any resulting silence. For example, a note held to 4 s
  with a 2 s release requires 288000 samples at 48000 Hz even if another note steals its voice
  at 0.5 s.
- **`loop`:** the sound is exactly as long as the sequence, to the nearest sample. What rings past the
  end is added to the start, more than once if it is longer than the loop. Voices are counted before
  that. A loop that should sound whole ends at a bar line, but nothing checks this.
- **Level:** 1.0 is full scale and 0 dBFS, and `int16` stores it as 32767. A part multiplies its
  voices by `10 ^ (gain_db / 20)`.
- **Pan:** left is `sin((1 - pan) * pi / 4)` and right is `sin((1 + pan) * pi / 4)`. The squares add up
  to 1, so a voice in the middle has 0.7071 in each channel. To turn a pan controller into it, use
  `(value - 64) / 63` and at least -1.
- **`peak_dbfs`:** one gain for both channels moves the largest sample to this level, up or down, after
  the loop is closed. Silence stays silence. With null, the sum can exceed 1, so `int16` needs a number.
- **Random numbers** of a note come from `seed`, the `track` of its part, and its own channel, tick and
  pitch. Then changing one note leaves the others as they were.

`validate` prints `samples`, `duration_s`, `notes_played` and `notes_left_out`, from
`check_arrangement`. It refuses a part whose track does not exist, a note without a drum in the kit, and
a note, drum tone or cutoff at or above half the sample rate.

## What a consumer must still check

A valid record is a consistent request. It does not show that a sound was made or how it sounds.
Validation does not limit the work either: an hour at 192000 Hz with 50000 total events is valid,
and in stereo `float32` its 5529600000 data bytes exceed the classic RIFF/WAVE size limit (while
stereo `int16` at 2764800000 data bytes fits), so each consumer has to set its own limits. Settings
without a field, such as the noise in a snare, the method against aliases or the oversampling of the
filter, are choices of the consumer, which should report them.
