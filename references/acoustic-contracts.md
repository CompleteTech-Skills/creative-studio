# Room acoustics contracts

Three strict, versioned records describe what surfaces do to sound, a room with one source and
one listener, and the impulse response that this room gives. This foundation only validates
them and predicts how long the sound lasts. It traces no reflection, writes no WAV file and
adds reverb to nothing. [Silent video](silent-video.md) uses none of this and still refuses
every audio stream.

```sh
python scripts/acoustic.py capabilities
python scripts/acoustic.py validate --file examples/acoustic/voice-booth.json
python scripts/acoustic.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, conventions and
limits below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record, the
size and SHA-256 of every file it declares, and the records it links to. Paths, also those in a
linked record, start from `--root`, which defaults to the folder of `--file`. Failures print a
JSON error to stderr and exit with status 2. An error names the place in the record, and
`/room#/surfaces/x_min` is a place in the linked room. It never repeats a rejected text, an
unknown field name or a local path.

## Records

Definitions live in `scripts/acoustic_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example in `examples/acoustic/` |
| --- | --- | --- |
| `acoustic-material-table` | Absorption and scattering of materials | `standard-materials.json` |
| `acoustic-room-spec` | A box, its materials, a source, a listener and the work to do | `voice-booth.json` |
| `room-impulse-spec` | Rate, length, channels, level and expected decay of one response | `voice-booth-foa.json` |

- A response names its room, and a room names its material table, each by path, size and
  SHA-256. So a response always says exactly what it was made from.
- Every field is required except `extensions`, a list of namespaced payload files as in the
  Model3D records. A part that does not apply is null.
- `conventions` is a fixed block that repeats the units and axes below.
- Whole numbers must be written without a decimal point.
- Field names end in their unit: `_m` meters, `_s` seconds, `_hz` hertz, `_db` decibels,
  `_dbfs` decibels relative to full scale. `sample_rate` is in hertz.
- Lists with six numbers belong to the octave bands 125, 250, 500, 1000, 2000 and 4000 Hz, in
  this order. Below 125 Hz and above 4000 Hz, use the number of the nearest band.

Version 1 can grow only by optional fields, so that existing records stay valid. The absence
of such a field means "not stated", not zero or a default. Anything else needs a new
`schema_version`.

## `acoustic-material-table`

| Field of a material | Meaning |
| --- | --- |
| `id` | Name that a room uses |
| `absorption` | Share of the arriving energy that does not come back into the room, 0 to 1 |
| `scattering` | Share of the energy that does come back that leaves the mirror direction, 0 to 1 |
| `source` | Where the numbers come from, as text for a person |

Of the arriving energy, `(1 - absorption) * (1 - scattering)` goes on in the mirror direction
and `(1 - absorption) * scattering` spreads over all other directions. Both numbers are averages
over all directions of arrival. For pressure, take the square root.

`standard_materials()` returns the table below, and the example file holds the same numbers.

| Material | 125 | 250 | 500 | 1000 | 2000 | 4000 | What it is |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `concrete` | 0.01 | 0.01 | 0.015 | 0.02 | 0.02 | 0.02 | Concrete or tile floor |
| `hardwood` | 0.04 | 0.04 | 0.07 | 0.06 | 0.06 | 0.07 | Parquet glued to concrete |
| `glass` | 0.18 | 0.06 | 0.04 | 0.03 | 0.02 | 0.02 | Large pane of 6 mm plate glass |
| `carpet` | 0.02 | 0.06 | 0.14 | 0.37 | 0.6 | 0.65 | Heavy carpet on concrete |
| `acoustic_foam` | 0.11 | 0.3 | 0.91 | 1 | 0.99 | 1 | Wedge foam of 51 mm |
| `heavy_drapery` | 0.14 | 0.35 | 0.55 | 0.72 | 0.7 | 0.65 | Velour of 610 g per square meter, draped to half its area |
| `plaster` | 0.013 | 0.015 | 0.02 | 0.03 | 0.04 | 0.05 | Smooth plaster on tile or brick |

- **Absorption** of the foam is the [published ASTM C423 test](https://auralex.com/performance-data/)
  of one product. That test gave 1.05 at 1000 Hz, because the edges of a sample absorb too. A
  share cannot exceed 1, so the table has 1. The other rows are common handbook values, as in
  [this collection](https://sengpielaudio.com/calculator-RT60Coeff.htm). A real surface can
  differ a lot, above all at 125 Hz, where the way it is mounted decides.
- **Scattering** is an estimate for every row, not a measurement. The flat surfaces follow the
  0.02 to 0.05 that [room acoustics software suggests](https://odeon.dk/pdf/A15-ApplAc_2006_Zeng_Lynge_Rindel.pdf)
  for smooth surfaces at middle frequencies. Carpet, foam and drapery rise with frequency, because
  their relief is small compared with a long wave.
- Use measured numbers for a real room, and say in `source` where they come from.

## `acoustic-room-spec`

| Field | Meaning |
| --- | --- |
| `geometry` | The box, see below |
| `material_table` | The table with the materials |
| `surfaces` | A material for each of `x_min`, `x_max`, `y_min`, `y_max`, `z_min` and `z_max` |
| `air` | `temperature_c`, `relative_humidity_percent` and `pressure_kpa`, or null for air without loss |
| `source.position_m` | A point that radiates equally in all directions |
| `listener` | `position_m`, `forward` and `up` |
| `reflection_order` | 1 to 5: the most mirror reflections of one path from the image sources |
| `ray_count` | 0 to 50000 random rays for the late tail. With 0 there is no tail |
| `seed` | 0 to 4294967295. The same room always gives the same response |

### Box and directions

Coordinates are those of Scene3D: right-handed, in meters, with +Y up and +Z forward.
`min_corner_m` is the corner with the smallest x, y and z, and `size_m` the inner width, height
and depth along x, y and z, each 0.1 to 200 m. So `y_min` is the floor, `y_max` the ceiling, and
`x_min` the wall at the smallest x.

Walls are named by coordinate because left and right depend on who looks. For a listener who faces
+Z with +Y up, `x_max` is on the left. In general the listener's right is `forward x up`.

- A `shoebox` is entered by hand and has `scene` null.
- A `scene3d_enclosure` is the bounding box of parts of a Scene3D scene, in the world coordinates
  of that scene. `scene` names the scene file and the nodes that enclose the room. Validation
  checks the bytes of the file, but it does not read the scene.

Both are boxes with walls along the axes. For a room that is turned about the vertical, turn the
room, the source and the listener together until the walls line up. That changes nothing that the
listener hears. Other shapes, furniture, openings and two materials on one wall have no field.
For a wall of two materials, add a material to the table that averages them by area.

The source and the listener must be at least 0.01 m from every wall and from each other.
`forward` and `up` have length 1 and are at a right angle, both within 0.000001. To follow a
Camera3D camera, use its local -Z axis as `forward` and its local +Y axis as `up`, in the
coordinates of the room.

### What the numbers mean for a path

- The speed of sound is always 343 m/s. `air` only changes the loss.
- A path of `d` meters arrives `d / 343` seconds after the emission.
- Its pressure is `1 / d` of the pressure 1 m from the source, times
  `sqrt((1 - absorption) * (1 - scattering))` for every wall that mirrors it, times
  `10 ^ (-a * d / 20)` for the air. A wall never turns the sign of the pressure.
- `a` is `air_attenuation_db_per_m(air)`: the loss of ISO 9613-1 in decibels per meter at the
  center of each band.
- The late tail holds everything else: scattered energy and paths with more mirror reflections
  than `reflection_order`. A mirrored path up to that order must not appear in both.

### Predicted decay

`predicted_rt60(room, table)` returns the time in which the sound falls by 60 dB, for each band.
`validate` prints it for a room.

```text
S = area of all six surfaces, V = volume, A = sum of area * absorption
m = a * ln(10) / 10
Sabine: 24 * ln(10) / 343 * V / (A + 4 * m * V)
Eyring: 24 * ln(10) / 343 * V / (-S * ln(1 - A / S) + 4 * m * V)
```

Both assume that the sound fills the room evenly. Eyring never exceeds Sabine, and it is 0 when
every surface absorbs everything. A real room can lie outside the two: absorption on only two
walls, or a very flat room, makes the sound last longer than both.

A room in which almost nothing absorbs, so that Sabine exceeds 1000 s in a band, is refused.

## `room-impulse-spec`

The record is a request while `wav_ref` is null, and a receipt once it names the finished file.

| Field | Meaning |
| --- | --- |
| `room` | The room that this response belongs to |
| `sample_rate` | One of the rates that `capabilities` lists, 16000 to 192000 |
| `duration_s` | Length from the moment of emission, 0.001 to 60 |
| `output_mode`, `channels` | See below |
| `sample_format` | `int16` or `float32` |
| `peak_dbfs` | Level of the largest sample of all channels, -60 to 0, or null for the true pressure |
| `predicted_rt60` | `sabine_s` and `eyring_s` of the room, within 1 % or 0.001 s |
| `wav_ref` | The finished WAV file, or null |
| `applied_gain_db` | What was added to the true pressure to reach `peak_dbfs`, or null without a file |

- **Time:** sample 0 is the moment of emission. So the delay of the direct sound is part of the
  response, and it must arrive before the end. The length holds the whole number of samples
  nearest to `duration_s * sample_rate`, and a half rounds up.
- **Length:** nothing checks that the tail fits. The longest predicted time is a good length, and
  half of it is not enough to measure a decay of 30 dB, which has to start 5 dB down and stay
  above the noise.
- **Rate:** 8000 and 11025 Hz are missing, because the 4000 Hz band ends at 5657 Hz.
- **Level:** a sample of 1.0 is the pressure 1 m from the source in the open, and 0 dBFS. In
  `int16` it is stored as 32767. One gain applies to all channels. Subtract `applied_gain_db` to
  compare two responses, for example how a sound fades with distance. The true pressure can exceed
  1 near the source, so `int16` needs `peak_dbfs`.
- **Prediction:** it is what the room should do, not what the file does.

| `output_mode` | Channels in file order | Layout |
| --- | --- | --- |
| `pressure_mono` | pressure | A microphone that hears all directions alike |
| `stereo_vbap` | left, right | Speakers 30 degrees to the left and right of `forward` |
| `binaural_hrtf` | left, right | Headphones; the head has a radius of 0.0875 m |
| `ambisonics_foa` | W, Y, Z, X | First order, ACN order, SN3D |

Directions point to where the sound comes from. Ambisonic axes turn with the listener: X is
`forward`, Y is the listener's left and Z is `up`. W is the same as `pressure_mono`. A sound with
pressure `p` from the unit direction `v` adds `p * dot(v, axis)` to X, Y and Z.

## What a consumer must still check

A valid record is a consistent request. It does not show that a WAV file can be read, that its
rate, channels, length and level fit the record, or that its decay matches the prediction.
Validation does not limit the work either: 60 seconds at 192000 Hz with 50000 rays is valid, so
each consumer has to set its own limits. Settings without a field, such as the shadow of the head,
sounds beyond the two speakers, the shape of the band filters and the moment at which the tail
begins, are choices of the consumer, which should report them.
