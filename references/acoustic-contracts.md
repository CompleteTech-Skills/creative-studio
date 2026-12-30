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
linked record, start from `--root`, which defaults to the folder of `--file`. Across the whole
chain, identical file declarations count once toward the 1 GiB limit. Declarations with paths
that differ only in case, or different sizes or digests for one path, are refused. A file name
cannot also name a directory, even with different capitalization. The validator reads the
bounded record links and checks the total before hashing the other payloads. Failures print a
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
- Write integer fields such as `sample_rate` without a decimal point or exponent.
  Equivalent decimal spellings are allowed for the fixed band frequencies and speed of sound.
- Field names end in their unit: `_m` meters, `_s` seconds, `_hz` hertz, `_deg` degrees, `_db` decibels,
  `_dbfs` decibels relative to full scale. `sample_rate` is in hertz.
- Lists with six numbers belong to the octave bands 125, 250, 500, 1000, 2000 and 4000 Hz, in
  this order. Below 125 Hz and above 4000 Hz, use the number of the nearest band.

Version 1 can accept more records, for example by adding optional fields or raising a limit.
Existing valid records must stay valid with the same meaning. The absence of a new optional
field means "not stated". Incompatible changes need a new `schema_version`.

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
| `heavy_drapery` | 0.14 | 0.35 | 0.55 | 0.72 | 0.7 | 0.65 | Molleton curtain, 18 oz per square yard |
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

Room coordinates are right-handed, in meters, with +Y up and +Z forward. `min_corner_m` is
the inner corner with the smallest room x, y and z. `size_m` is the distance between opposite
inner faces along room x, y and z, each 0.1 to 200 m, with at least one side at most 60 m
(so centimeter typos such as 120 × 150 × 200 are refused). So `y_min` is the floor, `y_max` the
ceiling, and `x_min` the wall at the smallest room x.

Walls are named by coordinate because left and right depend on who looks. For a listener who faces
+Z with +Y up, `x_max` is on the left. In general the listener's right is `forward x up`.

- A `shoebox` is entered by hand and has `scene` null.
- A `scene3d_enclosure` uses six inner faces of the named Scene3D nodes as the acoustic reflection
  planes. For example, a 5 × 5 × 3 m Scene3D room with 0.2 m walls centered on the nominal side
  edges and floor and ceiling slabs outside the room has `size_m` `[4.8, 3, 4.8]`. The validator
  checks the scene file's size and digest. The author measures the inner faces from the scene.
- `scene.turn_deg` is the room-to-Scene3D yaw from -180 to 180 degrees about +Y, with positive
  angles turning +Z toward +X. Use 0 for aligned axes. The pivot is `min_corner_m`, whose
  coordinates are the same in both frames. For a room position `p`, its Scene3D position is
  `pivot + R_y(turn_deg) * (p - pivot)`. For a room direction `v`, its Scene3D direction is
  `R_y(turn_deg) * v`. Here `R_y(a)` maps `(x, y, z)` to
  `(cos(a) * x + sin(a) * z, y, -sin(a) * x + cos(a) * z)`.

Store source and listener positions and listener directions in room coordinates. The inverse
transform uses `-turn_deg`. `room_coordinates(geometry, scene_vector, direction=False)` applies
it to a Scene3D position. Pass `direction=True` for a direction. Both geometries use room axes
for their reflection planes. Other shapes, furniture, openings and multiple materials on one wall
have no field. For a wall with multiple materials, add a combined material: in each band, average
`absorption` by area, and weight `scattering` by returning energy `area * (1 - absorption)` (the
sum of `area * (1 - absorption) * scattering` divided by the sum of `area * (1 - absorption)`, or
`0` when nothing returns).

The source and the listener must be at least 0.01 m from every wall and from each other.
The length of each of `forward` and `up` must be within 0.000001 of 1, and the absolute value
of their dot product must be at most 0.000001. These limits and all clearances use the decimal
values written in the record, including both endpoints. To follow a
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
| `wav_ref` | The finished WAV file, or null. Its byte count must cover all frames plus at least 44 header bytes |
| `applied_gain_db` | What was added to the true pressure to reach `peak_dbfs`, or null without a file |

- **Time:** sample 0 is the moment of emission. Every direct arrival defined by the output mode
  must fit. Round each arrival to the nearest sample index with halves up. For arrivals at
  the listener center, use the decimal coordinates as written in JSON. A distance of
  0.50378125 m at 16000 Hz gives 23.5 samples, so index 24 must fit. The frame count
  rounds `duration_s * sample_rate` to the nearest integer with halves up, using the decimal
  duration as written in JSON. The last sample index is one less than the frame count.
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

Directions point to where the sound comes from. Let `p` be the free-field path pressure at the
listener center before channel gains, and `d` the path distance to that center.

- **Mono and ambisonics** arrive at `d / 343`. Ambisonic axes turn with the listener. X is
  `forward`, Y is the listener's left and Z is `up`. W carries `p`, as in `pressure_mono`. A sound
  from unit direction `v` adds `p * dot(v, axis)` to X, Y and Z.
- **Stereo VBAP** arrives at `d / 343` in each active channel. Solve for nonnegative left and
  right gains using the two speaker vectors and the horizontal direction. Normalize the gains
  so their squares sum to 1, then multiply each by `p`. Centered sound has `p / sqrt(2)` in each
  channel. Outside the speaker span, use the nearest speaker. For equally near speakers or
  a direction with no horizontal component, use equal gains.
- **Binaural** puts the ears at ±0.0875 m on the normalized listener right axis. The source must
  be at least 0.0975 m from the center, giving it 0.01 m clearance from the head. For each ear,
  let `r` be the head radius and `theta` the angle in radians between the center-to-ear vector
  and the arrival direction. With `alpha = acos(r / d)`, the path to that ear is
  `sqrt(d² + r² - 2*d*r*cos(theta))` for `theta <= alpha`, or
  `sqrt(d² - r²) + r*(theta - alpha)` around the head otherwise. Divide by 343 for the ear delay.
  Both direct ear arrivals must fit. Each ear's HRTF is a pressure transfer relative to `p`
  at the free-field center, including any distance or head shadow gain. A unity transfer gives
  `p` in that ear. Use the specified ear delay for onset and exclude it from the filter so that
  it is applied only once.

## What a consumer must still check

A valid record is a consistent request. It does not show that a WAV file can be read, that its
rate, channels, length and level fit the record, or that its decay matches the prediction.
Validation does not limit the work either: 60 seconds at 192000 Hz with 50000 rays is valid, so
each consumer has to set its own limits. Consumers should report choices such as the HRTF,
band filter shapes and the point at which the late tail begins.
