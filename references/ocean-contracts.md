# Ocean wave and floating body contracts

Two strict, versioned records describe a repeating water surface and a rigid body that floats on it.
This foundation validates the records and defines what they mean in numbers. It builds no water mesh,
opens no hull and moves no body.

```sh
python scripts/ocean.py capabilities
python scripts/ocean.py validate --file examples/ocean/sea.json
python scripts/ocean.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, conventions and limits
below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy. It checks one record, then the size and
SHA-256 of every file the record declares. Paths start from `--root`, which defaults to the record's
folder. Links are refused. For waves, it also reports the height and the lengths of the sea, and for a
body the volume of water that it displaces. Failures print a JSON error to stderr and exit with status
2. An error names the place in the record. It never repeats a rejected text, an unknown field name or a
local path.

A hull file is only compared with its size and hash (`hull_opened: false`). Its shape, its unit and its
corners are not checked against the record. A payload that is itself a record is hashed too, but its
own files are not followed (`payload_records_followed: false`).

## Records

Definitions live in `scripts/ocean_contracts.py`. `python scripts/generate_schemas.py` writes the
matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Examples in `examples/ocean/` |
| --- | --- | --- |
| `ocean-wave-spec` | Tile, loop, wind and choice of waves | `swell.json` (Gerstner), `sea.json` (JONSWAP) |
| `buoyancy-body-spec` | Hull, water, mass, center of mass and resistance | `raft.json` with `raft.obj` |

- Every field is required except `extensions`, a list of namespaced payload files as in the Model3D
  records. A field that a solver does not use is null. A missing field is an error, never a default.
- Whole numbers must be written without a decimal point.
- Field names end in their unit: `_m`, `_m2`, `_m5`, `_s`, `_per_s`, `_kg`, `_rad`. Angles are radians.
- `conventions` repeats the choices of this guide. A record with a different block is refused.

Version 1 can grow by optional fields and by further names in a list of choices. It can also accept
values that it refuses today, such as a higher limit. An optional field may replace a line of
`conventions` for the records that have it, and its absence means what this guide says today. In every
case, a record that is valid today stays valid and keeps its meaning. Anything else needs a new
`schema_version`.

## Axes, directions and signs

- **Axes:** +Y is up, +Z is forward, right-handed. The bow of a hull points to +Z. Someone on board who
  looks at the bow has +X on the left, which is port.
- **Level:** y = 0 is calm water.
- **Azimuth:** 0 is +Z, pi/2 is +X: `direction = (sin(azimuth), 0, cos(azimuth))`, a right-handed turn
  about +Y. It says where wind and waves **go**. A weather report names where wind comes from, the
  opposite.
- **Gravity:** the acceleration along +Y, so it is negative. Standard gravity is
  -9.80665 m/s2 (General Conference on Weights and Measures, 1901). Physics worlds in this repository use
  -9.81 by default. `check_pair` refuses waves and a body with different gravity.
- **Turns** are right-handed. A positive turn about +X lowers the bow, about +Y turns the bow to port,
  and about +Z lifts the port side.

## The water surface

Every solver gives a list of waves, and the surface is their sum. Water that rests at `(x0, 0, z0)` is
at this place at the time `t`:

```text
theta = kx * x0 + kz * z0 - omega * t + phase
x = x0 - q * sum(kx / k * a * sin(theta))
y =          sum(a * cos(theta))
z = z0 - q * sum(kz / k * a * sin(theta))
```

This is the sum of trochoids in equations 29 and 30 of
[Tessendorf, Simulating Ocean Water](https://jtessen.people.clemson.edu/reports/papers_files/coursenotes2004.pdf),
with his factor for choppy waves, here `q`. A wave runs toward its wave vector `(kx, kz)`, and `theta = 0`
is its crest. The water in a crest moves the way the wave goes. `q` is 1 for `gerstner_trochoid` and
`choppiness` for the other two solvers.

- **Tile:** `kx = 2 pi nx / domain_extent_m` and the same for z, with whole numbers `nx` and `nz`. So the
  tile repeats without a seam along X and Z. Its sample `i` rests at
  `i * domain_extent_m / grid_resolution`, and sample `grid_resolution` equals sample 0.
- **Loop:** deep water has `omega^2 = g k`. To repeat after `loop_period_s`, each `omega` is rounded to a
  whole number of cycles per loop, at least 1, and a half rounds up. Tessendorf always rounds down, which
  can double the error and stops the longest waves. The rounding changes the speed of a wave by at most
  half a cycle per loop, so a loop of several main periods looks better than one.
- **Shortest wave:** waves with `nx^2 + nz^2 <= (domain_extent_m / min_wavelength_m)^2` are used, all
  others are left out.
- **Phase:** `2 pi` times a number from `random.Random(seed).random()`. The numbers go to the pairs
  `(nx, nz)` in square rings from the inside out, by `max(|nx|, |nz|)`, and in each ring by `nx` and then
  `nz`, both ascending: (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1), (-2, -2) and
  so on. A pair that is left out uses up its number too. So with an FFT solver, a smaller
  `min_wavelength_m` adds short waves and keeps the others.

`wave_components(spec)` returns the waves as `(nx, nz, cycles, amplitude_m, phase_rad)`, and
`surface_point` evaluates the formula at one point. Both are the reference for faster code.

For an FFT, put `C = a * exp(i * (phase - omega * t))` at the place of `(nx, nz)`. Then `y` is the real part
of the inverse transform without its factor `1 / N^2`, and the shift along x is that of `i * q * kx / k * C`.

**Folding.** The Jacobian of `(x0, z0) -> (x, z)` is `J = Jxx * Jzz - Jxz^2`, with
`Jxx = 1 - q * sum(kx^2 / k * a * cos(theta))`, `Jzz` likewise with `kz^2`, and
`Jxz = -q * sum(kx * kz / k * a * cos(theta))`. It is 1 on calm water, falls at crests, and below 0 the
surface passes through itself. In trials with a `q` of 1, the lowest `J` of a wind sea was between 0.25 and 0.7,
so foam needs a limit above 0.

**Mean level.** Sharp crests and wide troughs lower the mean height over the sea to
`-q / 2 * sum(k * a^2)`. That is 1.8 cm in `swell.json`.

## `ocean-wave-spec`

| Field | Meaning |
| --- | --- |
| `solver` | `gerstner_trochoid`, `phillips_fft` or `jonswap_fft` |
| `grid_resolution` | Samples along each side of the square tile, 8 to 256 |
| `domain_extent_m` | Side of the tile, 0.1 to 10,000 |
| `loop_period_s` | Above 0, up to 3600 |
| `gravity_m_s2` | -50 to -0.1 |
| `wind_speed_m_s` | Speed at 10 m above the water, 0.5 to 50 |
| `wind_azimuth_rad` | Where wind and waves go, -2 pi to 2 pi |
| `directional_spread_rad` | Standard deviation of the directions, 0.2 to 1.4. About 0.5 for a wind sea, 0.2 to 0.3 for swell |
| `min_wavelength_m` | Shorter waves are left out, 0.05 to 1000. Below 0.05 m, surface tension matters |
| `fetch_m` | `jonswap_fft`: length of open water upwind |
| `peak_enhancement` | `jonswap_fft`: gamma, 1 to 7, 3.3 on average |
| `choppiness` | `phillips_fft` and `jonswap_fft`: the factor `q`, 0 to 1. 1 is the motion of real water |
| `wave_count` | `gerstner_trochoid`: number of waves, 1 to 64 |
| `steepness` | `gerstner_trochoid`: sum of `k * a` over all waves, 0 to 0.95 |
| `seed` | 0 to 4,294,967,295 |

### Height of the waves

The variance of the height per area of wave vectors is `P(kx, kz) = F(k) * D(angle)`, and each wave has the
amplitude `a = sqrt(2 * P) * 2 pi / domain_extent_m`. Amplitudes are not random, so every seed gives a
sea of the same height. The significant wave height is `4 * sqrt(sum(a^2) / 2)`.

**`phillips_fft`** is a fully grown sea:

`F(k) = 0.0081 / 2 * exp(-1 / (k * L)^2) / k^4`, with `L = wind_speed^2 / g`

The form is equation 40 of Tessendorf, who leaves its constant open. 0.0081 is the constant of
[Pierson and Moskowitz](https://geo.libretexts.org/Bookshelves/Oceanography/Introduction_to_Physical_Oceanography_(Stewart)/16:_Ocean_Waves/16.4:_Ocean-Wave_Spectra).
It gives a height of `0.18 * wind_speed^2 / g`, while they measured 0.22.

**`jonswap_fft`** is a sea that still grows with its fetch `f` (constants from the same page):

```text
S(omega) = alpha * g^2 / omega^5 * exp(-5/4 * (omega_p / omega)^4) * gamma^r
r        = exp(-(omega - omega_p)^2 / (2 * sigma^2 * omega_p^2)),  sigma = 0.07 up to omega_p, 0.09 above
alpha    = 0.076 * (wind_speed^2 / (f * g))^0.22
omega_p  = 22 * (g^2 / (wind_speed * f))^(1/3)
F(k)     = S(omega) * omega / (2 * k^2),  omega = sqrt(g * k)
```

**Direction**, for all solvers: `D(angle) = N * cos(angle / 2)^(2 s)` with
`s = 2 / directional_spread_rad^2 - 1` and
`N = Gamma(s + 1) / (2 * sqrt(pi) * Gamma(s + 1/2))`, so that `D` adds up to 1 over all directions. The spread is
the circular one of equations 2.6 and 5.9 in
[Ewans 1998](https://data-ww3.ifremer.fr/BIB/Ewans_JPO1998.pdf). It takes the place of Tessendorf's
`|cos(angle)|^2`, which sends half of the waves against the wind.

**`gerstner_trochoid`** takes the `wave_count` steepest waves, by `k * a`, of `phillips_fft` with the same
wind. It scales their amplitudes together until the sum of `k * a` is `steepness`. Where two are equally
steep, in nine digits, the one that comes first in the order of the phases is taken. So the wind decides the
lengths, and `steepness` the height:

- One wave of 8 m with a steepness of 0.3 has `a = 0.3 / k = 0.382 m`, so it is 0.76 m high.
- 0 is calm water, which is the way to write a flat surface.
- `J` is never below `1 - steepness`, so the surface cannot fold. A real wave already breaks at a height of
  about 0.14 of its length (Michell 1893), which is a steepness of 0.44.

`steepness` and `choppiness` are two fields, because they are two things. The first sets the height. The second
leaves the height alone and only moves water sideways.

### What is refused

The main wave has the length `2 pi g / omega_p^2` and the period `2 pi / omega_p`, with `omega_p` from above, or
`0.8^(1/4) * g / wind_speed` for the other two solvers. For a wind of 5 m/s that is 17.9 m and 3.4 s, for
10 m/s 71.6 m and 6.8 s. `validate` reports both. Refused are:

- a tile shorter than the main wave, or than two of them for the FFT solvers. With two, the height is
  within about 10 % of what the wind makes;
- a loop shorter than the main period, because the main waves would run too fast;
- a `min_wavelength_m` above the main wave, or above half of it for the FFT solvers;
- a `min_wavelength_m` below `domain_extent_m / floor((grid_resolution - 1) / 2)`, which the grid cannot hold.
  Waves look smooth from about 8 samples on;
- a fetch outside 0.1 to 17,049 times `wind_speed^2 / g`. For 8 m/s that is 0.7 m to 111 km. Beyond it, JONSWAP
  would have a longer main wave than a fully grown sea. Use `phillips_fft` there;
- more Gerstner waves than fit on the tile.

Because wind, tile, loop and grid have to fit each other, a tile typed in centimeters or a wind in kilometers
per hour is mostly refused too.

### Example

In `sea.json`, the wave with `nx = 2` and `nz = 2` has `k = 0.370240`, a length of 16.97 m and
`omega = 1.90547`. That is 1.21 cycles in 4 s, so it gets 1. With `alpha = 0.0129961` and
`omega_p = 1.85665`, `S = 0.0506241`. The angle to the wind is `pi/4 - 0.6`, so `D = 0.715372`. The amplitude is
0.0928754 m.

## `buoyancy-body-spec`

| Field | Meaning |
| --- | --- |
| `hull.file` | A `.glb` or `.obj` file |
| `hull.min_corner_m`, `hull.max_corner_m` | The box around the mesh, in meters |
| `fluid_density_kg_m3` | 50 to 20,000. About 1025 for seawater, 1000 for fresh water |
| `gravity_m_s2` | -50 to -0.1 |
| `mass_kg` | The whole floating body with its cargo |
| `center_of_mass_m` | Measured from the origin of the mesh, along its axes, and inside the box |
| `inertia_kg_m2` | 3 x 3 tensor about the center of mass, along the axes of the mesh, or null |
| `linear_drag_area_m2`, `angular_drag_m5` | Resistance that grows with the square of the speed, for x, y and z |
| `linear_damping_per_s`, `angular_damping_per_s` | Resistance that grows with the speed, for x, y and z |

**Hull.** All meshes of the file together are the outer surface of one rigid body. Each part is closed, its
triangles run counterclockwise as seen from outside, and parts do not overlap, or their common volume would
count twice. The space inside displaces water, so a boat needs a deck, or an inner surface that makes its wall
a closed shell. A mesh file does not say its unit. That is what the corners are for: whoever opens the mesh has
to compare them, and a hull in millimeters shows up at once.

**Mass.** A body that is as heavy as the water in its box, or heavier, sinks and is refused. So is one that is
lighter than 0.00001 of it, which comes from a wrong unit. A body floats only if its mass is below
`fluid_density_kg_m3` times the volume of the mesh, which `validate` does not know.

**Inertia.** The rows and columns are x, y and z, with the signs of a physics world: the off-diagonal ones are
`-sum(m * x * y)`. Null stands for the inertia of a solid that fills the hull evenly and has this mass, taken
about its own center. A box with the sides `x, y, z` then has `mass / 12 * (y^2 + z^2)` about x.

### Forces

**Buoyancy** (Archimedes) acts at the center of buoyancy, the middle of the submerged volume:

```text
force  = (0, -fluid_density * gravity * submerged_volume, 0)
torque = (center_of_buoyancy - center_of_mass) x force
```

Gravity is negative, so the force points up. Both are in world axes, and the torque is about the center of mass.
`buoyancy` returns them. The weight, `mass * gravity` along +Y, acts at the center of mass. The force stays
vertical on a slope of water, so waves do not push a body along.

For example, `raft.json` at rest displaces 1.5 m3, so the force is 15,077.7 N, its own weight. Turned by +0.1 rad
about +Z, with port up, its center of buoyancy moves to (-0.1213, -0.1311, 0). The torque is
(0, 0, -1829.0) N m, which turns it back.

**Resistance** is in the axes of the hull, for each axis `i`. `v` and `w` are the velocity and the turning speed of
the body relative to the water, and `share` is the submerged volume divided by the volume of the hull:

```text
force_i  = -share * (fluid_density / 2 * linear_drag_area_i * |v_i| * v_i + linear_damping_i * mass * v_i)
torque_i = -share * (fluid_density / 2 * angular_drag_i * |w_i| * w_i + angular_damping_i * (inertia * w)_i)
```

Both act at the center of mass, so moving does not turn the body. `water_resistance` returns them. Linear and
quadratic damping side by side is the usual model of marine craft, as in Fossen, *Handbook of Marine Craft
Hydrodynamics and Motion Control*. Scaling them by the submerged share and by the mass is a choice of this
record.

- **Drag area** is the drag coefficient times the area that meets the water, for the hull completely under
  water. A flat side of 6 m2 with a coefficient of 1 gives 6.
- **Angular drag** of a flat plate of length `b` that turns about its middle line, with its edges at the distance
  `r`, is `coefficient * b * r^4 / 2`.
- **Damping** stands for the waves that a rocking body makes, and it is what brings it to rest. Drag alone fades
  with the speed: dropped from 0.15 m, the raft was still off by 12 % of its draft after 10 s. With 3 per second
  it was within 0.1 % after 8 s, and with 1.5 per second after 15 s.

A moving hull also has to push water aside, which acts like more mass. The record has no field for this. A solver
that adds it has to say how.

### Settling on calm water

The draft of a box is its height times `mass / (fluid_density * volume)`. That does not say which side stays up. A
box of half the density of water is stable only if both horizontal sides are more than 1.225 times its height
(`sqrt(3/2)`). A cube of that density turns over until an edge points down.

## For a floating solver

- **Length of edges.** Split triangles of the hull until no edge is longer than an eighth of the shortest wave, then
  clip them at the water. `min_wavelength_m / 8` is always short enough. `validate` reports `max_hull_edge_m`, an
  eighth of the shortest wave that is really in the surface.
- **Submerged volume without a lid.** With the water height `h(x, z)` above each point and the outward normal `n`,
  the volume is the sum of `(y - h) * n_y` over the area of the hull below the water. The opening adds nothing,
  because `y = h` there, however the water curves. In the same way, `x * (y - h) * n_y`, `(y^2 - h^2) / 2 * n_y` and
  `z * (y - h) * n_y` give the center times the volume. On a tilted raft in a wave of 2.4 m, the volume was within
  0.02 % with edges of an eighth of the wave. A sum of tetrahedra that leaves the opening out missed 10 %.
- **Height at a place.** `surface_point` starts from where the water rests, not from where it is. To get the
  height above `(x, z)`, first find the resting point that moves there.
- **Speed of the water** is the change of `surface_point` with time at a fixed resting point. It fades with depth.

## What a consumer must still check

A valid record is a consistent request. It does not show that a hull is closed, that it matches its corners or
that it floats upright. Waves are those of deep water: they do not slow down, steepen or break near a shore.
