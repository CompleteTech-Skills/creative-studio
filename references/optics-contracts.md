# Optics contracts

Two strict, versioned records describe optical glass and the lenses, stops and prisms made of it.
This foundation validates them and gives the index of a glass, the shape of a surface and the
paraxial focus. It traces no ray, builds no lens and draws nothing. Camera lenses of
[Camera3D](camera3d-optics.md) and lens effects on finished pictures are something else.

```sh
python scripts/optics.py capabilities
python scripts/optics.py validate --file examples/optics/achromatic-doublet.json
python scripts/optics.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, conventions and limits
below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy. It checks one record, the glass catalog that
it links to, and the size and SHA-256 of every file that either declares. Paths, also those in the
catalog, start from `--root`, which defaults to the folder of `--file`. Links are refused. Failures
print a JSON error to stderr and exit with status 2. An error names the place in the record, and
`/glass_catalog#/glasses/0/n_d` is a place in the linked catalog. It never repeats a rejected text,
an unknown field name or a local path.

## Records

Definitions live in `scripts/optics_contracts.py`. `python scripts/generate_schemas.py` writes the
matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example in `examples/optics/` |
| --- | --- | --- |
| `optical-glass-catalog` | How the index of each glass depends on the wavelength | `standard-glasses.json` |
| `optical-prescription-spec` | Surfaces in order, spectral lines and field angles | The other four |

- Every field is required except `extensions`, a list of namespaced payload files as in the Model3D
  records. A part that does not apply is null. Payloads are only compared with their size and hash.
- Lengths are in meters (`_m`), wavelengths in nanometers (`_nm`) and angles in degrees (`_deg`). The
  coefficients `c_um2` are in square micrometers, as every glass catalog prints them.
- `conventions` repeats the choices of this guide. A record with a different block is refused.

Version 1 can grow by optional fields and by further names in a list of choices. It can also accept
values that it refuses today, such as a higher limit. An optional field may replace a line of
`conventions` for the records that have it, and its absence means "not stated". In every case, a
record that is valid today stays valid and keeps its meaning. Anything else needs a new
`schema_version`.

## `optical-glass-catalog`

| Field of a glass | Meaning |
| --- | --- |
| `id` | Name that a prescription uses, up to 64 letters, digits, `_`, `.`, `+` and `-`. Two names cannot differ only in case |
| `dispersion` | `formula` is `sellmeier_3`, with three numbers in `b` and three in `c_um2` |
| `wavelength_min_nm`, `wavelength_max_nm` | Where the formula holds. The range must include the lines C and F |
| `temperature_c` | Temperature of the glass and the air around it |
| `n_d`, `v_d` | Index at the d line and Abbe number |
| `source` | Where the numbers come from, as text for a person |

```text
n^2 - 1 = b1 * L^2 / (L^2 - c1) + b2 * L^2 / (L^2 - c2) + b3 * L^2 / (L^2 - c3)
L = wavelength in micrometers = wavelength_nm / 1000
v_d = (n_d - 1) / (n_F - n_C)
```

- **The formula decides.** `n_d` and `v_d` repeat what it gives, within 0.0001 and 0.1, so that a
  wrong digit or unit is found. Some papers print the square roots of `c`. Square them first.
- **The index is relative to air**, not to vacuum. Glass catalogs measure it that way, so the medium
  `air` has the index 1 exactly, at every wavelength. An index relative to vacuum is about 1.0003
  times greater.
  SCHOTT [states this reference](https://media.schott.com/api/public/content/aaa572afd854434fb7b3faa4bc46103f).
  The database names none for the other four standard materials, and they are taken as measured in air.
- **Wavelengths are those in air.** So d is 587.5618, and not its 587.725 in vacuum. Mixing them up
  changes the index of N-SF11 by 0.00003.
- A term that is not used has 0 in `b` and in `c_um2`. A small negative `c` occurs in real catalogs
  and is allowed. A range in which a term becomes infinite is refused, and so is an index that is not
  above 1 or that exceeds 5.
- `air` and `vacuum` are reserved names, whatever their case.

`refractive_index(glass, wavelength_nm)` returns the index and refuses a wavelength outside the
range. `abbe_number(glass)` returns `v_d` from the formula.

### Standard glasses

`standard_catalog()` returns the catalog below, and the example file holds the same numbers. In
version 1 these eight never change. More can be added, and a better value gets a new name.

| `id` | `n_d` | `v_d` | Range in nm | Source |
| --- | --- | --- | --- | --- |
| `N-BK7` | 1.51680 | 64.17 | 300 to 2500 | SCHOTT catalog of 2017-01-20 |
| `N-SF11` | 1.78472 | 25.68 | 370 to 2500 | SCHOTT catalog of 2017-01-20 |
| `F2` | 1.62004 | 36.37 | 320 to 2500 | SCHOTT catalog of 2017-01-20 |
| `crown_K5` | 1.52249 | 59.48 | 310 to 2500 | SCHOTT catalog of 2017-01-20, glass N-K5 |
| `fused_silica` | 1.45846 | 67.82 | 210 to 3710 | [Malitson 1965](https://doi.org/10.1364/JOSA.55.001205) |
| `sapphire` | 1.76817 | 72.31 | 200 to 5000 | Malitson and Dodge 1972, equation in Dodge 1986 |
| `pmma` | 1.49254 | 58.75 | 420 to 1620 | Fit to [Beadie and others 2015](https://doi.org/10.1364/AO.54.00F139) |
| `polycarbonate` | 1.58476 | 27.86 | 437 to 1052 | Fit to [Sultanova and others 2009](https://przyrbwn.icm.edu.pl/APP/ABSTR/116/a116-4-42.html) |

All coefficients were taken from the
[refractiveindex.info database](https://doi.org/10.1038/s41597-023-02898-2), which is in the public
domain under CC0 1.0. All are for 20 degrees Celsius.

- **`sapphire`** splits light into two rays with different indices. These numbers are for the
  ordinary ray only. They suit light that runs nearly along the optic axis of the crystal.
- **`pmma`**: the paper gives a polynomial, not a Sellmeier equation. The two terms here were fitted
  to that polynomial for this catalog. They differ from it by less than 0.0001 over the whole range,
  and the paper states an accuracy of 0.0002.
- **`polycarbonate`** is the least certain. The measurements have an accuracy of 0.001. The fit
  stays within about that, but its `v_d` is 27.86, and the paper gives 29.1.
- Plastics differ between makers by more than glasses do. Real glass differs from its catalog in the
  fourth decimal. Use the numbers of the melt for a real design.

## `optical-prescription-spec`

| Field | Meaning |
| --- | --- |
| `glass_catalog` | Path, SHA-256 and size of the catalog, or null for the standard glasses |
| `spectral_lines` | `id` and `wavelength_nm` of each line to trace |
| `primary_line` | The `id` of the line that decides where the focus is |
| `field_angles_deg` | Directions from which light arrives, -89 to 89 |
| `surfaces` | One entry for each surface, in the order in which the light meets them |

The names `C` (656.2725 nm), `d` (587.5618), `F` (486.1327), `e` (546.074) and `g` (435.8343) stand for
these lines, so a value more than 0.05 nm away is refused. Rounded values such as 656.3 pass, but a
tracer uses the number in the record, so write all digits. Other names are free. Every wavelength
must lie in the range of every glass in use.

### Axes and light

- Axes are right-handed with +Y up and +Z forward, as everywhere in this repository. Seen along the
  light, +X points to the left.
- Light travels toward **+Z**. It comes from infinity, through air. The vertex of the first surface is
  the origin, and all vertices lie on the Z axis.
- Light with the field angle `a` travels along `(0, sin(a), cos(a))`. So a positive angle means that it
  goes upward, and a lens with a focal length of 0.1 puts its image at y = +0.1 * tan(a).

### Surfaces

| Field | Meaning |
| --- | --- |
| `type` | `sphere`, `conic_asphere` or `flat_stop` |
| `radius_m` | Radius of curvature at the vertex, or the text `"inf"` for a flat surface |
| `asphere` | `conic_constant` and `aspheric_coefficients` of a `conic_asphere`, otherwise null |
| `tilt_x_deg` | Turn of a flat `sphere` surface, -80 to 80. 0 for every other surface |
| `clear_radius_m` | Half the diameter that lets light through. Light farther from the axis is blocked |
| `thickness_m` | Distance along +Z from this vertex to the next one |
| `medium_after` | What the light enters here: `air` or the `id` of a glass |

- **Radius:** positive when the center of curvature lies toward +Z. A lens that bulges on both sides
  has a positive radius first and a negative one second.
- **Flat lens face:** a `sphere` with the radius `"inf"`.
- **Inside and outside:** the glass of an element lies between a surface with a glass in
  `medium_after` and the next surface. Two glasses in a row are cemented. Every surface must change
  the medium, because otherwise it bends nothing.
- **Stop:** at most one `flat_stop`. It bends no light, and the medium stays the same. Without one, the
  first surface is the stop. The light of each field fills the stop, and the ray through its center
  is the chief ray. A stop on a lens face has a `thickness_m` of 0.
- **Thickness:** above 0 in glass, 0 or more in air. After the last surface it is the distance to the
  image plane. There, null puts the image plane at the paraxial focus of `primary_line`, and a
  prescription without a focus behind the last surface is refused.

### Shape

The height of a surface along +Z above its vertex, at the distance `r` from the axis, is

```text
z(r) = r^2 / R / (1 + sqrt(1 - (1 + k) * r^2 / R^2)) + a4 * r^4 + a6 * r^6 + a8 * r^8 + ...
```

with `R = radius_m` and `k = conic_constant`: 0 for a sphere, -1 for a parabola, below -1 for a hyperbola.
`aspheric_coefficients` lists up to eight numbers and starts with `a4`. They belong to `r` in meters.
Multiply a coefficient for millimeters by 1000 to the power of p - 1: by 1e9 for `a4` and by 1e15
for `a6`.

`sag_m(surface, r)` returns z, and `slope(surface, r)` returns dz/dr. The normal of the record is
`(-dz/dx, -dz/dy, 1)`, scaled to length 1. It always points along the light, so it points into the
glass at a front face and out of it at a back face.

**This formula is the surface.** A mesh of flat triangles is a picture of it. In a trial with a
plano-convex lens of N-BK7 (focal length 100 mm, clear radius 12.5 mm), rays bent with the normals
of the flat triangles had their best focus 1.3 mm too short with 12 rings and 32 segments, 0.23 mm
with 24 and 64, and 0.06 mm with 64 and 128. The spot was 4 to 17 times wider. Normals that were
taken from the formula at the corners and interpolated stayed within 0.01 mm. So trace the formula,
and give a mesh the normals of the formula. An STL file cannot hold them.

### Prisms

`tilt_x_deg` turns a flat face about the X axis through its vertex, right-handed: with a positive angle
its upper side leans toward +Z. The next vertex stays on the Z axis. A prism with an angle of 60
degrees and its edge at the top has faces at 30 and -30, as in `dispersing-prism.json`. Light with the
field angle `a` meets its first face at an angle of `a + 30` degrees.

N-SF11 shows total internal reflection in such a prism. The light reaches the second face too
flat when it meets the first one at less than

| Line | C | d | F |
| --- | --- | --- | --- |
| Smallest angle at the first face that lets it through | 50.45 | 51.28 | 53.41 |

So at 50 degrees all three lines are reflected, and at 58 degrees all three pass. The two field angles
of the example are these two cases. A reflected ray ends there. Its further way through the prism has
no field.

A prescription with a tilted surface has no focal length, so its last `thickness_m` cannot be null.
Lens builders that turn a profile around the axis have to refuse a tilt.

### What is refused

- A clear radius that reaches the edge of the sphere or conic. For a sphere that is its radius, for a
  conic with `k` above -1 it is the radius divided by the square root of `1 + k`.
- Two surfaces that cross inside the smaller of their two clear radii, and a last surface that crosses
  the image plane. They are compared at 257 heights, so a very narrow bump can be missed.
- Glass thicker than 1 m, a clear radius above 1 m, and a surface deeper than 1 m. That catches most
  lenses typed in millimeters. A tiny one can pass: with a radius of 0.9, a clear radius of 0.4 and a
  thickness of 0.5, it is a valid lens of almost a meter. `validate` prints
  `paraxial_back_focal_length_m`, which shows such a mistake at a glance.

`back_focal_length_m(prescription, catalog, wavelength_nm)` returns that distance: from the last
vertex to the focus of light close to the axis, positive toward +Z, or None when the light stays
parallel.

## Use in code

`optics.load(path, root)` returns a checked prescription together with its glass catalog, whether it is
linked or the standard one. `validate_contract` alone sees only one record. When a prescription names
its own catalog, call `check_prescription(prescription, catalog)` too, because the names, ranges and
focus depend on it.

## The examples

| File | What it is |
| --- | --- |
| `plano-convex-singlet.json` | N-BK7, focal length 100 mm, a stop 10 mm in front |
| `achromatic-doublet.json` | N-BK7 and N-SF11, cemented, focal length 99.7 mm, with a linked catalog |
| `aspheric-singlet.json` | A flat and a hyperbolic face, which bring all d light along the axis to one point |
| `dispersing-prism.json` | N-SF11, 60 degrees, one field that is reflected and one that passes |

The focus of the singlet for C lies 1.53 mm behind that for F. For the doublet it is 0.01 mm.

## What a consumer must still check

A valid record is a consistent description. It does not show that light reaches the image, that a lens
is thick enough at its rim to be made, or that a picture is sharp. The record has no field for the rim
outside the clear radius, chamfers, mounts, coatings, absorption in the glass, mirrors, decentered
surfaces or objects close to the lens.
