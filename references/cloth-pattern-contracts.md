# Sewing pattern and cloth material contracts

Two strict, versioned records describe a garment before it is draped: the flat pieces and how
they are sewn, and how the cloth behaves. This foundation validates records and provides an offline pre-drape mesher for simple panels.
It does not simulate cloth, collide with a body or draw a texture.

```sh
python scripts/cloth_pattern.py capabilities
python scripts/cloth_pattern.py validate --file examples/cloth-pattern/tunic.json
```

`capabilities` needs only the Python standard library. It lists the records, conventions, limits
and tolerances, and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record, then the
size and SHA-256 of every file in its `extensions`. Those paths start from `--root`, which
defaults to the record's folder. Failures print a JSON error to stderr and exit with status 2. An
error names the place in the document, such as `/panels/0/contour_m/5`, and never repeats a
rejected text, an ID, an unknown field name or a local path.

## Records

Definitions live in `scripts/cloth_pattern_contracts.py`. `python scripts/generate_schemas.py`
writes the matching `profiles/*.schema.json` files, and CI runs it with `--check`. Each field's
meaning is in its schema.

| Kind | Contents | Example |
| --- | --- | --- |
| `sewing-pattern-spec` | Panels with cutouts, darts, grain and starting place, then seams and tacks | `examples/cloth-pattern/tunic.json` |
| `cloth-material-preset` | Weight, stretch, shear, bending, air drag and collision distance | `examples/cloth-pattern/light-cotton.json` |

Every field is required. `cutouts`, `darts`, `seam_pairs` and `tacks` may be empty. Every record may also
carry `extensions`, a list of namespaced payload files as in the Model3D records. `validate`
checks those files but does not interpret them. The files of one record may be 256 MiB each and
1 GiB together.

Version 1 can grow only by optional fields, so that existing records stay valid. A field added
later is optional, and its absence means "not stated". `conventions` must stay exactly as it is,
so a new axis or unit is stated by the field itself. Anything else needs a new `schema_version`.

Validation does not limit how much work a pattern asks for. A small `triangle_target_edge_m` on a
large panel is valid, so a mesher has to set its own limit on triangles.

## Panels

- Coordinates are meters in the plane of the panel, with x to the right and y up, **seen from the
  outer side** of the finished garment. A back panel is therefore drawn as seen from behind.
- An outline lists its points counterclockwise. Edge `i` runs from point `i` to the next point,
  and the last edge closes the outline, so the first point is not repeated.
- Outlines are the lines to sew along. They contain no seam allowance.
- Two edges of one panel, including those of its cutouts and darts, may not cross, touch or come
  closer than 0.1 mm. A slit needs that much width. An edge is at least 1 mm long.
- `grain_angle_deg` is the direction of the warp threads, counterclockwise from pattern +x. The
  weft is square to it.
- `material_slot` groups the panels that are cut from the same cloth. The pattern names no
  preset, because one pattern can be sewn from many fabrics. The caller supplies one
  `cloth-material-preset` for each slot and must refuse a missing one.

### Darts

A dart inside a panel is an outline of cloth that is taken away, with an even number of points. The
first point and the one halfway are its tips. The two legs between them are sewn together: of `n`
edges, edge `i` is sewn to edge `n - 1 - i`. `dart_edges` returns these pairs. Both each pair of
edges and the two legs as a whole must be equally long, within 0.5 mm of slack for rounded
coordinates.

A dart that starts at the outline is part of the outline: cut the notch into `contour_m` and sew
its two sides together with a seam that names the same panel twice. A neckline dart is one of
these; the back panel of `examples/cloth-pattern/tunic.json` includes two 12 mm neckline darts
sewn this way.

## Seams

- A range indexes only the panel's outer `contour_m`, starting at `first_edge` and covering
  `edge_count` edges in outline order. It may pass the last edge and go on at edge 0. Both sides
  have the same number of edges.
- Edges are sewn one to one, so corners meet corners. `seam_edges` returns the pairs.
- `flip_direction` is true when the start of range a meets the end of range b. That is the normal
  seam between two neighboring panels, because both outlines run counterclockwise. It is false when
  start meets start, as for a facing or a pocket that lies on the other panel.
- `max_ease_fraction` says how much longer one side may be, for gathers and sleeve caps. It is
  checked for each pair of edges and for the two whole sides together, each with 0.5 mm of slack
  for rounded coordinates so the slack does not add up across many short edges.
- Only edges of the panel's outer `contour_m` can be sewn, not edges of a cutout. To sew a collar,
  facing or neckline dart to a cutout neckline (such as in a one-piece poncho), cut the panel so
  that the neckline is part of its outer `contour_m` and sew the cut together.
- An edge can be sewn only once, so a seam through three layers cannot be described yet.
- A direction that leaves the joined panels without an outer side, like a twisted ring, is
  refused. This finds one wrong `flip_direction` among several, but not a set that is wrong
  throughout.

A mesher puts equally many vertices on the two edges of a pair, at equal fractions of their
lengths, and uses the smaller `triangle_target_edge_m` of the two panels. Where a panel is joined
by a false `flip_direction`, its triangles have to be turned over to weld it into one consistently
oriented surface.

### Boundary sampling

`scripts/cloth_pattern_seams.py` exposes `sample_boundaries(pattern, *, max_samples=1000000)`
for a pattern already checked with `validate_contract`. It samples every outer contour, cutout
and dart in outline order, retaining each original corner. Each panel has one `vertices` array
of 2D meter coordinates and `contours` with `kind`, `id` (null for the outer contour) and local
`indices`; contours do not repeat the closing vertex. Indices are stable for the same input.

Each `stitches` entry identifies a seam or dart and has ordered `edges` and `pairs`. An edge
contains local index sequences `a` and `b` in corresponding sewing order, plus `lengths_m`,
`ease_fraction` and `numerical_slack_m`. Each stitch pair is `((panel_id, index),
(panel_id, index), 0.0)`; shared corners occur once per consecutive stitch sequence. Dart tips
can pair a vertex with itself. Each pair of edges uses equal subdivisions based on the longer
edge and the smaller panel target, so neither side exceeds that target. The fractions along each
paired edge match, including on eased edges; actual distances along them differ when lengths differ.

Length differences within the contract's 0.5 mm tolerance, including its rounding margin, are
reported as numerical slack with zero ease; larger differences are reported as the full relative
length difference and zero slack. The input's maximum ease is an allowance, not a measurement of
intent. Rounded lengths and deliberate ease within the tolerance cannot be distinguished from the
record alone.

Before allocating sample arrays the sampler bounds the sum of contour vertices and a
conservative count of stitch entries to `max_samples` (at most one million), raising `ValueError`
if exceeded. This is a boundary limit, not a bound on future interior triangulation. Tacks,
triangles, UV packing, placement and dynamics remain outside this sampler.

### Pre-drape mesh

`scripts/cloth_pattern_mesh.py` provides `mesh_pattern(pattern, *, anchors=None,
max_vertices=2000)`. First validate the pattern with `validate_contract`. It accepts simple
outer contours, including concave outlines and outline darts expressed as seams. Internal
cutouts, internal darts and tacks are rejected rather than silently filled or omitted.

The result has global `positions` (3D meters), `pattern_coordinates` (2D meters),
`texcoord_0` (normalized 2D coordinates), `panels` and `stitch_pairs`. Each panel gives an
`offset`, `count` and global-indexed `triangles`. Stitch entries are `(vertex_a, vertex_b,
0.0)` in sampler order. The original sampled boundary vertices retain their local order;
interior vertices follow them. A bounded staggered lattice and unconstrained edge flips
improve the triangulation without moving or splitting boundary samples. Quality is not
guaranteed for sharp corners, narrow features or incompatible boundary spacings.
The vertex limit also bounds prospective lattice work and sampling, and can reject a valid
but overly dense pattern.
After placement, triangles with effectively zero 3D area are rejected; an under-resolved
full cylindrical wrap can cause this. Use a finer target or change the placement.

Panel bounding rectangles are packed side by side with a gap and a shared scale, so their
UV areas preserve flat-pattern area ratios. Placement applies `place_point` followed by a
caller-supplied row-major affine 4 by 4 transform for each non-null anchor role. Missing
anchors are rejected; a null anchor uses the identity. Callers must supply transforms
consistent with the rig's anchor convention. No body geometry is inspected, so placement
does not establish clearance, fit or a successful drape. Ease and numerical slack in seams
remain as described by the boundary sampler.

## Tacks

A tack limits the distance between two single points of the cloth, on one panel or on two. With a
`max_distance_m` of 0 they are joined, as by a few stitches. A larger value is a thread or tape of
that length: the points may come closer, but not move further apart.

Seams alone do not keep a garment in place. On sloped shoulders, a top that is held only by
straight shoulder and side seams slides outward and its neckline opens. A neckline dart takes in
the inner edge. A tack pulls in only when `max_distance_m` is shorter than the unconstrained
distance between its points on the draped cloth; set to the flat or starting distance, it stays
slack and only stops the neckline from opening further. In the tunic example, the two 12 mm back
neckline darts and the 130 mm `neck-stay` tack (shorter than the ~156 mm starting separation across
the wrapped back panel) work together to keep the straps from sliding apart.

Both points must be on cloth: inside the outline or on it, and not in a cutout or a dart. A mesher
puts a vertex at each of them. A tack cannot hold the cloth to the body; that is left to the
solver.

## Starting place

`placement` puts a panel near the body in its rest pose, before anything is simulated.
`place_point` gives the position of a pattern point `(x, y)`, with
`u = x - pattern_origin_m.x`, `v = y - pattern_origin_m.y` and `r = cylinder_radius_m`:

```text
flat (r is null):  translation_m + rotation * (u, v, 0)
wrapped:           translation_m + rotation * (r sin(u / r), v, r cos(u / r))
```

- The result is in the canonical axes, in meters from the head of the bone whose `role` is
  `anchor_role`, as in `rig.json`. Null means the origin of the model. The bone gives only a
  position, never a direction, and a caller must refuse a role that the rig does not have exactly
  once.
- Without rotation, the outer side faces +Z. A back panel uses the rotation `[0, 1, 0, 0]`, half a
  turn around Y. For a sleeve, turn +Y onto the arm.
- `translation_m` is a point on the axis of the cylinder for a wrapped panel, and a point on the
  panel for a flat one.
- Wrapping does not stretch the panel. A panel may not be wider than the cylinder is round.

The pattern is cut for one body, which the record does not name. Validation does not check that a
panel starts outside that body or clear of the other panels.

## Cloth material

| Field | Meaning |
| --- | --- |
| `areal_density_g_per_m2` | Mass per area. Multiply by 0.001 for kg/m² |
| `warp_stretch_compliance_m_per_n`, `weft_...` | Strain = compliance × tension per width (N/m). 0 does not stretch |
| `shear_stiffness_n_per_m` | Shear force per width = stiffness × shear angle in radians |
| `bend_stiffness_n_m` | Bending moment per width = stiffness × curvature (1/m) |
| `air_drag_coefficient` | Force = ½ × 1.225 kg/m³ × coefficient × area × speed², with the speed square to the cloth |
| `collision_thickness_m` | Distance to keep from the middle of the cloth to a body, and to the middle of another layer |

These describe the cloth and not a mesh, so a solver converts them to its own constraints:

- On near-equilateral triangles, a hinge between two triangles has the stiffness
  `bend_stiffness_n_m * edge² / (area_1 + area_2)`, in newton meters per radian of fold. On long or
  right-angled triangles the result depends on the direction of the fold.
- XPBD compliance belongs to one constraint. An edge that carries a strip of cloth of width `w` has
  `stretch compliance * length / w`, in meters per newton.

The record holds no friction, damping, breaking strain, weave or color. The example values are
plausible for a light cotton and were not measured.

A valid record is a consistent claim. It does not prove that a garment can be sewn, fits a body or
drapes well.
