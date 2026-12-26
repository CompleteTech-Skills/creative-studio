# Point-cloud contracts

Three strict, versioned records describe how a 3D scan becomes a surface: how a cloud of points is
cleaned, how one scan is laid over another, and how a mesh is built through the points. This
foundation only validates the records and offers a check for clouds. It filters no cloud, aligns no
scans and builds no surface.

```sh
python scripts/pointcloud.py capabilities
python scripts/pointcloud.py validate --file examples/pointcloud/filter.json
python scripts/pointcloud.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, conventions and limits
below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy. It checks one record, then the size and
SHA-256 of every file the record declares. Paths start from `--root`, which defaults to the record's
folder. Links are refused. Failures print a JSON error to stderr and exit with status 2. An error
names the place in the record. It never repeats a rejected text, an unknown field name or a local
path.

## Records

Definitions live in `scripts/pointcloud_contracts.py`. `python scripts/generate_schemas.py` writes
the matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example in `examples/pointcloud/` |
| --- | --- | --- |
| `pointcloud-filter-spec` | Merging of close points, removal of outliers, estimation of normals | `filter.json` |
| `pointcloud-icp-spec` | Rigid alignment of a source scan with a target scan | `alignment.json` |
| `pointcloud-recon-spec` | Grid, smoothing and checks for a surface through a cloud | `surface.json` |

- Every field is required except `extensions`, a list of namespaced payload files as in the Model3D
  records. A step that is skipped is null. A missing field is an error, never a default.
- Whole numbers must be written without a decimal point.
- All lengths are in meters, and field names say so with `_m`.
- `conventions` repeats the choices of this guide. A record with a different block is refused.
- A length in millimeters has to be converted: 2 mm is `0.002`. The limits refuse most values that
  were typed as millimeters, such as `2` or `0.5` for `voxel_size_m`, but `0.05` passes.
- A record holds settings, not points, and does not name its cloud. The caller passes both.

Version 1 can grow by optional fields and by further names in a list of choices. It can also accept
values that it refuses today, such as a higher limit. An optional field may replace a line of
`conventions` for the records that have it, and its absence means "not stated". In every case, a
record that is valid today stays valid and keeps its meaning. Anything else needs a new
`schema_version`.

`files_verified` in the report is also true for a record without files. A payload that is itself a
record is only compared with its size and hash. Its own files are not followed.

## Clouds

A cloud has one row for each point:

| Data | Values |
| --- | --- |
| positions | x, y, z in canonical meters: +X right, +Y up, +Z forward, right-handed. At most 1000 m from 0 on each axis |
| normals, optional | x, y, z with a length of 1, within 0.00001. They point out of the solid, or toward the side that was scanned when the scan is open |
| colors, optional | Linear RGB or RGBA from 0 to 1, as in glTF `COLOR_0` |

A cloud has 1 to 500,000 points. `check_cloud(positions, normals, colors, max_points=...)` in
`scripts/pointcloud_contracts.py` checks all of this for lists and for NumPy arrays, the number of
points first, and refuses values that are not finite. Every step should call it on what it is given.

Scan files often use millimeters or +Z up, and a PLY file does not say which. Convert the cloud
before the first step. When merging hardly lowers the number of points, the cloud is probably still in
millimeters. Move a scan with map coordinates close to 0.

Where two points are equally close to a third one, the point that comes first in the cloud counts as
the closer one. So the same input always gives the same result.

## `pointcloud-filter-spec`

| Field | Meaning |
| --- | --- |
| `max_points` | A cloud with more points is refused, never thinned. 1 to 500,000, and more than `sor_k` |
| `voxel_size_m` | Edge of the cells that are merged, 0.00001 to 0.1, or null |
| `outlier_removal` | `sor_k` (4 to 128), `sor_std_ratio` (above 0, up to 10) and `sor_passes` (1 to 10), or null |
| `normals` | `normal_k` (3 to 128) and `normal_radius_m` (0.00001 to 0.5), or null |

The steps run in this order. With all three null, the cloud stays as it is.

### 1. Merge close points

Space is divided into cubes with the edge `voxel_size_m`, and each cube with points in it becomes one
point.

- The cubes are **centered on whole multiples** of the size. Cube `i` reaches from
  `(i - 1/2) * voxel_size_m` to `(i + 1/2) * voxel_size_m`, with the lower end included.
  `voxel_cell` returns the three numbers of a point. With 0.002, the point (0.0009, -0.001, 0.001)
  is in cube (0, 0, 1).
- The new position is the mean of the points in the cube, not its middle.
- Colors are averaged too. Normals are added and scaled to the length 1. If they cancel out, so that
  their mean is shorter than 0.000001, the cube keeps the normal of its first point.
- The result is ordered by the cube's x number, then y, then z.

An object that stands on the ground has many points near y = 0, a little above and below it. Cubes
that start at 0 would split them into two layers. Centered cubes keep them in one.

### 2. Remove outliers

For each point, `d` is the mean distance to its `sor_k` nearest **other** points. A second point in
the same place counts, with the distance 0. The limit is

`limit = mean(d) + sor_std_ratio * std(d)`

over all points, with the population standard deviation (divide by the number of points). A point is
removed when its `d` is above `limit * 1.000000001`. The small factor keeps rounding from thinning a
perfectly even cloud. For example, the values 1, 1, 1, 1 and 6 mm have the mean 2 and the standard
deviation 2. With a ratio of 1.9 the limit is 5.8 mm, so the last point goes.

This runs `sor_passes` times. Each pass starts again with the points that are left. A cloud with
`sor_k` points or fewer is refused.

Outliers far away raise the standard deviation and so protect the closer ones, and merging makes
their share greater, because it merges mostly points of the surface. One pass is therefore often too
weak. In trials with 5 % scattered points, one pass with 16 neighbors and a ratio of 1 found 77 to
88 % of them, and two passes 96 to 99 %. A third pass also took about 15 % of the good points.

### 3. Estimate normals

The neighborhood of a point is the point itself and up to `normal_k` nearest other points that are
at most `normal_radius_m` away. The normal is the direction in which the neighborhood is thinnest:
the eigenvector of the smallest eigenvalue of its covariance about its mean.

- The estimate gives only a line, so the estimator has to choose the side for the whole cloud: out of
  the solid, or toward the side that was scanned. The record does not say where a scanner stood.
- Estimated normals replace the ones that the cloud had. With null, the cloud keeps its normals.
- A point with fewer than 3 other points in its radius has no normal. Neither has one whose
  neighborhood is a straight line: the middle eigenvalue is at most 0.000001 times the largest. Such
  points are removed, because the next steps need a normal for every point. Report how many.
- After merging, points are about one `voxel_size_m` apart. A radius that is not greater is refused.
  Two to four times the size works well.

## `pointcloud-icp-spec`

| Field | Meaning |
| --- | --- |
| `registration_mode` | `point_to_point` or `point_to_plane` |
| `initial_alignment` | `none` or `principal_axes` |
| `max_iterations` | 1 to 100 |
| `trim_quantile` | Share of the pairs that each iteration keeps, above 0.2 and up to 1 |
| `rmse_epsilon_m` | The alignment stops when the RMSE changes by no more than this, above 0 and up to 0.001 |

**Result.** A 4x4 matrix that moves the **source onto the target**, as four rows for column vectors:
`target = matrix * (x, y, z, 1)`. It is a rotation and a translation, without a mirror or a scale.
For example, a turn of 90 degrees about +Y and a move by 0.02 along +Z take the source point
(0.01, 0, 0) to (0, 0, 0.01).

**Start.** With `none`, the source starts where it is. With `principal_axes`, the means of both
clouds are laid on each other, and so are their principal axes, ordered by variance. Four rotations
do that. The one whose kept pairs have the smallest RMSE of the distance between the points is used.
A shape that is about equally wide in two directions has no clear axes, so use `none` there.

**One iteration:**

1. **Pair:** each source point, where it is now, gets its nearest target point.
2. **Trim:** the pairs with the smallest distances are kept. Their number is `trim_quantile` times
   the number of pairs, rounded up. `kept_pairs` returns it: 5040 of 5600 for 0.9, and 55 of 100
   for 0.55. Among equal distances, the earlier source point is kept.
3. **Solve:** find the rotation and translation that make the sum of the squared distances of the
   kept pairs smallest.
4. **Move** the source.
5. **RMSE:** the root of the mean squared distance of the same pairs after the move.

| `registration_mode` | Distance in steps 3 and 5 | Needs |
| --- | --- | --- |
| `point_to_point` | Between the two points | At least 3 kept pairs, not on one line |
| `point_to_plane` | From the source point to the plane through the target point, along the target's normal | Normals on the target, at least 6 kept pairs |

Steps 1 and 2 use the distance between the points in both modes. Normals of the source are not used.
The RMSE of one mode cannot be compared with that of the other.

**Stop.** From the second iteration on, the alignment ends when the RMSE differs from the one before
by at most `rmse_epsilon_m`. Otherwise it ends after `max_iterations`. Report which of the two
happened.

A small RMSE does not prove that the alignment is right:

- `rmse_epsilon_m` is not an accuracy. If it is too large, the alignment stops while it still
  creeps toward the target. `0.0000001` suits objects of about 0.1 m.
- Trimming drops the worst pairs, and these can be the only ones that show a remaining turn. In a
  trial with a round flange and one small block on it, 0.9 ended within 0.04 mm, and 0.8 ended 12
  degrees off with nearly the same RMSE. Trim only as much as outliers and missing overlap demand.
- A shape that looks the same after a turn or a shift, such as a plain cylinder with a flange, has
  no single right alignment.

## `pointcloud-recon-spec`

| Field | Meaning |
| --- | --- |
| `grid_resolution` | Grid samples along the longest side, 16 to 128 |
| `smoothing_radius_m` | Points farther than this from a place have no effect there, 0.00001 to 0.5 |
| `screening_weight` | How far the positions correct the direction of the surface, 0 to 1000 |
| `interpolate_colors` | true gives the vertices colors, and needs a cloud with colors. false gives none |
| `require_manifold` | true refuses a surface that is not closed. false returns it and reports its faults |

The cloud needs a normal for every point.

### Grid

The grid consists of cubes. `grid_resolution` counts the **samples**, which are the corners of the
cubes, along the longest side of the box around the points. Two empty cubes at each end are included,
so that a closed surface stays inside the grid. The size of a cube is the longest side divided by
`grid_resolution - 5`. Every other side is divided by that size and rounded up, to at least 1 cube, and
also gets the four empty ones. The points are in the middle of the grid.

`grid_layout(grid_resolution, minimum, maximum)` returns the first sample, the size of a cube and the
number of samples on each axis. For points from (-0.04, 0, -0.04) to (0.04, 0.06, 0.04) and 64, that
is (-0.0427119, -0.0032203, -0.0427119), 0.00135593 and 64 x 50 x 64. There are never more than
128 x 128 x 128 samples. Points that all lie within 0.00001 m are refused.

### Surface

The surface is where the field `f` is 0. It is negative inside the solid. At a sample `x`, each point
`p` with the normal `n` and a distance below `smoothing_radius_m` from `x` has the weight

`w = (1 - (distance / smoothing_radius_m)^2)^4`

With the weighted means `c` of the positions and `m` of the normals, and the weighted covariance `C`
of the positions about `c`:

`(I + screening_weight / smoothing_radius_m^2 * C) * g = m`, then `f(x) = dot(g, x - c)`

This `g` is the slope that agrees best with the normals (the sum of `w * |g - n|^2`) and, multiplied
by the weight, with a flat surface through the positions.

- **`smoothing_radius_m`** decides how smooth the surface is. A greater radius removes more noise,
  but rounds edges and shrinks round shapes. Twice the distance between points kept the most detail
  in trials, and a smaller radius left loose pieces. Keep it below the thinnest wall, because
  otherwise the points of both sides mix.
- **`screening_weight`** matters when normals are inaccurate. With 0, the normals alone set the
  slope. For example, take two points on a flat floor, half a radius to the left and right of `x`,
  whose normals both lean by 30 degrees toward one of them. Then `g` leans by 30 degrees for a weight
  of 0, by 9.4 for 10 and by 1.3 for 100. With good normals, a high weight makes the surface slightly
  worse.

Where no point is within the radius, this formula gives no value. The record does not say how to find
the side there. A reconstructor has to decide it and say how, because a wrong side far from the
points adds loose pieces.

Triangles run counterclockwise as seen from outside. A vertex gets the mean of the linear colors with
the same weights `w`, taken at the vertex, or the color of the nearest point if none is within the
radius.

**Closed manifold.** A surface passes when every edge belongs to exactly two triangles that run
along it in opposite directions, no triangle has an area of 0, and the signed volume is above 0.

## The examples

The three records belong together. They suit a scan of an object of about 0.1 m with points 0.5 to
1 mm apart and a noise of 0.2 mm: merge to 2 mm, align a second scan, and build the surface on a grid
of 64 samples. The values come from trials with made-up scans, not from a real scanner.

## What a consumer must still check

A valid record is a consistent request. It does not show that a radius suits a cloud, that two scans
overlap, that an alignment is right or that a surface is closed.
