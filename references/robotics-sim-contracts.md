# Robotics simulation contracts

Three strict, versioned records describe a robot and a synthetic camera dataset for
simulators such as MuJoCo and Gazebo. This foundation validates records and looks for
optional simulators. It does not write or read MJCF or SDF, run physics or render images.

```sh
python scripts/robotics_sim.py capabilities
python scripts/robotics_sim.py validate --file examples/robotics-sim/actuators.json
```

`capabilities` needs only the Python standard library. It lists the units and conventions
below, and looks for `mujoco`, `pybullet` and Blender (`HATCH_BLENDER`, a file path,
overrides `PATH`) without importing or starting them. Found does not mean known to work.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record,
then the size and SHA-256 of every file the record declares. Those paths start from
`--root`, which defaults to the record's folder. Failures print a JSON error to stderr and
exit with status 2. An error names the place in the document, such as
`/joints/0/max_torque_nm`, and never repeats a rejected value, an unknown field name or a
local path.

## Records

Definitions live in `scripts/robotics_sim_contracts.py`. `python scripts/generate_schemas.py`
writes the matching `profiles/*.schema.json` files, and CI runs it with `--check`.

| Kind | Contents | Example |
| --- | --- | --- |
| `actuator-dynamics-profile` | Control mode, limits, gains and losses of each driven joint | `examples/robotics-sim/actuators.json` |
| `link-inertial-profile` | Mass, center of mass and full inertia matrix of each link | `examples/robotics-sim/inertials.json` |
| `synthetic-dataset-spec` | Camera, outputs, labels and randomization ranges | `examples/robotics-sim/dataset.json` |

Every field is required. A nullable field is null when it was not measured or does not
apply. Every record may also carry `extensions`, a list of namespaced payload files as in
the Model3D records. `validate` checks those files but does not interpret them. `model`
and `scene` optionally bind a record to the exact file it describes.

## Units and axes

Everything is in SI units: meters, kilograms, seconds, newtons and radians. A field name
ends in its unit, for example `_m`, `_nm` (newton meters), `_rad_s` or `_px`. The fields
without a unit in their name are listed here, and the record repeats the list in `units`:

| Field | Revolute joint | Prismatic joint |
| --- | --- | --- |
| `kp` | N·m/rad | N/m |
| `kv`, `damping` | N·m·s/rad | N·s/m |
| `armature` | kg·m² | kg |
| `friction_loss` | N·m | N |

World axes are the canonical `+Y` up, `+Z` forward axes in `coordinate_system`. A record
with a missing or different unit, axis or convention block is refused. Convert first: a CAD
length in millimeters is multiplied by 0.001, and an inertia in kg·mm² by 0.000001.

## Actuators

- **All values are at the joint,** after the gearbox. `gear_ratio` is information, already
  applied to the other fields: joint torque is motor torque times the ratio, joint speed is
  motor speed divided by it, and `armature` is rotor inertia times the ratio squared. An
  exporter must not apply it again.
- A revolute joint has `max_torque_nm` and `max_velocity_rad_s`. A prismatic joint has
  `max_force_n` and `max_velocity_m_s` instead. Each is above zero and never null, because a
  simulator reads a missing limit as unlimited. A URDF `continuous` joint is `revolute`
  here; travel limits belong to the model.
- `position` control needs `kp` and `kv`, where `kv` may be 0. `velocity` control needs `kv`
  and a null `kp`. `torque` control needs both null.
- Null `damping`, `armature`, `gear_ratio` or `friction_loss` means unknown, which is not
  the same as 0.
- A joint appears once. Fixed joints have no actuator.

## Inertia

`inertia_kg_m2` holds the elements of the inertia matrix about the center of mass, along the
axes of the link frame. `ixy` is the matrix element, which is minus the integral of `x*y`.
URDF, SDF and MJCF `fullinertia` use the same sign. Some CAD tools report the opposite one.

Turning a link by a rotation matrix `R` turns its inertia to `R * I * transpose(R)`, so a
diagonal matrix usually gains off-diagonal elements. The record keeps all six numbers for
that reason. `principal_moments` returns the three values that such a turn must not change.

Validation refuses:

- a matrix that is not positive definite, or whose two smaller principal moments add up to
  less than the largest one. No solid body has such a matrix.
- a center of mass outside `bounds_m`.
- an inertia too large for the mass and `bounds_m` along any axis. This catches most
  millimeter mistakes, and long links whose box was turned while the matrix was not.

The last two checks need `bounds_m`, the box around the massive geometry in the link frame.
They cannot catch a wrong sign of an off-diagonal element or an inertia that is too small.

## Synthetic datasets

- **Camera:** `intrinsics` is a pinhole camera in pixels, with the principal point measured
  from the top-left image corner. `extrinsics` is the camera-to-world transform. The camera
  looks along its own `-Z` with `+Y` up, as in `camera3d_math`. For the common robotics
  convention, which looks along `+Z` with `+Y` down, turn it by pi about its own X axis.
- **Depth** is the distance in meters along the viewing direction, not along the pixel's
  ray. 0 means that no surface was hit. A later 16-bit millimeter image can hold at most
  65.535 m.
- **Masks** use `category_id` and `instance_id` from the record, 1 to 65535. 0 is background.
- **2D boxes** are `[x, y, width, height]` around the visible pixels of one instance in the
  instance mask: the first column and row, and the number of columns and rows up to the last
  one. Projecting the corners of a 3D box gives a larger, wrong box, so `coco_bbox_2d` is
  accepted only together with `instance_mask`.
- `minimum_visible_fraction` is the least share of an object's pixels that must be visible
  for it to get a box.
- **3D boxes** are eight corners in meters, in world axes.
- **Randomization** gives ranges, not values. Null leaves something unchanged. Colors are
  linear. Azimuth turns around `+Y`, from `+Z` toward `+X`, and elevation stays just short of
  straight up or down. The seed and frame count belong to the command that generates the
  dataset. Distractors with a null `category_id` get no label.

A valid record is a consistent claim. It does not prove that a value was measured, that a
simulation is stable or that a dataset exists.
