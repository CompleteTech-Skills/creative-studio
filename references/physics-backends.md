# Trusted physics backend lifecycle

This implementation addresses [#168](https://github.com/CompleteTech-Skills/hatch-pet/issues/168).
It depends on the strict physics contracts (#167), native Scene3D admission (#59),
shared bounded JSON decoder (#205), and exclusive publication primitive (#198).
It does not complete the physics engine, rigid-body acceptance #170, or the
later constraint, deformable, fluid, coupling, recovery, animation or editor work.

## What executes

`scripts/physics_backends.py` provides real Blender Bullet and optional PyBullet
DIRECT adapters. Both admit a bounded physical world and a complete immutable
mapping of native project paths to exact bytes. `scene3d_contracts.load_project`
validates the copied native document/dependency closure. The adapter maps the
physics reference category `scene` to the native `scene3d-scene` kind explicitly;
it verifies identity, version and hash without rewriting source bytes.

Each physical body must bind an actual native mesh node and asset. The existing
rig importer independently decodes its OBJ. Counts, bounds, closed convex surface,
source identity, initial world transform and the declared sphere/box proxy are
checked. Unsupported materials, external OBJ resources, skins, clips, and LODs
are rejected. A hash-valid opaque JSON file is not accepted as a native scene.
The backend consumes real geometry rather than an uninspected filename.

The engineering input builder `scripts/physics_backend_example.py` creates genuine
native source manifests and OBJ meshes. Its sphere is an explicitly coarse
octahedral visual surface; collision uses the declared analytic sphere. The box
contains all eight corners and twelve actual surface triangles. Motion is not
stored in those sources: the numerical backend computes it.

## Installation and executed versions

The host uses Python3.12 and the existing optional3D pins:

```bash
python -m pip install -r requirements-rig-test.txt
```

Blender4.5.3 LTS, build `67807e1800cc`, is the admitted Blender build. The existing
rig workflow's Linux archive is retained: SHA-256
`975c58fcb244273838534bba771e64ad87739216b0f9b39a888531a49a72d845`.
Set `HATCH_BLENDER` to that installed executable. A different version/build is
an explicit unsupported result, not an automatic substitute.

PyBullet is optional. The actual local optional worker uses CPython3.11.17,
PyBullet3.2.7 and NumPy2.3.5 in a separate environment. A CPython3.12 binary-only
installation was unavailable; this does not imply the optional backend is absent
from every possible interpreter. Select the actual isolated worker explicitly:

```bash
python3.11 -m venv output/optional-pybullet
output/optional-pybullet/bin/python -m pip install --only-binary=:all: -r requirements-physics-pybullet.txt
export HATCH_PYBULLET_PYTHON="$PWD/output/optional-pybullet/bin/python"
```

No optional backend is imported when ordinary2D code starts. Importing
`physics_backends` itself imports no NumPy, Pillow, Blender, PyBullet, physics
contracts, or Scene3D implementation. A fresh empty Python environment tests
this actual import boundary, rather than mocking dependency availability.

## Discovery and readiness are separate

```bash
python scripts/physics_backends.py probe
python scripts/physics_backends.py probe --smoke
python scripts/physics_backends.py probe --backend pybullet --python "$HATCH_PYBULLET_PYTHON" --smoke
```

Without `--smoke`, discovery establishes the executable/module version only;
the implemented category remains `experimental`, not ready. `--smoke` performs
actual native scene admission, simulation, cache creation, verification and
independent inspection. It executes both dynamic-sphere/static-box and
dynamic-box/static-sphere profiles. The Blender path also reopens its own generated
`.blend` in a separate process and runs a cache-consumption control. A failed or
unavailable requested smoke exits2. It cannot return ready static geometry.

Capability states have distinct meanings:

| State | Meaning |
|---|---|
| `available` | This probe completed the real bounded category smoke. |
| `unavailable` | A required executable, module or native input owner is missing. |
| `unsupported` | Installed version/platform or requested feature is outside the admitted profile. |
| `experimental` | Implementation/discovery exists; this probe did not execute readiness. |
| `degraded` | A temporary resource condition, such as the occupied worker slot, prevents admission. |
| `failed-validation` | Attempted execution/output verification failed. |

All non-rigid physics categories report `unsupported`. Joints, character authority,
sensors, filtered collision groups, compound colliders and external geometry
formats are not silently ignored. Rigid controls are backend-specific: DIRECT
admits verified forces, finite-step impulses and initial velocities; Blender
admits bounded central forces and native sleep settings. Both admit the bounded
kinematic translation profile. See [rigid-body controls](physics-rigid-bodies.md)
for exact mappings and rejected requests. The supported profile remains narrower
than the world schema.

## Concrete limits and physical mappings

- One private globally locked physics process at a time, at most32 bodies.
- POSIX execution/cache admission; Linuxx86-64 is the actually executed platform.
  Windows native execution is not advertised. Its unsupported result is explicit;
  the existing2D and rig contracts remain unchanged.
- Canonical right-handed Y-up meters, XYZW quaternions and rational fps. Blender's
  proper basis rotation maps `(x,y,z)` to `(x,-z,y)` once; object transforms are
  conjugated, and read-back uses the inverse conversion. PyBullet uses canonical
  coordinates directly with explicitly configured gravity.
- Output frames are `[0,N)`, with `2 <= N <= 1024`. Blender frames1..N correspond
  to output frames0..N-1. A terminal frameN is not a cached output frame.
- Blender requires an exact integral1..1000 native substeps per frame at1..240fps.
  DIRECT admits independent rational solver and output clocks and samples completed
  solver brackets. Native effective settings are read back and compared; see
  [exact physics clocks](physics-timing.md) for timing and interpolation limits.
- Primitive dimensions .001..1000m; positions within10000m; dynamic mass
  .001..1,000,000kg. Bodies have no transform parent. Blender requires an unshifted
  center of mass, zero initial velocity and uniform analytic primitive inertia.
  DIRECT admits bounded initial velocities, shifted centers of mass and validated
  positive physical inertia tensors, with native readback and pose conversion.
  Unsupported requests are rejected instead of discarded.
- Dynamic masses may differ by at most 20:1 across the world. Larger ratios fail
  with `PHYSICS_MASS_UNSUPPORTED`. Even within this limit, a 0.5 m box dropped
  2 m or more in Blender could rebound and fall off a 0.2 m box at ratios as low
  as 6:1 with zero restitution. Smaller steps did not prevent it.
- Estimated linear travel per solver step may reach at most 2/3 of the combined
  thickness of a pair of colliders. Larger bounds fail admission with
  `PHYSICS_TIME_UNSUPPORTED`. A suggested `substeps` value accounts for all
  pairs, the tighter initial overlap limit, the clock, impulse alignment and
  resource budgets. Suggestions reserve space for the largest possible PyBullet
  solver-state document. An actual run enforces the 32 MiB limit on the encoded
  bytes. Source geometry and animation can impose further limits. Bullet tests contact
  once per step, so faster travel can skip a thin collider. Speed is bounded from
  gravity, drop, initial velocity, forces and impulses through the last completed
  step needed to sample the clip. Force duration follows Blender's baked effector
  frames or PyBullet's exact step overlap. Swept free-flight bounds skip checks
  for an isolated dynamic body against static colliders and for pairs of isolated
  dynamic bodies when there are no kinematic colliders. A possible impact
  can redirect a body outside its sweep. If any dynamic body could make
  such contact, all pairs retain their travel checks and the resting
  shortcut below is disabled. Kinematic motion, spin and
  speed passed on by collisions are not predicted. Dynamic pairs use a time-based
  bound, so long resting stacks can be refused conservatively. A stationary
  sphere or flat box resting on a level static box face is charged only one
  step of gravity against its support. Its pair check is skipped
  with another resting body or a free body whose sweep misses it.
  This requires centered mass, zero initial motion, no applied forces or impulses,
  no other potential contact at the resting position and no kinematic colliders.
  Blender also requires clearance from the support edges to allow for
  single-precision rounding of positions and dimensions. Both this clearance
  and the swept bounds allow for differences between admitted mesh vertices
  and the declared primitive.
  A positive PyBullet `contact_penetration_tolerance` disables this shortcut
  because the body can fall into its support. Common gravity
  cancels for pairs with equal linear damping and sleeping disabled when neither
  body can hit another collider first, no third body can be redirected
  into the pair and there are no kinematic colliders. PyBullet checks
  its velocity limit after each step. Admission estimates travel independently of
  that limit. In measured drops nothing passed
  through at or below 1/2. Between 1/2 and 2/3 about one drop in six still did.
  Requested angular velocity is also excluded. PyBullet does not check for missed
  contacts after the run.
- The mass ratio and travel limits do not block verification, inspection, seeking or export
  of existing caches. Existing provenance, integrity, initial overlap and sample checks still apply.
  A successful cache read does not mean its world meets the new simulation limits.
- One collider per body with identity local transform, no sensor, group1 and
  mask`0xffffffff`. Both declared friction coefficients must agree and be<=1;
  Blender's single coefficient is not misrepresented as separate static/dynamic
  friction support. Actual native mass, shape, damping, restitution and margin
  observations are checked against admitted values.
- Nonzero additional contact skin is unsupported for both shapes; requested
  extra margin must be0. Analytic sphere margins are inherent in their radius,
  which PyBullet reports separately. An actual box control stored0.05m in the
  native property yet retained the original resting height on both backends.
  Property readback is therefore not misrepresented as extra physical separation.
- Bodies may not start inside each other. The solver pushes an overlapping pair
  apart at a fifth of the depth per solver step (Blender; about.08 in DIRECT) and
  the bodies keep that speed, so finer steps throw them harder. A pair with at least
  one dynamic body fails with `PHYSICS_INITIAL_OVERLAP`, which names both bodies and
  the depth, when it starts deeper than0.25m/s times the solver step (10.4mm at24,
  1.04mm at240 and0.104mm at2400 steps per second) or deeper than a tenth of the
  thinner collider. That keeps the push of one pair to about .05m/s; pushes add up
  along a stack. At coarse steps, correcting the overlaps can raise the top by roughly
  the sum of those overlaps. An explicit DIRECT `contact_penetration_tolerance` is allowed on top,
  because the solver leaves that depth alone. Exact contact passes. The depth is exact
  for spheres and boxes at any rotation. Kinematic bodies count at their starting pose
  only, and two bodies that are both static or kinematic are not compared.
  Before baking, Blender also checks the stored starting poses and single-precision
  collision dimensions. Those dimensions come from the mesh bounds, and the
  colliders are centered on the object origins. Rounding at large offsets can
  turn an admitted pose into an excessive overlap and cause the bake to be refused.
  Admission allows a small floating-point rounding allowance at the pair's geometric
  scale. Poses from a settled run are not a resting start: a tall DIRECT stack may
  be refused on restart. To continue the motion, use a longer original run.
- Explicit body mass is authoritative; material density does not override it.
  Seed is retained in the immutable identity, but this adapter has no stochastic
  solver control. Quality labels do not secretly retune explicit solver settings.
- Source bytes<=64MiB and cache/temporary caps<=256MiB. Conservative admission
  requires at least512MiB host memory plus input/mesh/sample allowances. PyBullet
  writes each body's pose at step zero and every completed step, subject to a
  32 MiB limit on the encoded solver-state document. Substep suggestions also
  account for the worst-case encoded size. The
  actual process RSS, elapsed time, output bytes and solver-step count are recorded.
  Log/file count/byte caps, deadlines and cancellation are enforced while running.
  After exit, owned descendants are stopped and final file/log sizes are checked
  again before any worker report is accepted, including for fast-exiting workers.
  POSIX termination escalates the entire owned process group even if its leader
  exits first; a child ignoring SIGTERM cannot survive that normal leader exit.
  RSS/disk enforcement is monitored polling, not an adversarial OS memory or
  network sandbox. GPU discovery/render devices do not establish GPU physics;
  both physics adapters use CPU.

## API lifecycle

The actual typed records are `CapabilityReport`, `ResourceEstimate`,
`PreparedSimulation`, and `SimulationResult`; worlds/caches use #167's canonical
runtime contracts. There is no competing scene, asset or durable job scheduler.
The existing native OS job lock supplies bounded cross-process ownership.

Each prepared workspace also holds a private advisory lock from allocation
through preparation, ownership transfer, idle time, simulation and cleanup. A
later allocation scans only the same temporary parent and reclaims a directory
when its lock can be acquired and its private marker confirms the current user
and directory identity. The collector reads one complete record of at most
512 bytes, rejects duplicate fields and checks the locked marker against its
name again before removal. Missing or ambiguous markers, links and substituted
directories are left untouched. Collectors coordinate by locking the temporary
parent directory itself, leaving no persistent collector file there. If that
lock is unavailable, allocation continues without reclaiming on that call.
The lock metadata stays beside the workspace, outside solver inputs and outputs.
Forked children drop the inherited locks and cannot use the parent's prepared
handle. If explicit cleanup fails to remove the owned directory, it raises an
error and retains the lease so the caller can retry with the same handle.
Recovery covers only prepared workspaces. Destination-side publication staging
and worker termination behavior are unchanged.

On POSIX, `SIGTERM` and `SIGHUP` on the command line stop the worker and remove
its workspace, like Ctrl+C. The exit status reflects the signal. After a hard
kill, a watcher ends the worker's process group and the workspace stays on disk.
An observer keeps the slot occupied until live members of the worker's process
group have exited, including helpers that closed the inherited lock descriptor.
New commands receive `PHYSICS_BUSY` during that wait. Launch and execution share
a deadline, and discovery within a simulation or replay also counts against the
operation deadline. Blender version discovery has a 30-second cold-start allowance;
a shorter remaining operation deadline takes precedence. A discovery timeout reports
the effective allowance and keeps the `PHYSICS_TIMEOUT` code. Importing the adapters leaves signal handling to the caller.
See `scripts/physics_worker_guard.py`.

A child that leaves the worker's process group holds the slot for as long as it
retains the worker lock. A container that doesn't reap orphaned processes can
accumulate defunct guard processes. On Windows the slot is per process, and
the job object ends the Blender version-check worker
and any children that joined the job. A command or worker can still exit during
the brief interval between process creation and job assignment, leaving a
process outside the job.

```python
from physics_backends import BlenderBackend
from physics_backend_example import build_inputs

backend = BlenderBackend()
world, exact_native_payloads = build_inputs()
backend.validate_scene(world)  # configuration only; explicitly not readiness
prepared = backend.prepare(world, exact_native_payloads)
try:
    result = backend.simulate(prepared)
    backend.bake(result, "output/new-physics-cache")
    state = backend.inspect("output/new-physics-cache", 12)
    report = backend.validate_cache("output/new-physics-cache")
    backend.export_animation("output/new-physics-cache", "output/new-transform-export")
finally:
    backend.cleanup(prepared)
```

Animation export, DIRECT replay, bake and demo write and verify their exact file inventories
through pinned POSIX directory descriptors immediately before exclusive publication.
All four refuse publication where descriptor staging is unavailable, including Windows.
If the destination parent moves during staging, publication stays in the pinned
parent. The private stage does not isolate hostile processes running as the same
user. Once created, the `.physics-export-*` wrapper remains because another
process could have replaced its name. Successful cleanup leaves the wrapper
empty after either success or failure. For example, a DIRECT replay timeout
after staged verification leaves an empty wrapper and no replay destination.
If cleanup fails, the wrapper may still contain files.

Bake verifies its inventory in memory. Source verification still uses temporary
storage for retained inputs. The demo stages nested outputs on the destination
filesystem and leaves an empty `.physics-demo-*` wrapper after successful cleanup.
It excludes internal staging wrappers from the published files and reports
nested cache and animation cleanup failures in `nested_cleanup_diagnostics`
in both its result and `acceptance.json`.

All four commands return the absolute form of the
requested path in `requested_destination`. After commit, `destination` is that path
only if its device and inode still match the published directory. It is null
if the path is missing, cannot be checked, or names a different entry.
A non-null `cleanup_diagnostic` reports a failure after commit. Neither case
means publication should be retried. DIRECT replay returns `committed: true`
in all these cases. These publication fields appear only in the return value
and stay out of `replay-report.json` and `replay.json`.

The destination parent must exist, and each destination must be new. Complete
staging precedes the reviewed exclusive native rename. A destination or dangling
link created by another writer survives unchanged. Prepared attempts execute
once. Cancellation, timeout or failed output requires a fresh preparation.
Partial output is never presented as a checkpoint. Failed process diagnostics
include bounded stdout/stderr tails and the owned workspace for inspection
until explicit cleanup.

## Native Blender bake versus continuation

The Blender adapter actually calls native point-cache bake and retains the
generated `.blend`, every transform sample, a neutral128×128 CyclesCPU diagnostic
render, process logs and settings observations. It reopens that exact generated
file with automatic scripts disabled and compares all output frames in reverse
order. Original scene and sample bytes must remain unchanged.

Blender4.5.3 can expose both `is_baked=true` and `is_outdated=true` after reopening.
The flag is recorded, never force-cleared or hidden. The pinned native source
[marks an absent runtime world outdated](https://github.com/blender/blender/blob/v4.5.3/source/blender/blenkernel/intern/rigidbody.cc#L2011)
and then [prefers an exact baked read before stepping](https://github.com/blender/blender/blob/v4.5.3/source/blender/blenkernel/intern/rigidbody.cc#L2055).
Its [reset logic preserves baked data](https://github.com/blender/blender/blob/v4.5.3/source/blender/blenkernel/intern/pointcache.cc#L2718).
The real smoke additionally reverses gravity in memory: baked seeking retains
the prior result, whereas reopening and using the official Free Bake operation
before clean recomputation produces a different physical trajectory. The original
`.blend` hash is unchanged by this control. Independent review must assess that
bounded consumption evidence; pose agreement alone does not prove consumption.

This does **not** implement native solver continuation, checkpoint restart,
cross-version cache compatibility, or bit-identical recomputation. These remain
explicitly unsupported. PyBullet caches actual transform/contact samples, not
its native internal solver state. Recovery is clean restart only.

`verify` statically checks the complete bounded file inventory, exact hashes,
world/source/version/settings agreement, fixture propagation, finite complete
samples, and retained execution receipts. It re-admits retained native source and
geometry through their actual owners and checks that the retained worker request
contains that exact geometry. Internal receipt/request/report object shapes and
their backend/module observations must agree. Schema-valid integral JSON lengths
are canonicalized before file I/O; malformed records return structured failures.
Older caches whose starting overlaps exceed the current limit fail verification,
frame and time inspection, and export. Blender cache reads apply the same native
overlap check to the retained starting sample and verified mesh data. DIRECT-to-Blender
replay also verifies the source cache first, so it cannot replay an affected cache.
Receipts are unsigned local evidence,
not cryptographic reviewer identity or a fresh solver execution. A consumer must
not reinterpret a supplied cache's receipt as human/production-art approval.
Inspection is labeled hash-verified sample-cache replay. Frame inspection reads
completed output samples. Exact-time seeking may interpolate verified completed
solver brackets for DIRECT, or completed output samples for Blender; provenance
labels the interpolation and extrapolation is rejected. See the timing guide.

## Trajectory check on a finished Blender bake

Discrete Bullet steps can carry a small body across a thin slab, or return a
bounce with more energy than the drop had, without reporting an error. After the
bake, the Blender worker reads its own samples and fails the run with
`PHYSICS_NUMERICAL_INSTABILITY` in these three cases. The error report includes
the last valid frame and the complete list of involved `body_ids`. The adapter
publishes no samples or cache from a refused bake.

The worker uses the same native starting poses and mesh dimensions for both
the initial overlap test and the trajectory checks. Excessive overlaps fail
before baking with `PHYSICS_INITIAL_OVERLAP`. For smaller overlaps that pass
admission, the trajectory checks treat penetration within float32 rounding
error of the positions and half extents as contact.

- **Static box crossing:** the center of a dynamic body entered a static box by one
  face and left by the opposite face, in any direction. When that happened between
  two samples, it counts only if the body could not have traveled around the box in
  that time. Starting below or beside a slab, rolling off its edge, falling through
  a gap, or sinking in briefly and returning to the entry side all pass. A
  sample exactly on the opposite face needs a later sample beyond that face
  with too little travel to have reached a side in the meantime.

  With one solver step per frame, the center follows the segment between
  samples. With multiple steps, the worker estimates whether a detour was
  possible. A force or kinematic push in the following interval cannot
  increase the travel allowed for an earlier crossing.

  The travel estimate allows for acceleration from rest and for passive impacts
  to transfer a whole contact group's kinetic energy to one body. A moving
  kinematic body can add energy, as can the solver when separating an initial
  overlap. With multiple solver steps per output frame, the check stops ruling
  out detours for all bodies from the first possible push or from an initial
  overlap. Further impacts can relay that energy before the next sample.
- **Energy gain:** in a world with gravity and no force, joint or kinematic body, a group
  of bodies that can touch each other gained more than 3% of the energy gravity
  could have released. The budget allows for one solver step of travel,
  rounding of the sampled positions and drops that can occur between samples.
  Groups merge from the first interval when contact is possible, using only
  motion observed through that interval. The travel bound grows with elapsed
  time, so long runs can eventually group distant bodies even at rest.
  Admitted native starting penetrations remain in the check with a bounded,
  mass-weighted allowance for separation work and speed. Separation work uses
  the larger dynamic mass in each pair (or the dynamic mass against a static
  body), since a support can hold the other body while it rises. Pair depths contribute
  once as contact groups merge; their pushes can accumulate up a stack, so the
  allowance includes each distinct pair without granting unrelated bodies energy.
- **Zero-restitution rebound:** in a world with nonzero gravity, exactly two dynamic bodies,
  and no forces, joints or kinematic bodies, both dynamic colliders have zero restitution.
  The heavier body descends across the lighter body's contact plane, allowing 0.03 m
  around that plane, with overlapping footprints and no competing contact with another
  body. After that crossing, the worker
  finds the lowest value among the next three samples separately for the heavy body's
  height along the gravity-opposing direction and its height relative to the lighter body.
  Each height must rise by more than 0.04 m at a later sample after its own minimum.
  Static bodies are allowed, provided they do not compete for that contact.

For a crossing, use a smaller solver step by raising `substeps`, or make the
slab thicker. For an energy-gain refusal, lower `restitution`. Bullet multiplies
the two contact materials' restitution values. Even with both values at 0.9,
a drop can gain enough energy to be refused. Finer steps can suppress the
bounce entirely ([#1033](https://github.com/CompleteTech-Skills/creative-studio/issues/1033)).

The check sees output samples, not solver steps. It can miss a crossing close to a
slab's edge or at a low frame rate, where going around was possible, and energy
that only shows as spin or stays below the limit. The static crossing check does
not cover static spheres, kinematic bodies or other dynamic bodies. The DIRECT
adapter does not run these checks.

## Reproduce inspectable outputs

```bash
mkdir -p output
python scripts/physics_backends.py demo output/new-blender-physics
python scripts/physics_backends.py demo --backend pybullet --python "$HATCH_PYBULLET_PYTHON" output/new-direct-physics
python scripts/physics_backends.py verify output/new-blender-physics/cache
python scripts/physics_backends.py inspect output/new-blender-physics/cache --frame 12
python scripts/physics_backends.py export output/new-blender-physics/cache output/new-animation-export
```

The demo retains native editable source manifests/OBJ meshes, the exact physical
world, real solver samples/cache, numerical observations, and exact transform
export. The Blender cache includes `preview.png` and `.blend`; their neutral
engineering appearance is not visual acceptance. `native-transform-json` is the
only implemented animation export; GLB, authored rig clips and silent movies are
not advertised by this adapter. Those integrations remain in later work packages.

## Verification and traceability

The focused gate is:

```bash
HATCH_PHYSICS_BACKEND_TEST=1 python -m unittest discover -s tests -p test_rig_physics_backends.py -v
```

Set the actual Blender and optional interpreter paths first. Without the explicit
gate, real integration cases are reported as skips; they cannot establish readiness.

On POSIX, processes of one user that use the same system temporary directory
share the default worker slot. On Windows, the default slot is per process. A
second concurrent worker using the same slot fails with `PHYSICS_BUSY`. Tests can
set `HATCH_PHYSICS_SLOT_ROOT` to an absolute, private, user-owned directory of
their own (created if only the last component is missing). On POSIX, each directory
traversed when resolving the slot path, including intermediate symlink targets,
must be owned by the user or root. Writable shared ancestors must be sticky and
protect the next entry, including symlinks. On Windows, arrange private
ACLs on the directory and its ancestors; this check does not validate ACLs.
Unsafe paths and lock files fail with `PHYSICS_LOCK`. Leave it unset for
production runs: separate slot roots do not
exclude each other.
[The dedicated workflow](../.github/workflows/physics-backends.yml) installs both
real backends, enables those cases, executes fresh probes and both demonstrations,
and retains the actual native sources/caches/logs rather than successful badges.

| #168 requirement | Executable implementation | Meaningful verification |
|---|---|---|
| Typed real adapter lifecycle | `physics_backends.py` adapters and typed records | actual prepare/simulate/bake/inspect/verify/export and unmodified-owner checks |
| Trusted Blender worker/version | package-owned `physics_blender_worker.py`, factory state, disabled autoexec, exact build | actual pinned bake/reopen/render; missing/version/worker-job rejection |
| Categories/shapes/readiness | `probe(smoke=False/True)` and per-category states | both dynamic/static primitive profiles on each installed backend |
| Optional DIRECT lifecycle | isolated `physics_pybullet_worker.py`, explicit connect/finally-disconnect | actual gravity/contact/step/cache/export, plus actual empty interpreter unavailable result |
| No false success on failure | required complete outputs, strict state/receipt observations | real crash, timeout, cancellation, occupied OS lock and resource rejection; mocked zero exit only proves missing-output failure |
| Source/cache integrity | native scene/geometry owners, immutable snapshots, descriptor reads, exclusive publication | wrong bytes, links/FIFO/traversal, changed jobs, cache tampering, new/dangling/racing destination preservation |
| Numerical evidence | actual output samples | independent free-fall/semi-implicit oracle, gravity-axis control, floor response and native cache-consumption control |
| Preserve legacy boundaries | new optional modules/workflow; shared owners unchanged | actual empty-environment stdlib import; existing compatibility/schema gates on integrated candidate |

Local/CI results and exact source/dependency hashes belong in the retained
validation receipt for the final reviewed commit. Intermediate development runs
with sibling-branch imports are not final committed-tree evidence.
