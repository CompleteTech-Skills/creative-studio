# Native liquid engineering profile

`python scripts/physics_liquid.py demo NEW_DIRECTORY --blender /path/to/blender`
executes the pinned Blender 4.5.3 LTS build's actual Mantaflow liquid solver,
saves its native project and caches, reopens the project in another process,
and compares all output frames with the original evaluated geometry and an
independent gzip BOBJ mesh decoder. `verify CACHE_DIRECTORY` checks the full
artifact inventory, source identities and those retained comparisons without
running Blender. Each worker report records SHA-256 digests of its canonical
job, mesh sample file and each review PNG it rendered. Both jobs include the
Scene3D project path and a digest of every admitted source path, byte count
and file hash, including the project itself. Verification rebuilds that
inventory from the retained inputs. The bake report also
records a digest for every OpenVDB file and compressed BOBJ mesh. Verification
checks the exact sets of frames and the retained bytes against these reports.
Motion checks use decoded surfaces, so changing gzip metadata cannot establish
movement. All maps use zero-based output frames, so frame 0 refers to
`fluid_data_0001.vdb`, `fluid_mesh_0001.bobj.gz` and
`frame-0000.png` or `replay-frame-0000.png`. The bake worker also hashes
`scene.blend` after the final save. The host checks that digest before
launching the reopen worker and again during offline verification.
The project saves `//renders/frame-` as its render destination. The reopen
worker checks this path before writing replay images.
OpenVDB checks cover the archive header, grid descriptors, metadata bounds
and data ranges. Voxel buffers are not decoded.
Hashes establish integrity, not authenticated provenance.

This separate adapter admits one unrotated cubic water domain with 8–64 cells
per side, 2–64 zero-origin output frames, actual sphere/box source meshes,
static obstacles, or authored translating kinematic obstacles.

All passive obstacles, including moving ones, share one `collision_distance`.
Their materials require `density` of 1000, `static_friction` and
`dynamic_friction` of 0.5 each, and zero `restitution`, `linear_damping`,
`angular_damping` and `collision_margin`. These fixed values keep the world
compatible with the engineering fixture. The worker sets only the effector's
surface distance. Mantaflow does not apply Bullet contact coefficients here.
Simulation and offline verification reject overrides on obstacle materials.

Both flow modes require `emission_end_frame`. With `INFLOW`, emission starts
at output frame 0 and stops before `emission_end_frame`, which must be between
1 and the last output frame index, inclusive. With `GEOMETRY`, the source
seeds liquid only at frame 0, so `emission_end_frame` must be 1.

The adapter records native adaptive CFL timing separately from the common
world output interval.
Verification requires the bake report to describe that clock, one-way
obstacle coupling and the lack of a mass conservation guarantee.
The step budget must cover every baked frame at the maximum native substep count.
Density is fixed at normalized water settings; viscosity, initial inlet
velocity, emission interval and explicit domain boundaries have bounded
settings. Spray, foam, bubbles, dynamic rigid-fluid feedback, external force
fields and solver continuation are rejected or unavailable. It does not
advertise these capabilities through the rigid-body backend.

Before baking and after reopening, the worker records the original domain
cube's eight local vertices and its world matrix at Blender frame 1.
Verification checks both measurements against the requested cube in Blender
coordinates at float32 precision. This checks the size and center independently
of the normalized BOBJ positions.

The engineering fixture pours water into a simple container. The native solver
generates the liquid surface. The `--moving` option adds a paddle with an
authored motion clip. At bake time and after reopening, the worker reads
the evaluated world matrices and local meshes of all inlets and obstacles
at Blender frame 1. Both reports include a digest for each object's local
vertices and triangle indices. Verification rounds the admitted coordinates
to Blender's float32 precision and checks both sets of digests, preserving
vertex order and triangle winding. It converts the admitted poses to
matrices and checks them against the worker's Y-up measurements at output
frame 0. For moving obstacles the first motion key must match that pose.
The worker also reads each obstacle's location curves. Verification compares
the key values, frame times and interpolation with the source clip in
Blender coordinates and time.
Static obstacles must have no location curves.

Three original and reopened PNG frames support visual inspection. When liquid
entirely leaves an open domain, Blender may expose the domain cage as evaluated
geometry. For an empty BOBJ the worker accepts only an empty mesh or a match
to the original domain cube's coordinates and triangles. Any other surface
fails the run. Both review passes hide the cage on empty frames and show
the domain on frames with liquid. A uniform PNG is allowed only when the
verified surface is empty and no obstacle is visible. Inlets and the
`front` and `right` walls are hidden for review.
Verification compares complete meshes before excluding zero-area
faces and unused vertices from surface measurements and both motion checks.

Jobs stage into an exclusive temporary destination and publish only after all
checks pass. Existing destinations are preserved. Source closure, cache files,
PNG dimensions, finite topology, resources and native version are checked.
Execution requires Linux procfs with descriptor paths accessible to Blender; it fails closed when the pinned workspace is inaccessible.
The process owner enforces deadlines, memory/output limits and cancellation.
Both runs must report a measured peak RSS within budget and finish within
one shared deadline. The cache manifest counts toward storage totals and must
also fit the per-file limit.
On POSIX, SIGTERM, SIGHUP and Ctrl+C stop the CLI worker and remove temporary
workspaces. The command exits by the original signal. Library callers retain
their own signal handlers.

## Acceptance status

The implementation is a bounded increment toward issue #180. Native bake,
reopen, mesh decode, evolving geometry and parameter-sensitive fixtures are
covered by opt-in `test_rig_physics_liquid*.py` tests. Run with
`HATCH_PHYSICS_BACKEND_TEST=1` and `HATCH_BLENDER` set to the pinned executable.
Unavailable Blender is an explicit failure, never simulated evidence.

Mass conservation, production liquid appearance, robust splashes, secondary
particles, two-way coupling, arbitrary complex moving obstacles and the full
Physics Laboratory remain unverified or unsupported. Signed surface volume is
a diagnostic and is not a certified mass-conservation measurement. No parent
Physics issue is closed by this profile.
