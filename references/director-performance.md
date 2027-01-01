# Native laboratory performance adapter

`director_scene.build_performance(asset_root, destination, blender=...)` extends
the immutable procedural assets from `director_assets.build_assets` into a
bounded five-second performance. The source directory is copied through bounded
regular-file reads, and original GLB hashes remain bound to their identities.
The two native rig writer-lock files are coordination state and are omitted
from the immutable asset copy. The builder checks the recorded payload
inventory (excluding those locks) and matches each native source digest to its
actor GLB. Both the builder and standalone binder check each working rig's
fixture flag, origin and geometry digest against the verified actor identity.
They also compare positions, triangles, mesh metadata, material assignments,
vertex attributes, morph deltas, default weights, embedded images, textures,
samplers and extension declarations with the decoded source GLB.
Each procedural asset identity and each native rig identity must explicitly
record that the artwork is unapproved. The asset receipt must also set
`production_approved` to `false` before either operation can proceed.
Before authoring or binding, they export the working actor without clips and
compare its node hierarchy, joint assignments, weights and inverse bind matrices
with the sealed rigged GLB at export precision. Saving a weight edit and
regenerating the animated GLB cannot override that check.
Before authoring either robot, the builder also compares the source rig
signature with the one in its sealed rigged GLB. This catches controller
edits even when the asset inventory has been refreshed. The standalone
binder verifies the edited rig against its own animated export.
They check the separate identities, identity hashes, sealed manifests,
license and registered library payloads before assigning
fixture provenance. The builder recreates the library under `assets/` from the
four verified manifests and their payloads, excluding unrelated files and
database entries. Animation is saved and
bound from separate `rig-aster/` and `rig-moss/` working copies.
The portable project includes each active rig manifest, its identity and the
payloads and review evidence they reference. Unreferenced working files stay
out of the project.
Every copied payload uses the shared reader's
64 MiB per-file bound; the complete snapshot remains limited to 256 MiB.
The destination must be new. Both publishers pin the destination parent
and use an exclusive rename of a private payload. On POSIX, the native tools
work in a protected temporary directory and each file is copied and verified
through directory descriptors. Windows holds the payload by handle. Cleanup
leaves the empty outer staging directory in place because another process
could have reused its name.

Aster and Moss use the existing native humanoid rigs, skinning, quaternion
math, pose clips, forward kinematics and inverse kinematics. Their head and
arm channels are independently authored. Aster reaches a tabletop key and
lifts it. Moss faces the console, turns its head and raises its left arm.
From frame 96 through the final boundary the shoulder-to-wrist direction
aims at the center of the screen. At all 121 frame boundaries, the builder
evaluates Aster's clip with live constraints. The right hand must be less
than one centimeter from its target and within 0.00001 radians of its
authored orientation. This does not claim
a general-purpose grasp, collision solver or human-approved acting.

Aster raises and turns the wrist before reaching over the bench. The key rests
flat on the tabletop until frame 72. From pickup onward it follows a fixed
offset from Aster's native `hand.right` transform, with its upper face against
the finger pads. Ownership is
explicitly absent before pickup and assigned to Aster afterward. No ownership
handoff between characters is claimed. The key transform is sampled from the
actual rig and converted to root-local tracks for Scene3D playback.

The canonical Scene3D base hierarchy supplies actor placement, two perspective
cameras and two lights. Native rig evaluation supplies skeletal animation and
skinned vertices. These authorities remain separate: the adapter does not add
a competing general scene graph or animation engine. Camera cuts select the
wide view before frame 60 and the investigation view afterward. The native
framing check uses the selected scene camera’s Camera3D projection and near/far
clip planes, while preserving the scene’s output dimensions. It evaluates the
verified robot meshes and key mesh in world space at each of the 120 displayed
frames; the key mesh is transformed by that frame’s evaluated `key_matrix`.
Geometry is streamed per frame so the full performance does not need to be
resident in memory. The existing reopened-sample measurements remain in the
report, alongside a compact summary of the tightest framing margin and its
frame.

A passing frustum check establishes that tested mesh vertices lie within the
camera’s projection and clip interval at the checked frames. It does not
establish visibility through occlusion, a readable silhouette, composition
quality, focus, lighting quality or artistic approval. The check also does not
validate rendered pixels. Blender execution, reopened sample selection,
rendering and artistic approval remain separate steps.

Every actor has one full five-second native clip and two exact 2.5-second
segments. The Scene3D shot bindings use the segments in their own local time:
`*-establish` and `*-discovery`. This prevents a second shot from replaying the
first half of the motion. Frame120 is the terminal boundary and is not a
rendered frame.

Before publishing the Scene3D project, the binder decodes each actor's animated
GLB and checks its clip inventory against the staged native rig. It reproduces
the GLB in the original clip order using the native exporter and compares the
file hashes. This fixture requires the exact native export, including its rig
identity, source digest, geometry, skinning and animation channels. Regenerate
the GLB from the saved working rig after editing animation. The binder checks timing
and compares each shot pose with the full clip using live contacts and
constraints at every frame boundary,
including both sides of the cut. Pickup and subsequent key motion must match
the bound discovery hand.

The fixed Blender worker imports actual animated GLBs, preserves native
armatures and actions, adds the real laboratory and prop meshes, authors the
prop action, cameras and lights, and saves an editable `.blend`. A separate
Blender process reopens it with automatic script execution disabled. Its
samples must include both robots, every native mesh, both cameras and lights,
and the prop. Robot vertices must match native skinning in canonical meters. Each
laboratory component must match its staged GLB identity and world vertices.
Prop samples and selected cameras must match independently. Both area lights
aim at the wide camera's target between the robots. The adapter checks each
reopened light's world position, local −Z direction in world space, energy
and color against the canonical scene.
Numerical consistency does not establish artistic approval.

`performance.json` retains hashes, measured comparisons and explicit unreviewed
status. Published jobs use paths relative to the performance directory.
Live jobs stay private. Logs retain the operation and exit code only, since
Blender console output may contain local paths.
The Scene3D project adapter supplies relative, hash-locked runtime files for
rendering. Binding the four fixtures marks the generated scene as a fixture
and preserves the input bytes in `source-scene.json`. The bound scene keeps
the supplied attribution and license. When a native actor replaces an imported
mesh, the old mesh source, component selection and material overrides remain
only in the captured scene.

The project and key tracks record the captured scene's hash, attribution and
license. Long terms that exceed the available space are referenced in full
through `source-scene.json`. The project records both rigs and their clips.
The key tracks record Aster's rig and clips, which determine the hand motion.
The fixture licenses cover the registered geometry. Rights to the generated
scene layout, motion, animated actors and combined project remain undetermined.
The shared Render3D owner handles frame rendering and film encoding later.
