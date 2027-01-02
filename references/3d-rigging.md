# Genuine 3D rigging and skeletal animation

Hatch 3D v1 is an optional local Python engine for actual triangle meshes, hierarchical skeletons, normalized skin weights, poses, animation clips and editable authoring files. Its contracts are separate from the Codex sprite atlas, character decomposition and production scene formats. Existing nine-state Codex timing, `pet.json`, `spritesheet.webp`, profiles V1/V2 and the 416-state catalog retain their original contracts.

## Install and inspect

Use Python 3.12 for the tested dependency set. Install ordinary Hatch dependencies first, then the optional 3D requirements:

```bash
python -m pip install "Pillow>=10.1" -r requirements-rig.txt
python scripts/rig.py doctor
python scripts/hatch.py capabilities
python scripts/rig.py templates list
```

For independent verification and browser tests:

```bash
python -m pip install -r requirements-rig-test.txt
python -m playwright install chromium
npm ci --ignore-scripts --prefix tools/rig
export HATCH_BLENDER=/absolute/path/to/blender-4.5.3-linux-x64/blender
```

The offline review renderer vendors Three.js 0.180.0, with its MIT license and file hashes, under `assets/rig-viewer/vendor`. It makes no CDN request. The optional Khronos validator is pinned to `2.0.0-dev.3.10`. Blender 4.5.3 LTS is the tested authoring application; the checksum and reproducible installation are in [the optional tools guide](../tools/rig/README.md). A CPU is sufficient. Ordinary 2D commands neither import NumPy/jsonschema nor require Blender or WebGL.

## Coordinate, time and identity contract

| Property | Native convention |
| --- | --- |
| Handedness and axes | Right-handed; +X right, +Y up, +Z forward |
| Units | Meters; import scale is explicit and retained |
| Rotation | Radians; unit quaternions ordered X, Y, Z, W |
| Transform composition | Column vectors; local TRS; `world = parent_world × local` |
| Bone orientation | Authored bones use local +Y from head to tail; imported joint orientation is preserved |
| Matrices | Python row-indexed arrays representing column-vector transforms; glTF buffers use column-major MAT4 order |
| Animation | Seconds; per-clip integer FPS is an authoring/bake rate |
| Pose values | Absolute local TRS overrides; omitted properties use rest values |
| Pose `rig_version` | The skeleton version, so weight-only revisions do not invalidate poses |
| Blender conversion | `(x, y, z)` becomes `(x, -z, y)`; a proper +90° X rotation |

Immutable example fixtures and retained validation evidence preserve their authoritative Git bytes across checkouts, including with `core.autocrlf=true`. Source-bound test programs and the existing frozen playback/catalog compatibility files use LF on every platform, as existing script sources already do. This Git attribute policy prevents line-ending conversion from invalidating retained hashes; it does not rewrite original blobs or change historical test/review claims.

Shared JSON ingestion bounds document size in encoded bytes and nesting, rejects duplicate keys and nonfinite numbers, and reports decoder failures as structured `RIG_JSON` errors. This includes the interpreter's decimal-integer conversion limit; it does not disable or raise that resource limit. String payloads count UTF-8 bytes in bounded chunks before parsing, matching byte-payload admission without allocating a full encoded copy. Invalid raw Unicode encoding produces `RIG_JSON`; JSON escape spelling retains its prior parsing semantics. Existing specific duplicate-key, nonfinite, nesting and size diagnostic codes remain distinct. Invalid input is rejected before a CLI configuration/correction operation persists state.

Transforms must be finite and nonsingular. The skeletal core rejects rest shear and reflections. Apply those transforms in an editor first. When a skeleton fails because of rounding, the importer can average near-uniform bone scales while preserving rest joint positions. For example, Blender can write `1.0000235` on one axis and `1.0` on another, producing slight shear at a rotated child bone. The repair applies a relative limit of `1e-4` to rest scales, scale keys and cubic control points. It can also average an entire cubic segment when subdivision proves the evaluated curve stays within that limit. The import report warns when this repair is applied.

Child translation curves are converted to the repaired parent frame. The importer bounds joint displacement over each clip using both the transformed curves and the rest offsets used by unkeyed joints. It adds displacement along the hierarchy and refuses a repair with `RIG_SHEAR` if the bound can exceed `1e-4` meters at any joint. The repair also bounds world-axis drift to `5e-4` and requires the animated axes to stay within the decomposition shear tolerance, including between keys. These bounds can refuse a repair when ancestor scales stretch different axes or when the source clip relies on those scales canceling. Skeletons that pass the original rest validation follow the existing import path.

Static reflected geometry is baked with corrected winding. Original files are copied byte for byte and hash checked. `identity.json` locks the source identity, origin, fixture classification and import scale. Its complete version-1 shape and field types are validated independently of its hash. New records store the import scale as a number greater than zero and at most 10,000. Historical records with JSON `true` for unit scale remain readable under their original byte hashes. An imported procedural fixture stays a fixture when exported and reimported.

glTF node admission retains the existing `abs(det(linear)) > 1e-12` admission,
and additionally admits smaller determinants when the determinant after dividing
each column by its largest absolute component exceeds `1e-12` in absolute value.
This extends admission to well-conditioned small unit conversions without
narrowing existing static shear or anisotropy support. It does not establish a
new scale-invariant conditioning policy for previously accepted transforms.
Zero axes and newly admitted almost dependent directions remain rejected.
The complete inverse must remain finite in float64. Extreme scales whose raw determinant underflows or
overflows, or whose inverse directions exceed the float64 squared-normalization
budget, fail with `RIG_GLTF_NUMERIC_RANGE` before importing mesh data. The latter
bound is `max(abs(inverse_linear)) <= sqrt(float64_max)/6`; a unit direction's
squared transformed length is bounded by 27 times that maximum component squared.
This is a representability limit, not a declaration of mathematical singularity.
The same checks cover accumulated hierarchy transforms and the explicit import
unit conversion, before decoding geometry or creating a rig run. Scene-graph
callers still receive the original, unscaled source-world matrices.
Static reflections and shear retain their existing
import behavior; this does not relax the skeletal rest-transform rules above.

The canonical definitions live in `scripts/rig_contracts.py`. Generated Draft 2020-12 schemas under `profiles/rig*.schema.json` cover rigs, templates, clips, poses, retarget profiles, corrections, reviews, jobs and export receipts. Nested definitions cover skeletons, bones, skin bindings and controllers. JSON Schema checks structure and field types; the runtime also checks reference graphs, unit quaternions, bind reconstruction, source hashes and safe local resource paths. See the [contract acceptance audit](rig-contracts-acceptance.md) for the current compatibility baseline and requirement-to-test mapping.

Helmets, armor, garments and props that several characters share use the separate [wardrobe contracts](wardrobe-contracts.md). They describe how an item sits on a reference bone and which items a rig wears.

## Import, analyze, fit and bind

```bash
python scripts/rig.py import --model input/character.glb --run-dir output/character --id character
python scripts/rig.py analyze --run-dir output/character
python scripts/rig.py auto --run-dir output/character --template humanoid
python scripts/rig.py inspect --run-dir output/character
python scripts/rig.py weights --run-dir output/character --method auto
python scripts/rig.py validate --run-dir output/character
python scripts/rig.py test-motion --run-dir output/character
```

GLB/glTF import handles real mesh primitives and scene instances, local or embedded buffers, interleaved and sparse accessors, PNG/JPEG textures, material references, UVs, normals, tangents, morph deltas/default weights, compatible skins and animation channels. The importer preserves an existing compatible skeleton. `auto` reports preservation instead of replacing it; replacement needs `--replace`. Unsupported required extensions, inconsistent bind shapes and missing dependencies fail with actionable errors.

Use a new, nonexistent run destination. Import captures and decodes a private exact-byte source closure, builds and reopens the complete run in a sibling staging directory, then publishes it with an exclusive rename. Changing the original source after capture cannot change the retained source or its provenance. Failure before publication leaves no partial run, and an existing or racing destination is preserved, including an empty directory. The persistent sibling writer-lock file is retained for safe future locking.

When static glTF node transforms are baked into canonical geometry, normals use the inverse transpose while tangent XYZ uses the forward linear transform. Base vectors are normalized, and their morph deltas use the same per-vertex normalization denominator, preserving the direction of the transformed base plus weighted deltas. Reflections retain the existing triangle-winding correction and invert tangent handedness. This assumes an authored valid normal/tangent basis; the importer does not infer UV tangents or repair artistic shading. Direction morphs require their corresponding base attribute, and zero-length direction attributes are rejected. Original source bytes remain unchanged. These attribute checks do not establish renderer or skinned shading equivalence; independent rendering remains a separate gate.

Import refuses a model whose files or folders have names that differ only in letter case or Unicode form, such as `Skin` beside `skin/base.png`, or `Textures/a.png` beside `textures/b.png`. They can be one name on Windows or macOS, so the retained copy could lose a file or stop loading on another system. The `RIG_PATH` error gives both names; use one spelling in the model and on disk. This also applies on Windows and macOS when a model spells one folder in two ways.

OBJ import handles groups, materials, per-corner attributes, negative indices and planar concave polygons through deterministic ear clipping. It converts bottom-left OBJ UVs to glTF texture coordinates. Self-crossing/nonplanar polygons and partial per-face UV/normal data need explicit source repair. MTL support covers diffuse color, opacity and local PNG/JPEG diffuse textures; bake advanced MTL shader/texture options in an editor. OBJ has no skin or animation data to recover.

Blender input uses a trusted fixed worker with `--background --factory-startup --disable-autoexec`. Make linked libraries local and pack external images before portable import. The original `.blend` remains the source; decoded geometry is derived data. A manifest never supplies executable Python.

Templates are versioned JSON under `rig-templates/`: humanoid, quadruped, winged-creature, robotic and custom. The winged fixture has six legs, a tail and two articulated wings. Templates compose through validated inheritance; duplicate IDs/roles and inheritance cycles fail. Inheritance is bounded to 32 levels and 256 document visits, and the combined result must satisfy the same array limits as a standalone template (including 256 bones). Dictionary inputs to `generate_skeleton` receive the same strict contract validation as template files; preserving an existing skeleton validates it before returning it. The custom template provides a root for explicitly authored anatomy, not a guessed complete animal.

Automatic fitting prioritizes an existing rig, approved source-bound 3D landmarks, labelled mesh region centerlines, then measured bounds. Geometry analysis reports connectivity, bounds, surface area, PCA axes, symmetry evidence and uncertainty. Bounds/PCA do not establish species or anatomical correctness. Uncertain placement remains `needs-correction` until resolved.

Provide landmarks with `auto --landmarks landmarks.json`:

```json
{
  "source_sha256": "64-character hash of the original model",
  "landmarks": {
    "head": {
      "head": [0, 1.63, 0], "tail": [0, 1.94, 0],
      "approved": true, "source": "human-landmark", "confidence": 1,
      "reference": "Reviewed 3D joint placement"
    }
  }
}
```

Semantic mesh region IDs can come from imported `hatchRegion` extras or a `weights --regions` JSON mapping of mesh ID to allowed deform-bone IDs. These are explicit 3D annotations. A 2D mask or image decomposition does not supply hidden 3D geometry, depth, a joint position or approval.

glTF allows any JSON value in `extras`. Where a file has text, a list, `null` or a number in the place of a Hatch record (`hatchSource`, `hatchRig`, `hatchBone`) or of the whole `extras`, the import goes on as if that record were not there. Bones, meshes and morph targets without a name then get a generic one. A model is a test fixture when `hatchSource` or `hatchRig` is an object that says so, whatever the other one holds.

The primary weight method diffuses segment-distance seeds over actual mesh adjacency, then prunes and normalizes influences. Segmented regions constrain candidate bones. Rigid weighting serves mechanical parts. Large or unsuitable diffusion workloads use a recorded bounded distance fallback. Manual vertex locks survive regeneration. Four influences are the portable viewer profile; native data and glTF also support an explicitly configured eight-influence profile, which requires a compatible external consumer.

## Correct and version a rig

`rig.json` is the active manifest. Geometry/weights/clips live in immutable content-addressed files. Previous manifests and correction documents remain under `rig/revisions` and `rig/corrections`. Every mutation promotes the final manifest atomically after dependent files are written. A failed promotion leaves the prior active revision usable.

The correction envelope is strict and contains `rig_id`, `rig_version`, `expected_sha256`, author, reason, timestamp and ordered edits. Supported edits cover bone add/remove/update/rename/reparent, limits and IK chains, sockets, facial controllers/expressions, weights and template replacement. Bone corrections advance the skeleton version and invalidate animations, state mappings, validation and review. Role-only corrections preserve authored rest transforms and active skin bindings. Rebind after adding, removing, renaming or reparenting bones, changing endpoints, roll, mirror links or deform flags, or replacing the template. Previous revisions retain their files. Weight changes retain compatible channels but invalidate deformation evidence and review.

If a corrected child frame would require shear under an unevenly scaled parent, the correction resets that parent's world scale to one while keeping its position and orientation. It recalculates the local transforms of all the parent's children so each keeps its intended world frame.

```bash
python scripts/rig.py review-ui --run-dir output/character --destination output/review
python -m http.server 8765 --bind 127.0.0.1 --directory output/review
python scripts/rig.py review-apply --run-dir output/character --receipt rig-correction.json
python scripts/rig.py weights --run-dir output/character --method auto
```

Before a correction writes history or a revision, it validates every declared IK chain against the corrected skeleton using the same declaration checks as validation/export. Missing or repeated bones, disconnected hierarchy, non-unit orientation and evaluated rest segments at or below `1e-8` meters are rejected. Rejection preserves the active manifest, immutable assets, correction history and caller's rig. The operation dispatcher retains a failed-job diagnostic separately; it does not promote a correction. Valid skeleton edits can still invalidate skins and animation, and need not pass animation-readiness validation before saving.

For a bend, edit one endpoint and leave **Translate bone** unchecked. The viewer omits unchanged endpoints by default. For a translation, apply the same offset to the head and tail and check **Translate bone**. The viewer exports both endpoints, using the original position for any omitted endpoint. This lets the correction preserve the authored orientation even when rounding leaves one endpoint unchanged.

The viewer downloads a correction bound to the current revision. A later edit makes that correction stale. `bone-edit --bone ID --file fields.json --author NAME --reason TEXT` creates the same bound operation from CLI fields. Use `weights-inspect --mesh ID --vertex N`; JSON weight edits can assign normalized weights, smooth, copy, explicitly mirror reviewed vertex pairs, lock or unlock vertices. Mirroring never silently invents symmetry.

## Pose, IK, face and objects

FK evaluates parent-to-child TRS without mutating the rest pose. Analytical two-bone IK uses a pole target; FABRIK handles longer chains. Both measure the actual evaluated endpoint, handle unreachable targets and obey bounded iterations. Constraints include hinges, swing/twist, ball limits, locked rotation axes, translation limits, aiming and transform copying, with dependency-cycle rejection.

Hinge and swing/twist limits are rest-relative radians in the ordered range
`[-pi, pi]`; angular endpoints outside it are rejected, including ranges such
as 0 to 270 degrees. A quaternion pose does not encode extra revolutions. An
allowed twist stays within the range, including the equivalent +pi and -pi
orientations. An outside twist uses the nearest endpoint around the circle. If
both endpoints are equally distant (within floating-point precision), the
ordinary clamp of the signed angle in `[-pi, pi)` chooses the endpoint: the
minimum if the signed angle is below the range, otherwise the maximum. Baking
and default GLB/glTF export reject a sampled rotation interval when its linear
quaternion interpolation would leave a twist limit; adjust the clip or bake rate.

Structural validation checks every declared IK chain, even when no clip or contact uses it. Chain IDs must be unique, bone references must exist, the ordered bones must follow direct parent relationships, and an optional target orientation must be a valid unit quaternion. Every evaluated rest-pose segment between consecutive joint origins must be strictly longer than `1e-8` meters, matching the existing solver threshold; positive authored bone head-to-tail lengths alone do not establish this separation. Both two-bone and FABRIK solvers also enforce that same length guard on the supplied runtime pose. GLB/glTF export runs declaration checks before writing output; Blender export uses that same validated native export boundary.

```bash
python scripts/rig.py pose --run-dir output/character --clip wave --time 0.75 --destination output/wave-pose.json
python scripts/rig.py solve-ik --run-dir output/character --chain arm.right --target 0.35 1.25 0.45 --destination output/reach.json
```

The programmatic facial layer mixes authored morph/bone expressions with explicit intensities and incompatibilities, resets to neutral, and aims existing eye joints with vergence and optional head follow. Finger controls articulate existing segmented finger bones. Tail and wing controls use bounded deterministic parameters; secondary tail motion uses an explicit seed. Missing anatomy raises an unavailable-capability error.

`facial-controls --run-dir RUN` reports availability for neutral, smile, sadness, anger, surprise, fear, squint, blink, independent winks, brows, jaw and mouth-corner controls, plus the 15-symbol viseme vocabulary `sil PP FF TH DD kk CH SS nn RR aa E ih oh ou`. Only existing labelled morphs are mapped; the report explicitly identifies unavailable controls. Author actual targets with `create_morph_target` / `edit_morph_target`, or a `morph` correction containing exact topology-matched deltas/positions. A target-count change invalidates affected weight-animation channels. Qualified expression keys such as `eye-white-left::blink` provide independent left/right control. Resetting expressions clears their controlled morphs/bones; `reset=False` applies a partial overlay. Passing `None` to `gaze_at` releases gaze back to neutral.

Sockets use actual evaluated bone transforms and local offsets. Object-relative grasping solves both endpoint position and orientation while accounting for the hand socket. Attach/detach can preserve world position. A handoff requires the current owner and measured world-space contact with the destination hand. Ownership is single-valued; a claimed contact never moves an unrelated prop implicitly.

## Clips, layering, contacts and retargeting

Animation clips contain real translation/rotation/scale/morph channels, ordered keys, duration, loop/interrupt metadata, events, contact intervals, root-motion policy and provenance. LINEAR rotations use SLERP. STEP holds the prior value. CUBICSPLINE uses Hermite tangents and normalizes interpolated rotations. Exact keys and held rotations preserve their stored components. A cubic rotation holds when its keys match after sign selection and both tangents for the segment are zero. Imported rotations and saved tracks predating the sign policy preserve authored signs (`rotation_signs: authored`). New native cubic rotations default to `rotation_signs: aligned`. They align negative-dot keys unless that would make the segment degenerate. Keys with a nonnegative dot product, including exactly orthogonal keys, keep their signs. Clip validation checks every aligned segment, including those between rig samples. Validation and playback reject a segment if no permitted sign choice keeps the quaternion norm above the safety threshold throughout it. Export writes matching signs for keys and both tangents. It refuses cubic rotation tracks when it cannot bound rotation error to 0.0001 radians across the full track at matching sample times, including float32 accessor rounding, changes to key times and the bundled Three.js cubic interpolant’s arithmetic. Negative/nonfinite times, duplicate channels, invalid joints and overlapping contradictory contact targets fail.

When you reimport a clip with `animate --file`, it keeps the current rig’s authored signs if the entire clip matches after filling in missing sign markers as `authored`. Other unmarked files, including standalone clips and edited copies, use `aligned`. Set `rotation_signs` explicitly on each cubic rotation track to choose its policy when moving clips between rigs.

`animate --file clip.json` imports the native contract, or accepts `{id, keyframes:[{time,pose}], fps, loop, contacts, events}` authoring data. `animation-import --source file.glb` imports compatible named channels. `animation-bake --clip NAME` evaluates controls into ordinary channels. Unconstrained STEP/cubic clips retain exact interpolation. Constrained STEP clips require explicit stepped authoring instead of silently becoming linear. Baked continuous channels are resampled at the declared FPS; comparisons measure the approximation.

The Python API supports masked pose layers, additive rest-relative deltas, morph mixing and aligned crossfades. Embedded root motion can accumulate between loops. World-space foot/paw contacts re-solve IK through stance intervals; contact and release events remain in the native clip. Each contact takes the chain's stored pole along with the character: the pole keeps its rest-pose place relative to the skeleton root through the root's travel, turn and scale, so knees and elbows keep their bend while joint and target positions remain representable. When the chain starts at the skeleton root, the pole follows only root translation, because the solver turns that root as part of the limb. A clip that leaves the root at rest uses the stored pole unchanged. Travel or turning keyed on another bone, such as the pelvis, does not move the pole. Clips made before contacts carried the pole keep their foot and hand targets, but a knee or elbow can shift by a few centimeters while the root is away from rest. Regenerate exports and build a fresh review viewer before comparing them with live playback; an unchanged rig hash does not mark older baked motion as stale. A direct `solve_ik` call still reads the stored pole, and an explicit `pole=`, as a fixed world point. To match live contacts, pass `contact_pose=pose` using the pose before any contacts were solved. This keeps small pole offsets relative to the root during the solve. An exported GLB contains the resulting baked motion, not live contact solvers.

```bash
python scripts/rig.py retarget --source output/source-character --run-dir output/target-character --clip walk
python scripts/rig.py render --run-dir output/target-character --clip walk-retargeted --time 0.7 --destination output/retarget.png
```

Retarget profiles bind source/target identities and skeleton versions. Semantic roles map bones; calibrated rest orientations and measured proportions adapt motion. Root scale and limb/local translation adaptations are explicit. Compatible contact chains are re-solved on the target; missing roles are omissions only when partial retargeting was explicitly selected. Cross-archetype retargeting is not automatically considered valid. Inspect deformation and semantic suitability after numerical checks.

## Catalog and optional 2D bridge

```bash
python scripts/rig.py state-map --run-dir output/character --state walking-forward --state waving
python scripts/rig.py state-map --run-dir output/character --pack PACK_ID
python scripts/rig.py export --run-dir output/character --format frames --clip walk --destination output/walk-frames
```

Mapping calls the actual unchanged catalog resolver and anatomy/prop compatibility rules. Definitions with no implemented channels report `requires-animation`; absent anatomy reports `requires-rig-capability`; executable unreviewed recipes report `needs-review`. Priority, interruption, recovery, cancellation and reduced-motion metadata are retained separately. No 3D clip is generated merely because a catalog definition exists. The original `running` state still means task processing.

The transparent frame exporter renders actual evaluated triangles using a fixed shared camera and scene bounds, retains per-frame seconds/duration/source hashes, and provides an animated WebP preview. CPU evidence rendering shades material base colors and supports `MASK` cutouts and `BLEND` transparency on materials with a base-color texture. For textured materials, it multiplies the sampled color and alpha by the material factor and interpolated `COLOR_0` when present. It samples without mipmaps and ignores normal, metallic, roughness and emissive maps, so use Three.js or Blender for texture-complete inspection. The `frames.json` bridge declares derived origin and fixture/review status. Feed selected frames through the existing explicit image/frame import workflow and its normal profile, atlas and review gates. The 3D bridge does not change Codex geometry or automatically grant 2D artwork approval.

## Exports and independent evidence

```bash
python scripts/rig.py export --run-dir output/character --format glb --destination output/character.glb
python scripts/rig.py export-validate --file output/character.glb
python scripts/rig.py export --run-dir output/character --format blender --destination output/character.blend
python scripts/rig.py render --run-dir output/character --engine blender --clip walk --time 0.65 --destination output/blender-walk.png
python scripts/rig.py archive --run-dir output/character --destination output/character.zip
python scripts/rig.py restore --file output/character.zip --destination output/restored-character
```

GLB/glTF exports contain actual skins, JOINTS/WEIGHTS attributes, column-major inverse-bind matrices, parented joint nodes, materials/textures/morph targets and executable channels. Both GLB and embedded-buffer `.gltf` are supported. The latter is self-contained for atomic promotion. IK controls, constraint solvers and contact systems remain native authoring information; the portable export carries evaluated results.

Blender export imports the real animated GLB, retains editable armatures/vertex groups/skin modifiers/materials/shape keys and named action slots, adds target/pole controls and socket definitions, saves `.blend`, then reopens it in a separate process. The adapter compares independently evaluated joint and vertex samples and re-exports a GLB. Baked playback is the default. Enable the armature's `hatch_live_ik` property to edit live target controls. Native limit types and exact socket semantics are retained in the embedded manifest; not every native control has an equivalent Blender authoring constraint. See the explicit limitations before round-tripping authoring controls.

`render --engine blender` produces an actual Cycles CPU render of the evaluated pose through the fixed worker, with transparent alpha, a fitted camera and the imported materials. The Python API `render_blender_preview(rig, destination, clip='walk', times=[0, .65], blend_path=...)` can render multiple samples from an existing saved project with one camera fitted across all samples. It retains each frame's time/hash and the exact `.blend` hash. Dimensions, sample count, estimated scene buffers and subprocess time are bounded. Saved-project changes should be reviewed against their own recorded hash.

The independent checks have separate scopes: Khronos validates glTF semantics; Blender verifies editability and independently evaluated deformation; Three.js loads the file and evaluates real skinned vertices while browser automation exercises playback/overlays. A successful self-import alone is not independent evidence.

`profiles/rig-export.schema.json` is the strict version-1 contract for the receipts returned by `export_gltf` and `export_blender`. Native GLB/glTF receipts retain the output/rig hashes, mesh and channel counts, and `independently_verified: false`; a later independent validator has its own report. The native `joints` count includes every exported skeleton bone/node, including a nondeforming root; it can exceed the union of glTF `skins[].joints`. Blender receipts retain their existing application, armature, action, sample, command and hash fields, and add `schema_version: 1` and `format: "blend"`. The Blender `bones` count measures the actual imported armature. A reopened Blender receipt must contain the numerical comparison and round-trip file evidence. The Python `verify=False` option produces a creation-only receipt with `reopened: false` and no reopen comparison fields. `independent: true` identifies the external Blender reader and does not override that distinction. Schema conformance alone does not establish artifact integrity or artistic approval. Frame manifests and portable archive inventories keep their separate existing contracts.

Native `.glb` exports from `export_gltf` (the default for `rig.py export`) and `export_geometry` can exceed the import size limits because other programs can read the output. When a file is over the default import limit of 256 MiB, or its JSON is over 32 MiB, the native export receipt gains `warnings` with the code that import would report, the size and the limit. Blender exports likewise report a separate warning for each oversized `.blend` and verified `.roundtrip.glb`, naming the file and its actual size. The field is absent otherwise. `rig.py import` and `create_run` never accept more than 256 MiB, so use smaller images or split the model to import it as a run again. Python callers that only need to read the file can pass `load_character_model` a higher `source_bytes`, as in `limits={**DEFAULT_LIMITS, 'source_bytes': 400_000_000}`. The JSON limit is fixed.

## Review UI and visual acceptance

The offline viewer provides orbit/pan/zoom, clip/time/speed/pause/frame stepping, skeleton overlays and bone selection, FK controls, world-space IK target controls, wireframe/material and selected-bone weights, morph sliders, contact/socket markers, comparison GLB loading, JSON pose/correction download and viewport capture. The browser IK editor implements analytical two-bone and bounded FABRIK editing with ball/hinge limits; saved poses are rechecked by the full native constraint engine. Browser looping restarts the displayed root trajectory; the native evaluator supports accumulated root motion.

Visual receipts cover skeleton placement, bone semantics, deformation, joint motion, facial animation, contacts, continuity, identity and interchange. Every dimension needs an explicit verdict and note. Evidence paths/hashes and the core rig hash bind the review. A synthetic test receipt cannot approve the rig. A human/agent review of an engineering fixture can only approve that fixture; it cannot convert the source into production artwork.

## Python API

Add `scripts` to the Python path and import `rig_api` for the stable v1 facade. `Geometry`, `Mesh`, `SkinWeights` and `RigAsset` carry actual NumPy arrays; boundary files use the strict schemas. `RigError.report` is the structured error contract.

```python
from rig_api import load_rig, evaluate_animation, evaluate_deformation, validate_rig

rig = load_rig("examples/rig-3d/humanoid")
evaluated = evaluate_animation(rig, "walk", 0.65)
vertices = evaluate_deformation(rig, evaluated["pose"])
assert vertices["torso"]["positions"].shape[1] == 3
assert validate_rig(rig, require_animation=True)["ok"]
```

The facade exports model import/analysis, templates/skeleton generation, corrections, weights, FK, IK, deformation, animation/layers/blends/baking, retargeting, validation/range testing, rendering, GLB, Blender and portable packaging. Focused modules expose facial controls, sockets/grasps, state mapping and operations. Examples and numerical expectations are executable in `tests/test_rig_*.py`.

## Local HTTP API

```bash
python scripts/rig.py serve --run-dir output/rig-jobs --intake input/models --port 8766
```

The server binds only `127.0.0.1` and prints its local bearer token. Configured tokens must contain 24–4096 printable ASCII characters without whitespace; missing, repeated, malformed or non-ASCII authorization fields return structured `401 RIG_API_AUTH` responses. Send one `Authorization: Bearer TOKEN` field and `Content-Type: application/json`. Cross-origin requests are refused, intake reads stay inside the chosen folder, exports stay inside the selected job, JSON bodies are limited to four MiB, connections time out, and two workers are available. There is no remote/public-server mode.

| Method and route | Behavior |
| --- | --- |
| `POST /v1/rig-jobs` | Import `{model, id?, scale?, fixture?, origin?, attribution?}` from intake |
| `GET /v1/rig-jobs/{id}` | Current status, versions, counts and bounded step journal |
| `POST /v1/rig-jobs/{id}/generate` | Template/landmark skeleton construction |
| `POST .../skin`, `/analyze`, `/validate`, `/test-motion` | Actual core operations |
| `POST .../animate`, `/state-map`, `/configure` | Author channels, select catalog recipes or lower/configure limits |
| `POST .../preview`, `/export` | Local inspection bundle or real mesh/Blender/frame export |
| `GET .../artifacts` | Relative paths, sizes and byte hashes |
| `GET /v1/rigs/{id}` | Strict active rig manifest |
| `PATCH /v1/rigs/{id}` | Apply a complete hash-bound correction envelope |
| `POST /v1/rigs/{id}/pose`, `/solve-ik` | Evaluate a native pose or spatial target |
| `POST .../retarget`, `/review` | Retarget from another local job or apply a bound review receipt |

Unknown mutation fields fail. For HTTP `generate` and template-replacement corrections, use an exact installed canonical template ID such as `humanoid`. The server checks a correction's schema, 1,024-edit ceiling and current rig binding before looking up its templates. One installed catalogue serves all edits in a request. Native execution opens the installed file for each selected ID. Native Python and CLI callers can also select custom files explicitly.

Job status and portable archives record the canonical ID and the operation's `template_source` of `installed`. Resume uses that source to resolve the ID on the current installation. A saved correction contains the submitted object, and its filename is the hash of that object. A stale correction returns 409, missing jobs return 404, unauthenticated requests return 401, and occupied workers return 429.

## Resource limits, jobs and recovery

Defaults: 256 MiB encoded source, 1 GiB dependencies/archive expansion, one million vertices, two million triangles, 256 bones, four influences, 128 morph targets per mesh, 64 clips, 250,000 total authored keys, 120 seconds per clip, 60 FPS, two GiB estimated processing memory, 128 solver iterations, 300 seconds per external/render operation and three attempts for a failed step.

An embedded-buffer `.gltf` holds its images and geometry as base64 inside the JSON, and JSON import is limited to 32 MiB, which leaves room for about 25 MB of data. A larger `.gltf` export is refused with `RIG_LIMIT_JSON` before anything is written, and an existing file at the destination stays as it is. The error gives the size and the limit. If the `.glb` JSON chunk and total file fit the default import size limits, the error suggests exporting to `.glb`, which stores the data outside the JSON. Otherwise, reduce image sizes or split the model into smaller models.

`configure --file limits.json` uses strict bounded overrides. `status` shows active/pending/failed/stale work. `resume` retries failed/interrupted operations within the attempt budget. An OS file lock gives one writer ownership; claims survive in the journal and lock ownership releases after a process crash. Cache identity covers the core rig, parameters, implementation files and retained artifact hashes. Changing a covered input makes prior results stale. Failed exports never count as independent acceptance.

Archive creation requires a new destination and holds the run writer lock. It streams bounded files, checks exact referenced spellings and rejects case or Unicode aliases in every path component, rejects files that change during capture, restores and loads the completed temporary ZIP to verify its actual closure, then publishes exclusively. A pre-existing or racing destination is preserved; only this attempt’s temporary files are removed.

Archive inventory covers every included file, hash and size. Packing and restoration limit paths to 128 components, including the filename. Restoration rejects path escapes, duplicate members, filesystem collisions, links, encrypted/special files, excessive expansion and unexpected/missing members. Legacy case or Unicode aliases can restore where the destination filesystem can hold them. Restoration verifies all bytes in a fresh temporary directory, loads the actual rig, then promotes the directory. A restored fixture is evaluated again by the demonstration gate. Repeated demo verification writes new archives beneath a fresh `packages/verification-*` directory and records those exact relative paths, preserving previously retained packages.

Restore reports `RIG_ARCHIVE_FORMAT` for outer ZIP parsing and decompression
errors detected by the ZIP reader. A truncated stream trailer can go undetected
if the reader returns the complete payload and all integrity checks pass.
Unavailable or unsupported outer codecs report `RIG_ARCHIVE_CODEC`. Stored, deflate, BZIP2
and LZMA outer members remain supported when their Python codecs are available.
Native bundles use the loader's stored/deflate policy. Native ZIP format, read
and decompression failures report `RIG_BINARY`. Metadata parsing and validation
retain their specific diagnostics where applicable, such as `RIG_JSON` for
malformed `metadata.json`. Filesystem and output errors remain distinct. Failed
restores preserve the input and do not publish the destination.

Restoration requires a new destination and rejects destination symlinks, including those with missing targets. If another writer creates that destination before publication, even as an empty directory or symlink, restoration fails, preserves the competing destination, and removes only its own temporary extraction directory.

## Troubleshooting

| Error | Action |
| --- | --- |
| `RIG_DEPENDENCY`, `RIG_BLENDER_MISSING`, `RIG_VALIDATOR_MISSING` | Run `rig doctor`; install only the optional tools needed for that operation |
| `RIG_ANATOMY_UNCERTAIN` / `needs-correction` | Inspect the mesh; provide source-bound landmarks or correct the skeleton |
| `RIG_STALE_CORRECTION`, `RIG_STALE_REVIEW` | Rebase the edit/review on the current version and regenerate covered evidence |
| `RIG_SOURCE_CHANGED`, `RIG_IDENTITY_CHANGED`, `RIG_HASH` | Restore exact retained bytes or import the intentional new source as a new identity/run |
| `RIG_BIND_SHAPE`, unsupported extension, shear/reflection | Decode/apply the source transforms in an editor; preserve the original source alongside the derived input |
| `RIG_MISSING_SKIN`, `RIG_WEIGHT_*` | Bind every mesh, correct references/weights, and regenerate only affected evidence |
| `RIG_IK_SCALE` | Under non-uniform scale, a rotated segment missed its intended length or direction, or the solver encountered a sheared frame. Inspect the reported bone and its ancestors, which can be on a separate branch used by a constraint. Try uniform scale in that hierarchy or adjust the pose to avoid the reported problem |
| `RIG_IK_*`, unreachable/residual report | Correct the chain/pole/limits or move the target inside the actual reachable workspace |
| `RIG_REVIEW_UNCERTAINTY` | Resolve the recorded uncertainty through explicit anatomical corrections |
| `RIG_LIMIT_*`, `RIG_RENDER_BUDGET` | Reduce mesh size, key count, frame dimensions or selected scope |
| `RIG_BUSY`, `RIG_API_BUSY` | Let the current writer finish; use status/resume instead of starting duplicates |
| `RIG_ATTEMPTS` | Correct the failing input/parameters before a new attempt series |

## Reproduce the engineering demonstrations

```bash
python scripts/verify_rig_demos.py --generate --destination output/rig-demos \
  --blender --browser --validator --render --archives
HATCH_RIG_INTEROP_TEST=1 HATCH_RIG_BLENDER_TEST=1 HATCH_RIG_BROWSER_TEST=1 \
  python -m unittest discover -s tests -p 'test_rig_*.py' -v
python scripts/generate_schemas.py --check
python scripts/generate_rig_templates.py --check
```

Generation requires a new destination. Verification can be rerun without `--generate` on an existing set. The retained fixtures, source GLBs, real animation channels, pose sheets, transparent frame sequences, browser screenshots, editable Blender files, independent reports and archive receipts are indexed by `examples/rig-3d/acceptance.json`. Consult [acceptance and limitations](3d-rigging-acceptance.md) before treating any engineering fixture or gate as a production-art approval.

The public production delivery command remains scoped to all existing 2D tests by default (`--tests --test-scope 2d`), so its pinned environment does not need NumPy, pygltflib or Blender. It filters only the new `test_rig_*.py` modules before import and retains strict skip accounting. Use the focused 3D command above and the nine named CI jobs for 3D acceptance. The delivery runner also accepts `--test-scope all` when the complete 3D environment and test flags are enabled; unexpected integration skips still fail that gate.

Weight-edit input validation preserves the original skin on failure. Direct
`edit_weights` calls use the smaller of four and the stored width when the
influence limit is omitted. Explicit limits require an integer from one through
the stored width; larger requests and null fail instead of silently discarding
authored influences. Correction assignments and mirrors cap the profile limit
to that stored width. `copy_weights` requires integer vertex references without
coercing correction sources (booleans are not
vertices). `smooth_weights` requires integer iterations from zero through 64 and
a finite numeric strength from zero through one. These bounded API repairs do
not establish completion of the broader #53 skinning acceptance.

### Authored landmark admission

`rig auto --landmarks FILE` accepts a source-bound object containing exactly
`source_sha256` and `landmarks`. Each bone-keyed landmark requires `head` and
`tail` arrays of three finite JSON numbers and `approved: true`. Numeric strings,
booleans, unknown bone IDs, missing coordinates and unsupported fields fail with
a typed diagnostic. The existing bone contract validates evidence source,
nonempty reference and confidence in `[0, 1]` before the fitter returns a status.
Landmarks take precedence over semantic regions and bounds; geometric sources
or confidence below `0.9` retain an explicit anatomy uncertainty. This validates
supplied annotations; it does not independently establish anatomy approval.

The `test_rig_landmarks.py` regression exercises the real mutation dispatcher,
valid source-bound fitting/reload and rejection with unchanged active manifest,
immutable revisions and original source bytes. It covers the landmark-admission
part of #52; broader import, template composition and native acceptance remain
separate requirements.

## Native texture admission

GLB/glTF and OBJ/MTL texture admission verifies the encoded PNG/JPEG container
and then fully decodes its pixels before publishing imported geometry. A valid
header or `Pillow.verify()` alone is insufficient: a JPEG missing its final EOI
marker or a PNG with invalid compressed scanlines is rejected with
`RIG_TEXTURE_DECODE`. The imported `TextureImage` retains the exact original
encoded bytes; validation neither repairs nor re-encodes damaged sources.
The Model3D consumer retains its public boundary: native texture rejection is
`MODEL3D_MODEL`, while an unavailable strict JPEG verifier is
`MODEL3D_DEPENDENCY`. The nested native diagnostic and corrective instruction
remain available; unrelated resource-limit codes retain their existing behavior.
OBJ source inventories contain the exact canonical source paths, including when
the caller uses a directory alias, and preserve every source byte digest.

PNG admission additionally checks every chunk CRC (including IEND), a complete
zlib stream/footer, and the exact filtered raster size for ordinary and Adam7
interlaced data. This prevents Pillow's silent black-row padding from admitting
an incomplete PNG. Compressed bytes are processed in bounded chunks without
retaining a complete inflated raster.

Only static PNG/JPEG images remain supported. The existing per-image 16,777,216
pixel cap and aggregate decoded-memory estimate apply before pixel allocation
in both native source adapters, as does the encoded byte budget. Pillow bomb
warnings/errors become `RIG_LIMIT_TEXTURE` rather than unstructured exceptions.
The importer never changes Pillow's process-wide safety settings. If a host has
enabled `ImageFile.LOAD_TRUNCATED_IMAGES`, texture import fails closed with
`RIG_TEXTURE_POLICY`; restore the strict host policy before importing textures.
This is structural/source integrity validation, not visual or production-art
approval. Other import, fitting and source-interoperability requirements in
#52/#44/#139 remain separate.

JPEG admission also invokes the pinned warning-aware verifier from
`requirements-rig.txt`, using the remaining aggregate memory allowance. It
rejects the demonstrated Huffman entropy damage that Pillow silently recovers;
missing or untested verifier installations fail with actionable
`RIG_TEXTURE_VERIFIER_UNAVAILABLE`, never a permissive fallback. Ordinary 2D
setup does not install or import this optional dependency. See
[strict JPEG validation](strict-jpeg-validation.md) for limits and codec evidence.

Successful format decoding cannot authenticate original intended pixels. In
particular, arithmetic JPEG permits marker padding that can make a changed
bitstream valid without a decoder warning. Exact preserved bytes and an
independently supplied original SHA-256 remain the separate authenticity gate;
neither codec success nor numerical checks create visual approval or close the
broader #52/#44/#139 packages.

### IK orientation goals and retargeted contacts

An IK endpoint orientation is a world-space goal. Declared joint constraints remain
in force after that goal is applied. The result reports `orientation_residual_rad`
when an orientation was requested, and `null` for position-only solves. A solve is
`converged` only when its positional residual meets the chain's meter tolerance
and its requested orientation is within `1e-5` radians. A reachable position can
therefore have `reachable: true` and `converged: false` when a joint limit prevents
the orientation. Contact and grasp reports retain this angular residual.

FK-to-IK matching accepts fully folded chains whose endpoint coincides with
their root, using the already evaluated first joint position as its matching pole.
A matching pole preserves an already closed authoritative seed and its evaluated
joint transforms and bound geometry. Ordinary matches retain their original
reach-based pole distance. When that reach is at most `1e-6` meters, the matching pole is placed `1e-6`
meters along the same bend direction; a reach-distance pole below the solver's
`1e-8` meter pole-degeneracy cutoff would otherwise be replaced by an arbitrary
axis and move the elbow of a valid near-closed seed. Closure is tested within `1e-9` meters, the matched
endpoint must also meet the chain's residual tolerance, and normalized pole/first
segment directions must differ by at most eight machine epsilons in unit-vector
distance. Comparing the vector difference avoids a dot product rounding a
measurable small pole change to an apparent exact match. A finite pole
direction must exceed `1e-9` meters. An explicitly changed pole reorients a closed
seed's existing shape, including backfolded multisegment chains with degenerate
neighbor axes. At the equal-length two-segment fold, either solver can also
construct the elbow along that pole from an open seed.
For two-segment chains, the matching bend direction is taken from the first joint's measured
perpendicular to the root-to-endpoint direction whenever that perpendicular
exceeds its own first-order rounding, `64*eps*dot(abs(b), s)*(1 + |first segment|/reach)`,
where `b` is that perpendicular's unit direction and each component of `s` is
the largest absolute corresponding coordinate of the root, first joint and
endpoint. Projecting component-wise coordinate uncertainty along the measured
bend prevents a large transverse world translation from concealing a resolved
bend in the other coordinates; the reach factor accounts for endpoint-direction
conditioning. Otherwise the previous degenerate fallback is kept. A valid chain whose
segments exceed the `1e-8` meter validity threshold can have a shorter
perpendicular, which the solver's absolute `1e-8` meter cutoff replaced by an
arbitrary axis. Matching poles are unchanged whenever that perpendicular exceeds
`1e-8` meters; below it, a resolved perpendicular is now used even when shorter
than the `1e-10` floor of ordinary direction normalisation. Chains with more
than two segments retain the previous matching pole: FABRIK steers each joint
around its own neighbor axis, which can differ from the root-to-endpoint axis.
Runtime segment-length checks, joint limits, endpoint orientation, actual
residuals and bounded convergence reporting remain authoritative.

For nonclosed FABRIK chains with a short intermediate neighbor axis, a target
and pole exactly matching the seed can retain that seed when its interior pole
projections agree within a floating-point uncertainty bound. The bound tracks
rounding in each coordinate through the matching pole's projection and
normalization. The alignment test measures the scalar triple product of the
neighbor axis, joint offset and pole offset, with roundoff bounded by the
magnitudes of its individual products. It repeats the test with projected
offsets from both neighbors to reduce cancellation. It also checks the supplied
pole with an integer-scaled determinant of the four original points. This
combines each point's contributions before bounding its rounding error and
allows for cancellation of the two adjacent segments once per axis. Uncertainty
in the first bend alone cannot mask a later mismatch.

FABRIK runs normally if a joint or pole projection is poorly resolved, if
the projected pole could fall below the solver's cutoff, or if the target or
pole was edited. This can move the seed even for equal folds. Otherwise the
solver tries constraints and endpoint orientation on a copy of the seed.
It keeps the result only if it converges. A failed trial, including a pose
error during orientation evaluation, leaves the full iteration budget for a
normal solve from the original seed.

The single-pole contract for unequal nested folds remains an owner design
decision. This safeguard does not guarantee preservation for those cases.

Twelve independent boundary tests exercise ordinary near-folded matching,
small segments at large world translations, both explicit backfolded pole
directions, actual blended skinning, length limits and the native orientation/
constraint pass. They produced four failing methods on the previous candidate
and passed all twelve after the correction on Linux/Python 3.12.14 (1.845s,
exit 0, zero skips). The original thirteen #348 test methods remain unchanged.
This is local numerical evidence; independent review and exact published-head
checks are required before integration.

The shared quaternion-between-directions helper preserves measurable small
angles instead of snapping near-parallel directions to identity. Near opposite
directions it uses the cross-product magnitude and `atan2`, avoiding cancellation
in `1 + dot`; exactly opposite directions retain a stable perpendicular axis.
Both the folded rotation and its ordinary chain-orientation pass use this same
native helper. Four additional independently authored methods cover small pole
changes, near-opposite changes, exact matches and controls at unit and 1,000 m
segment scales, including translated roots. Six subtests failed on published
`f19906ea` despite its 81-test gate passing. The corrected helper passed these
four methods together with the twelve folded boundaries and fourteen native
math tests: 30 tests in 1.165 seconds, exit 0, zero skips. This is synthetic
numerical evidence, not an artistic or production acceptance claim.

Independent re-review of that correction identified cancellation in oblique
near-opposite cross products, including a valid scaled-pole control that had
worked on the earlier source. The negative-dot hemisphere now computes its axis
as `cross(a, a + b)` to avoid subtracting nearly equal products, with a stable
perpendicular fallback only at machine-roundoff scale. Two further independent
methods retain the exact oblique-opposite case and genuine angular differences
of `1e-8` and `1e-12` radians, with a `1e-5` control. All six pole-precision
methods, twelve folded boundaries and fourteen native math tests passed after
this correction: 32 tests in 1.211 seconds, exit 0, zero skips. Earlier failed
cases remain in the gate and in source history.

Ten further independent methods cover explicit positive and negative pole changes
of 1e-6 and 1e-7 radians through both declared and override inputs at 1 m and
1000 m segment lengths. Cartesian joint and actual blended-skin oracles detect
changes hidden by a normalized dot product. Four methods failed on 5e8d6df2
(16 failing subcases); all ten pass with the direct unit-vector comparison,
including exact-match, orientation, joint-limit and runtime-length controls.

Six further independent native methods cover closed squares and rectangles at
large translated roots, including microscopic segments and blended skin. Three
methods failed on `92d5e138` across eight subcases even though its 98-test native
gate passed. Reconstructing each joint from translated rotated positions lost
precision and changed the internal frames. Explicit pole steering now applies
one coherent rotation at the chain root, preserving all descendant local
transforms before the ordinary endpoint and constraint pass. The root's new
local TRS must remain representable. If the shortest pole swing would require
local shear under a scaled parent, a bounded solve checks the remaining twist
freedom about the pole. Pairwise local-column orthogonality produces three
quartic polynomials, with at most twelve candidate roots plus the omitted
half-turn; every candidate is verified against the original matrices. A
representable rigid turn preserves the closed seed, while singular or genuinely
unrepresentable transforms retain the structured transform error. The four independent
fold modules passed all 34 methods after this correction in 0.985 seconds,
exit 0, zero skips. Full corrected gates and fresh review remain required.

Parent stretch symmetries and rigid axis permutations supply directly
representable candidates before the polynomial fallback. Each reconstructed
world turn must still satisfy the independent rigidity check. The pole fit
accounts separately for the representable spacing of the supplied world
positions, so subtraction at a translated origin cannot reject an attainable
turn solely through coordinate rounding. Independent native controls retain
small attainable turns, highly scaled parents, changed local scales and
structured rejection of a nearby direction that would require shear.

Pole admission intersects the candidate's positive ray with the separate
coordinate rounding intervals of the supplied pole and origin. A distant pole
does not borrow uncertainty from a short first segment, and an imprecise X
coordinate cannot conceal a resolved Y/Z mismatch. The first segment comes
from its native local offset before world translation is added. Trial local
transforms below the native scale floor are discarded while other rigid
candidates are checked; the original seed still passes the ordinary native
transform validation. Three preserved independent regressions exercise both
solvers at these distance, translation and near-floor scale boundaries.
For an axial parent, candidate generation also checks the finite intersections
of its rotation circle with the pole's coordinate intervals and their intervening
arcs. Pairwise coordinate ratios give linear sine/cosine equations; this keeps
an attainable azimuth when different world coordinates have different precision.
Bounded normalization makes the folded steering independent of finite pole
distance even when squaring the supplied components would overflow.

Retargeting transforms an authored contact orientation using the endpoint's
calibrated rest-orientation offset. It does not replace that goal with the target
rest pose. Position-only contacts remain position-only; their orientation is not
silently pinned. These numerical checks do not establish visual or anatomical
approval. Likewise, a neutral-only or zero-effect expression catalog does not
admit states requiring an expressive face: a nonzero authored morph deformation
or a changed weighted-bone transform must exist.

## Ordered IK orientation evaluation

Native IK evaluates constraints in the canonical parent/target dependency order.
When an explicit or chain-inherited endpoint orientation is required, each
analytical pass or bounded FABRIK iteration applies the prefix before endpoint
consumers, converts the world goal in the finalized parent frame, then applies
the complete remaining ordered suffix. Endpoint limits and direct, transitive,
hierarchy and aim consumers therefore observe the same finalized pose. Each
constraint runs once per solver pass; unrelated fractional constraints are not
replayed. Position-only solving retains its ordered constraint pass.

`tests/test_rig_controls.py` covers explicit and inherited goals, both solvers,
endpoint limits and final residuals, dependent consumers, constrained parents,
multiple iterations, invalid dependency graphs and fractional controls. These
are synthetic numerical regressions; their source does not establish an
executed pass, visual approval or complete rig acceptance. Broader contact
validation must also assess required orientation outcomes (tracked in #496).

Morph retargeting preserves a matching source/target mesh ID before considering a
unique name match. Use `mesh-id::morph-name` keys and values in `morph_mapping` to
map independently authored controls when mesh IDs differ. Unqualified names are
accepted only when they select one target; ambiguous matches and multiple source
controls writing the same target fail with `RIG_RETARGET_MORPH`. Missing optional
unmapped target morphs remain omitted rather than broadcasting to unrelated faces.

Appendage control parameters include `wing_twist` in `[-1, 1]` (up to 0.7 radians
around each wing bone's local length axis) and `wing_side` (`both`, `left` or
`right`). Existing joint constraints still apply. They are available through
`rig_facial.appendage_controls` and the `appendages` object in a pose-operation
request. An unsupported requested side fails rather than inventing a wing. A
one-sided pose does not automatically mirror to the other side. Finger spread and
tail phase follow parent-to-child hierarchy, so reordering the serialized bone
array does not change those authored motions.

For the humanoid template, finger controls assume a rest hand in the XY plane,
with the finger row along Z and palms facing inward toward the body (and down in
the A-pose). Curl bends toward that palm normal; positive spread separates the
fingertips and negative spread brings them closer. The existing template places
the thumb at the rear (-Z) and the pinky at the front (+Z) on both hands; this
is a stylized ordering, not an anatomical thumb placement for an inward palm.
The template geometry and stored poses and clips are unchanged. Newly evaluated
humanoid finger controls use the corrected axes, so procedural callers that
recreate poses will see different finger motion. The controller recognizes a
complete five-finger row with a shared parent, increasing Z from thumb to pinky,
and segments in the XY plane pointing outward on the appropriate side. It also
recognizes that layout on a rig labeled custom, including older template
corrections. Other archetypes and hands outside this convention retain the
previous control axes. Imported or custom humanoid hands with a different
rest plane or finger ordering need individually authored controls; this
convention is not a general anatomical inference.

For imported wing joints, the twist axis follows the authored head-to-tail
direction in the space where rotation acts after local rest scale. The full
parent transform is removed before restoring that local scale. Pure twist
therefore preserves the authored endpoints under nonuniform local rest scale;
numerical regression cases also cover imported rotations and transformed parents.

State-map discovery includes a `work_estimate` for one export cycle of each unique
existing clip used by the selected executable recipes. It reports clip duration,
keyframe/scalar counts, samples at the declared clip frame rates, and uncompressed
float64 position-buffer sizes. Missing-animation/capability results add no work.
These figures exclude normals, textures, renderer memory, repeated playback,
encoded file sizes and wall time; unavailable costs remain `null`. Discovery makes
zero model calls and does not generate the catalog's missing animations.

### Authored eyelid response to gaze

The optional `facial.eyelids` array binds an exact eye, mesh and morph. Each
binding names `eye`, `mesh`, `morph`, `up_weight`, `down_weight`, `up_radians`
and `down_radians`. Weights stay in [-2, 2]; directional angles must be positive
and at most pi/2. At most 128 closed bindings are accepted. Existing facial
controllers without this optional array retain their original contract.

The facial owner computes eyelid weights from the final constrained local eye
pitch. Parent motion does not become an eyelid command. Each exact mesh/morph
channel has one gaze owner; missing, inert or multiply owned targets reject.
Releasing gaze removes only its owned morph overrides so authored defaults can
resume. Existing expressions and unrelated morph channels keep their ownership.
Public pose and IK operations resample only gaze-owned channels after their
last constraint or IK pass, including the pose embedded in the IK report.
Operations without active gaze preserve existing morph overrides and released
channels instead of inferring gaze ownership from the bone pose.

Native correction remaps an eyelid eye when its bone is renamed and removes
only dependencies on an eye or exact mesh/morph that was removed. The completed
correction is admitted before the active rig is saved. Automatic skeleton
replacement regenerates the eye list, drops bindings only for eyes absent from
that new list, and validates every surviving binding before saving. This also
restores the dispatcher behavior originally merged in PR #361.

The optional contract and its runtime owner integrate together. Accepting an
eyelid field without its owning validation/runtime would admit inert state.
The preserved synthetic gaze, correction and automatic-replacement regressions
exercise native morph geometry and saved/reloaded rigs; they do not establish
artistic expression quality or complete the broader facial-animation program.
