# Animation3D foundation

Issue [#67](https://github.com/CompleteTech-Skills/creative-studio/issues/67) adds a separately versioned document family. It does not complete the timeline, cinematic renderer or parent [#13](https://github.com/CompleteTech-Skills/creative-studio/issues/13).

Poses of a rig are edited, blended, mirrored and stored with [`animation3d_poses`](3d-animation-poses.md).

## NLA timeline and curves

The separate `nla_contracts` module exposes version-one Draft 2020-12 schemas through `schemas()` for `nla-fcurve` and `nla-timeline`. `nla_animation.py capabilities` reports the available contract; `nla_animation.py validate --file FILE` checks a local JSON document and returns structured diagnostics. Validation preserves caller-owned Python values and does not sample curves, blend strips or play a timeline. The shared generated schema registry is not part of this contract module.

F-curves use finite frame/value and handle coordinates, strictly increasing key frames, handle modes `AUTO_CLAMPED`, `VECTOR`, `FREE` or `ALIGNED`, and extrapolation modes `HOLD`, `CYCLE`, `CYCLE_OFFSET` or `PING_PONG`. Timelines contain up to 256 ordered tracks, each with at most 4,096 bounded strips with positive scale and repeat, valid ranges, blend lengths and influences. Active strips that overlap on the same track must agree on blend weight; adjacent strips and independent tracks are allowed. This is document validation only and does not define evaluated animation output.

## Run and inspect

Install the optional `requirements-rig.txt` environment, then:

```sh
python scripts/animation3d.py capabilities
python scripts/animation3d.py validate --file examples/animation3d-contracts/clip.json
python scripts/generate_schemas.py --check
python scripts/test_rig_gate.py schema-math
```

The example files are synthetic contract fixtures. They contain placeholder references and are not complete projects or evidence of rendered geometry. `validate` checks shape and local relationships; it explicitly returns `source_ready: false`. No provider, model, network request, renderer or download runs implicitly.

## Documents and identities

The 13 `profiles/animation3d-*.schema.json` schemas are generated from `animation3d_contracts.schemas()`: project, clip, track, target, layer, state-machine, retarget, constraint, interaction, scene, sequence, render and registry. Root documents require `schema_version: 1` and their specific `animation_*_3d` kind. Standalone target/track/layer/constraint documents wrap the nested record in `value`. Other documents use named nested records. All object fields are closed except bounded, explicitly declared scalar metadata maps. Semantic versions are exact `major.minor.patch`; no mutable `latest` binding exists.

Asset references contain `id`, `version`, portable relative `path`, lowercase SHA-256 and `kind`. Runtime path validation rejects traversal, absolute paths, unsafe platform names and non-NFC spellings. JSON loading uses the shared duplicate-key/nonfinite/UTF-8 diagnostic boundary. The schema describes syntax; runtime additionally checks chronology, unique channels, relationships, normalized rotations, target types, unsafe paths, interval constraints and unsupported operations. An individual reference is not proof that its source exists or that another owner executed it.

Projects retain separate scene/character/rig/clip/state/retarget/sequence references, fixture origin and budgets. Clips retain immutable dependencies, source provenance, events, contacts, root-motion intent and interruption policy. Layers reference source clips instead of rewriting them. State conditions are typed declarative data, never Python or JavaScript. Registry entries name exact target, owner and source plus optional scalar bounds. Scene, render and interaction documents describe integration requests; they confer no native execution or review approval.

## Safe target registry and actual sampling

`TargetRegistry.from_rig(saved_rig_directory, actor_id)` invokes the native `load_rig` authority and creates entries only for actual skeleton bones and represented mesh morphs. Persist its `.document` with the existing `atomic_json` writer. `TargetRegistry(root, document)` takes a detached copy. Every resolution checks portable path/symlink policy, exact `rig.json` hash, native rig source integrity, identity/version and actual bone/morph existence. Caller mutations cannot change registered entries. Other owner domains fail with `ANIMATION_OWNER`; an enum declaration does not activate camera, light, material or scene behavior.

```python
from animation3d_registry import TargetRegistry, sample_track
registry = TargetRegistry.from_rig('output/rig', 'actor')
value = sample_track(track, {'frame': 12, 'subframe_ticks': 0}, registry)
```

`track` is a nested track record matching a real registered target. `sample_track` delegates interpolation to `rig_animation.evaluate_track`; it returns one value, not a composed scene or solved pose. Its output may be assigned through the existing rig pose API, then `evaluate_fk`/`rig_skinning.evaluate_deformation` operate on real vertices. The independent tests do this and measure expected displacement. This adapter does not introduce a second skinning, skeletal, camera or render evaluator.

For a persisted standalone track and registry:

```sh
python scripts/animation3d.py sample --file track.json --registry registry.json --root output/rig --frame 12
```

## Clock, coordinates and interpolation

Frame rates are positive rational integers within `[0.001,1000]` fps, with each term at most 1,000,000. Frames are bounded at 10,000,000 and subframes use exactly 1,000,000 ticks per frame. `seconds` and `sample_time` return `Fraction`; `at_seconds` rejects unrepresentable precision. Samples are `[0,N)`; frame N is available as a terminal key/boundary. `shot_time` requires a nonempty shot interval ending at or before frame 10,000,000. The `terminal` argument must be a boolean and only `terminal=True` admits the exact closing boundary. No floating-point accumulation is used. Sampling converts only a local segment duration/offset at the native interpolation boundary.

Canonical transforms reuse `rig_math`: right-handed Y-up meters, XYZW unit rotations, column-vector composition `T @ R @ S`. `animation3d_math` adds bounded curve and clock-adjacent helpers, inverse/world-local conversion, log/exp and intrinsic XYZ Euler composition `Rz @ Ry @ Rx`. Reflections and shear retain the rig owner's rejection behavior. Matrices use row-major Python storage; do not silently reinterpret glTF column-major arrays.

Executed channel interpolation is step, linear, Hermite and quaternion SLERP. Boolean tracks are step-only; rotations are step or SLERP. Hermite tangents are values per frame: an incoming tangent belongs to the preceding Hermite segment, an outgoing tangent to the following one. Tangents unused by either segment reject. Only hold extrapolation currently executes. Other declared interpolation kinds, unused controls and unsupported value combinations reject explicitly. Core standalone Bézier/Catmull-Rom mathematics does not make corresponding track modes available. Key and sampled scale/morph bounds are checked, including Hermite overshoot and narrower registered scalar ranges.

## Play node tracks in a Scene3D shot

Nothing samples a `node` track directly. `convert_node_tracks` turns node tracks into the shot tracks that `scene3d_evaluate.evaluate_scene` plays:

```python
from scene3d_track_conversion import convert_node_tracks
shot['tracks'] += convert_node_tracks(tracks, scene, shot=shot)
```

`tracks` is a list of nested track records and `scene` is the Scene3D scene document. Frame numbers are copied, so tracks play at the shot's frame rate. Inputs stay unchanged. Expand prefab instances before conversion to avoid `SCENE3D_PREFAB`. When you pass `shot`, the converter checks its tracks, clips, constraints and camera override for conflicts and checks that keys fit its duration. The complete shot, including its existing content and the returned tracks, must fit the 16 MiB canonical manifest limit. Without `shot`, the same limit applies to the returned track array alone.

Every translation, rotation and scale track must set `coordinate_space`:

| Space | Meaning of a value |
| --- | --- |
| `local` | The node's own channel, copied as it is. The node's pivot applies on top, as for any shot track. |
| `parent` | The node's pose relative to its parent. The pivot is accounted for. |
| `world` | The node's pose in the scene. The parent's evaluated matrix and the pivot are accounted for. |

A channel without a track keeps the node's authored value, so a rotation track alone turns the node about its pivot. `visibility` becomes `visible`. A track without keys becomes one key with its default value.

The converter adds keys to preserve pivot and scale corrections at whole frames. When one channel depends on another, the converter combines their key frames and adds keys where the conversion changes:

- A parent- or world-space translation gets a key on every whole frame while an interpolated turn or scale change needs a pivot correction. This includes positions specified by one key or a default value.
- When a held turn or scale jumps, a linear translation that needs a pivot correction also gets a key on the preceding frame. A linear world-scale track under an unevenly scaled parent gets the same treatment for a held turn, even with no pivot.
- For a SLERP segment at or near a half turn, the converter samples a middle rotation key when the endpoints leave room for one. With adjacent keys, both whole-frame poses match and the direction between frames can vary.

At every source and added transform key, the converter checks parent- and world-space positions in their requested space and compares world rotation and scale against the requested matrix. With local or untracked translation, a world rotation or scale also requires the origin to match after applying the pivot. The absolute tolerance is 1e-6 per matrix entry. It checks for shear throughout interpolated turns using the actual parent transform composed with the node's rotation. A sheared parent can still work if the node's rotation cancels the shear. Interpolated rotation and scale between keys can lose precision when the parent stretch produces small residual shear within tolerance.

Between whole frames, the shot interpolates the converted channels independently. A pivot offset of 1 m and a 90-degree turn over 24 frames can put a linear position about 0.5 mm off its source arc at a subframe. A step position can differ by up to about 65 mm just before the next frame in the same turn. A held turn can make a dependent linear position or scale start changing during the frame before the jump.

These are refused with a structured `RigError`:

| Code | Reason |
| --- | --- |
| `SCENE3D_TRACK_UNSUPPORTED` | A key between frames, `hermite` interpolation, mixed interpolation in one track, or a disabled track. The last key's interpolation has no segment to act on and is ignored. |
| `SCENE3D_DRIVEN` | A shot camera transform override replaces the target camera's transform in any space. A `world` track also conflicts with a constraint, attachment, Scene3D clip, shot transform track or camera transform override on the node or any ancestor. For `parent` tracks, those conflicts apply to the node itself. Native rig clips only deform the mesh and are allowed. |
| `SCENE3D_UNREPRESENTABLE` | The parent and node axes need shear, the converter cannot certify that a turn stays within the shear tolerance, or the parent matrix cannot be used reliably for the conversion. |
| `SCENE3D_TRACK_LIMIT` | More than 10,000 keys in a track, counting the added ones, or more than 4,096 tracks. |
| `SCENE3D_TRACK_SPACE`, `SCENE3D_TRACK_TARGET` | No `coordinate_space`, a target that is not a node of the scene, two tracks for one channel, or a shot of another scene. |
| `SCENE3D_TRACK_RANGE`, `SCENE3D_TRACK_PRECISION` | A converted value outside the shot contract, or a converted pose that exceeds the 1e-6 matrix tolerance. |

Contract errors in the tracks, scene or shot keep the codes of their own validators. Converted node scale keys must also meet the scene transform's minimum-to-maximum component ratio of 1e-8. Camera, light and material tracks, rig clips and blending are not converted.

## Remaining scope

Cross-file project graph/dependency closure, full per-owner target resolution, clips/layers/state execution, retarget solving, constraints/contacts, ownership transfer, camera/light/material evaluation, overlap/dissolve sequencing, editor persistence, exports and rendering remain downstream work. The current logical relationship checks do not replace these owner-specific or geometric checks. No source approval, rendered production acceptance, hosted CI result or human visual signoff is inferred from a local test pass. Keep #67 open until its remaining integration acceptance is reconciled; keep #13 open until its full A01–A42 and demonstrations are verified.
