# Rig, animate and verify 3D characters

Read this before running the `rig` workflow. [3D rigging](3d-rigging.md) holds the complete contracts and commands.

## Source and coordinate contract

Use the separate `python scripts/hatch.py rig ...` workflow. Import GLB/glTF, OBJ or a packed Blender project; preserve original bytes, texture/material data and compatible existing skins. Canonical coordinates are right-handed, +Y up, +Z forward, meters, XYZW quaternions and seconds. Bounds/PCA fitting is an uncertain suggestion until corrected or reviewed; source-bound authored landmarks take precedence. Generate actual normalized vertex weights, inspect real deformation and contacts, then export executable GLB channels and a reopened editable Blender file. Optional 3D dependencies never belong in a 2D-only installation. A 2D component or painted depth cue is not a mesh.

`validate` also reports an advisory facial-side warning for supported paired eye controls when a unilateral shape's nonzero displacement distribution lies closer to the opposite named eye joint. It uses the existing facial aliases (including `eyeBlinkLeft` and `eyeBlinkRight`) and compares the affected vertex positions and both eye positions in the same rest space, so a translated import does not change the result. Missing paired eye landmarks, negligible deltas or motion spread across both sides are inconclusive; these diagnostics do not fail validation or alter mappings or animation.

The current paired built-in templates put `.left` eye joints at negative X and `.right` at positive X while facing +Z with +Y up. In the humanoid template, `eye.left` is at x = -0.105 m and `eye.right` at x = +0.105 m. For example, an imported `eyeBlinkLeft` shape whose nonzero displaced vertices cluster around `eye.right` will produce a warning that `eyeBlinkLeft` moves on the right side; a cluster around `eye.left` is aligned with this template's fitted joint. This check follows the named joint positions rather than assuming a universal X-axis side convention.

## Command order and review

Use `rig doctor`, `templates list`, `import`, `analyze`, `auto`, `weights`, `validate` and `test-motion` in that order for a new unrigged mesh. Preserve an imported compatible skeleton unless replacement is explicit. Use four influences for the local Three.js viewer. Keep native controls, contacts, sockets and correction history in the run; GLB carries evaluated skin/morph channels and cannot preserve every authoring constraint.

Build `review-ui`, serve it on loopback and inspect skeleton placement, real weight heatmaps, FK/IK motion, morphs, contacts, clip timing and comparison assets. Export a bound JSON correction or pose. Apply corrections with `review-apply` or `correct`. Role-only bone corrections preserve skin bindings. Rebind after geometry or structural changes to bones (including renames, mirror links and deform flags) or template replacement. In either case, rebuild animation clips and state mappings, then repeat validation and review. A receipt must reference the current rig hash and exact evidence files. Never fabricate visual approval from successful numerical tests.

Reuse selected actual clips with `state-map`; missing anatomy and missing animation are explicit statuses. The 416 catalog definitions stay unchanged and are not 416 finished 3D clips. Retarget only semantic correspondences, preserve calibrated rest orientations and proportions, re-solve contacts, and inspect the target animation. Rendered transparent frames retain their 3D provenance and must pass the existing 2D import/export and review contracts before 2D delivery.

For interoperability evidence, run the pinned Khronos validator, independent Blender save/reopen and independent Three.js vertex/playback tests. Distinguish generated/exported, independently verified, visually reviewed and production-approved. The retained demo characters are procedural engineering fixtures. Use [3D acceptance and limitations](3d-rigging-acceptance.md) for evidence boundaries and the baseline/integrated regression results.
