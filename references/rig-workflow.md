# Rig, animate and verify 3D characters

Read this before running the `rig` workflow. [3D rigging](3d-rigging.md) holds the complete contracts and commands.

## Source and coordinate contract

Use the separate `python scripts/hatch.py rig ...` workflow. Import GLB/glTF, OBJ or a packed Blender project; preserve original bytes, texture/material data and compatible existing skins. Canonical coordinates are right-handed, +Y up, +Z forward, meters, XYZW quaternions and seconds. Bounds/PCA fitting is an uncertain suggestion until corrected or reviewed; source-bound authored landmarks take precedence. Generate actual normalized vertex weights, inspect real deformation and contacts, then export executable GLB channels and a reopened editable Blender file. Optional 3D dependencies never belong in a 2D-only installation. A 2D component or painted depth cue is not a mesh.

## Command order and review

Caller-supplied JSON files for rig commands must be regular files at most 32 MiB; symlinks, reparse points and special files are rejected. Input read errors do not disclose the local path. `--pose` still accepts a clip name when no filesystem entry exists for it.

Use `rig doctor`, `templates list`, `import`, `analyze`, `auto`, `weights`, `validate` and `test-motion` in that order for a new unrigged mesh. Preserve an imported compatible skeleton unless replacement is explicit. Use four influences for the local Three.js viewer. Keep native controls, contacts, sockets and correction history in the run; GLB carries evaluated skin/morph channels and cannot preserve every authoring constraint.

Build `review-ui`, serve it on loopback and inspect skeleton placement, real weight heatmaps, FK/IK motion, morphs, contacts, clip timing and comparison assets. Export a bound JSON correction or pose. Apply corrections with `review-apply` or `correct`; skeletal changes invalidate dependent weights, clips and review. A receipt must reference the current rig hash and exact evidence files. Never fabricate visual approval from successful numerical tests.

Reuse selected actual clips with `state-map`; missing anatomy and missing animation are explicit statuses. The 416 catalog definitions stay unchanged and are not 416 finished 3D clips. Retarget only semantic correspondences, preserve calibrated rest orientations and proportions, re-solve contacts, and inspect the target animation. Rendered transparent frames retain their 3D provenance and must pass the existing 2D import/export and review contracts before 2D delivery.

For interoperability evidence, run the pinned Khronos validator, independent Blender save/reopen and independent Three.js vertex/playback tests. Distinguish generated/exported, independently verified, visually reviewed and production-approved. The retained demo characters are procedural engineering fixtures. Use [3D acceptance and limitations](3d-rigging-acceptance.md) for evidence boundaries and the baseline/integrated regression results.
