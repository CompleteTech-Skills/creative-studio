---
name: hatch-pet
description: Use to create, import, decompose, rig, animate and review characters, Codex pets, 2D casts, 3D meshes, pictograms, research stimuli, cursors and craft grids. Does not install or publish implicitly.
metadata:
  author: CompleteTech LLC
  tags: [characters, animation, sprites, 3d-rigging, image-generation]
---

# Hatch Pet

## Purpose

Turn a concept, reference or existing asset into reusable characters, scenes, illustrations, pictograms, research stimuli, cursors or craft grids, with source and review evidence kept.

Use `profiles/codex-v1.json` for a Codex pet. Its state order, counts, durations, 192×208 cells, 8 columns, transparency rules and package contract are fixed. Existing `examples/*.json` remain supported. For another purpose, use a validated profile or one of the ten [purpose-specific presets](references/additional-uses.md).

For a cast performing in scenes, use `scripts/production.py` and the separate production schema. Read [production contracts](references/production-contracts.md) before constructing characters or clips, [operations](references/production-operations.md) for exact commands, and [rendering](references/production-rendering.md) for compositor, preview and editor handoff behavior. Follow the [production recipe](references/production-pilot.md) for the retained Milo/Luma sources and two-scene demonstration. Keep legacy millisecond timing separate from integer production frames and rational frame rates.

## Choose the source and contract

- **Generate artwork:** read the installed `$imagegen` skill and use it for every production model call. Hatch-pet has no alternate generation backend. Follow its attachment, transparency, output-display and save-path rules. Only an unreferenced base may be text-only. Every image in a claimed handoff must actually be attached, including original references, canonical identity and the layout guide. Preserve explicit constraints on every retry and repair.
- **Import existing artwork:** use `import-source` with an explicit origin and ordered image, strip or frame source. Imports never become imagegen output. Validate and visually review them. See [sources and identity](references/sources-and-identity.md) for the complete import-and-review recipe, reference roles and structured identity specification.
- **Import layered SVG artwork.** Follow the [layered SVG guide](references/vector-svg.md) to inspect the artwork and render transparent PNGs for import.
- **Decompose one existing character:** read [character decomposition](references/character-decomposition.md) and use `decompose`. Automatic geometry does not establish component meaning: supply semantic annotations or correct the local review desk, and preserve unassigned regions, uncertainty and review status. Enable assisted reconstruction explicitly, retain original extracted pixels and never label inferred artwork as source evidence. Export separately from the fixed Codex pet package; use `decompose-prepare` to reuse components in a new generation run.
- **Develop/test:** use labeled synthetic fixtures. A fixture receipt tests the gate; it is not production artwork acceptance. Never relabel fixtures as user artwork or model output.
- **Rig a genuine 3D model:** read [the rig workflow](references/rig-workflow.md) and use `python scripts/hatch.py rig ...` for GLB/glTF, OBJ or packed Blender meshes, preserving original bytes (right-handed, +Y up, +Z forward, meters, XYZW, seconds). Auto-fitting needs review; a 2D component or depth cue is not a mesh.

## Rig, animate and verify 3D characters

Read [the rig workflow](references/rig-workflow.md) before the first `rig` command (`rig doctor`, `templates list`, `import`, `analyze`, `auto`, `weights`, `validate`, `test-motion` in order for unrigged meshes). Preserve compatible skeletons unless replacing explicitly; skeletal edits invalidate weights, clips and review. Bind receipts to the current rig hash and evidence; numerical tests never replace visual approval.

Run `python scripts/doctor.py` before unfamiliar workflows (`capabilities` lists interfaces); see [workflow](references/workflow.md) for lifecycle commands. Unsupported formats, policies and allocations must fail clearly.

## Select expanded character states

Read [state selection](references/state-selection.md) before compiling. Discover definitions with `python scripts/hatch.py states` (`list`, `search`, `show`, `packs`, `archetypes`), then run `states compile` on a bounded subset before `prepare`. Catalog entries are definitions, not artwork; never generate the Complete Character Studio as one atlas. Expanded profiles are custom exports and do not extend Codex's nine rows.

## Select and preserve visual style

Read [style selection](references/style-selection.md) before preparing a run. List presets with `python scripts/hatch.py styles`, inspect with `style --style-preset ID`, and pass `--style-preset`. Resolve once and keep `pet_request.json.resolved_style` (version/hash/contract) unchanged across generation, retries, repair, resume and restore. Explicit requirements, approved identity and profile contracts take precedence; never restyle an imported base or label it generated.

## Execute and preserve evidence

Follow the [execution and evidence checklist](references/workflow.md#execution-and-evidence-checklist): prepare with constraints and identity, acquire and review the base and states, extract and validate, review actual artifacts, then export or package. Preserve source provenance, claims and review evidence; validation does not replace visual review. Report output and integration status separately.

## Produce and reuse a cast

Read [cast production](references/cast-production.md) for the eight steps from identities to selective repair. Run `coverage` first without generating every combination. Keep one versioned cast with provenance, fixed scale and stable planted contacts. Offline masters are authoritative (browser timing is preview); bind final reviews to the shot manifest and rendered frames. Fixtures, metrics and synthetic receipts never replace artwork review.

## Recovery and operational scope

`status` and `resume` reconcile existing claims and explain stale inputs without duplicate model calls; `revise-profile` and calibration reuse generation where possible. Installation is explicit with verified backups and rollback; never imply live integration or shut down WSL. Keep a single manifest owner when delegating claims or reviews, and preview run-owned cleanup first. See [portability and operations](references/portability-and-operations.md) for limits, delegation, installation boundaries, cleanup, migrations and verified archives.

## Prerequisites

- Python 3.10+ and Pillow 10.1+. Run `python scripts/doctor.py` first for base dependencies; run `python scripts/hatch.py rig doctor` for 3D packages, Blender and FFmpeg.
- The installed `$imagegen` skill for new raster artwork. The scripts themselves call no image model.
- Optional: Python 3.11+ for `requirements-rig.txt` and Blender for 3D work, FFmpeg/ffprobe for movies, Playwright for browser checks.

## Available Scripts

| Script | Use it to |
| --- | --- |
| `scripts/hatch.py` | Prepare, import, decompose, validate, review and export; `rig` and `states` subcommands |
| `scripts/production.py` | Build casts, clips, scenes and renders |
| `scripts/animation3d.py` | Validate and sample 3D animation documents |
| `scripts/model3d.py` | Validate 3D models; `mesh` creates, imports and exports geometry |
| `scripts/scene3d_edit.py` | Edit and evaluate 3D scenes |

Run each from this skill's directory: `python scripts/doctor.py`. If the harness has a `run_script` tool, pass it the same script path and arguments. Add `--help` for flags.

## Limitations

- Catalog states, presets and validated contracts are definitions, not finished or approved artwork.
- Passing validation is not visual approval; a changed artifact needs a fresh review.
- GLB keeps evaluated motion, not every native control or constraint.

## Troubleshooting

| Error | Cause | Solution |
| --- | --- | --- |
| `Pillow is missing`, `Pillow >=10.1 is required`, or No module named 'PIL' | Missing or old Pillow | Install it in the interpreter that runs the scripts |
| `RIG_INPUT_OR_DEPENDENCY` with No module named 'numpy' | NumPy is missing, as in an ordinary 2D install | Install `requirements-rig.txt` (Python 3.11+) |
| `RIG_DEPENDENCY` | jsonschema is missing | Install `jsonschema`, which `requirements-delivery.txt` and `requirements-rig.txt` list |
| `run exists; use resume` | The run directory holds an earlier run | Run `resume`, or choose a new `--run-dir` |

## Reference map

- [End-vision entry points](references/end-vision-index.md): offline interfaces, dependencies and limits.

- [Workflow](references/workflow.md): preparation, acquisition, validation, review and delivery commands.
- [Style catalog](references/style-catalog.md): complete IDs, aliases, modifiers, compatibility and extension schema.
- [Sources and identity](references/sources-and-identity.md): schemas and complete import recipe.
- [Duplicate an asset](references/asset-library-versions.md#duplicate-as-a-new-asset)
- [Extraction and review](references/extraction-and-review.md): annotations, filters, calibration and evidence UI.
- [Comic bubbles](references/vfx2d-bubbles.md) covers speech, thought and shout bubbles with wrapped lettering and tails.
- [2D particle strips](references/vfx2d-particles.md) for seeded effects such as landing dust, impact sparks and smoke.
- [Character decomposition](references/character-decomposition.md) and [optional foreground proposals](references/decomposition-foreground.md).
- [2D ground shadows, rim light and glow](references/vfx2d-compositor.md)
- [Squash, stretch and bend sprites](references/vfx2d-squash.md) with `scripts/vfx2d_squash.py`.
- [2D vector rig contracts](references/vector-rig2d-contracts.md): puppet rigs, Lottie export profiles and 9-slice UI packs; validate with `python scripts/vector_rig2d.py validate --file FILE`.
- [2D vector puppet clips](references/vector-clip2d-contracts.md) (validation only) `python scripts/vector_clip2d.py validate --file CLIP.json`.
- [Portability and operations](references/portability-and-operations.md): limits, stale work, delegation, cleanup, schema migration, archives and restore.
- See the [local artifact cache](references/studio-artifact-cache.md) for storing and restoring finished build outputs from Python.
- [Standalone asset job journal](references/asset-library-job-journal.md)
- [Playback and extensions](references/playback-and-extensions.md): state-machine and exporter/consumer contracts.
- [Character states](references/character-states.md): catalog, packs, anatomy rules, compilation and migration.
- [Character state validation](references/character-state-validation.md): acceptance mapping, tested workflows and capability boundaries.
- [Ten uses](references/additional-uses.md): inputs, semantics, constraints, commands and external requirements.
- [Profiles and exports](references/profiles-and-exports.md), [QA rubric](references/qa-rubric.md), [Codex contract](references/codex-pet-contract.md), [default animation table](references/animation-rows.md).
- [Traceability](references/traceability.md): L01–L10 / I01–I10 / U01–U10 and validation evidence.
- [3D rigging](references/3d-rigging.md): contracts, commands, API, limits and troubleshooting. See [Import native 3D frames into 2D runs](references/rig-2d-bridge.md).
- [LookDev 3D LUTs](references/lookdev-cube-lut.md) covers `.cube` files, color encodings and generated looks.
- [Continuity replay timelines](references/continuity-temporal.md): timeline prerequisite and unmeasured storage limits.
- [Production contracts](references/production-contracts.md), [operations](references/production-operations.md), [rendering and editor handoff](references/production-rendering.md), [pilot recipe and migration](references/production-pilot.md).
- [Silent video export](references/silent-video.md) covers PNG color checks and movie verification.
- [Production traceability](references/production-traceability.md): P01–P15; [current validation](references/production-validation.md) and [demonstration index](examples/production-pilot/README.md).

## 3D document foundations

Read [3D foundations](references/3d-foundations.md) before writing versioned 3D documents. Each foundation validates its own contracts. None is a full generator, editor, scheduler or renderer.

- **Animation:** `python scripts/animation3d.py validate --file FILE`; see [animation contracts](references/3d-animation-contracts.md) and [pose editing](references/3d-animation-poses.md).
- [Director laboratory performance](references/director-performance.md)
- **Scenes:** `python scripts/scene3d_contracts.py PROJECT_ROOT` and `python scripts/scene3d_edit.py`; see [Scene3D contracts](references/scene3d-contracts.md) and [service](references/scene3d-service.md).
- **Models:** `python scripts/model3d.py validate --file MANIFEST --root PROJECT_ROOT` and `python scripts/model3d.py mesh ...`. See [contracts](references/model3d-contracts.md), [meshes](references/model3d/mesh-foundation.md), [subdivision, retopology and displacement](references/subd-retopo-contracts.md), [PLY](references/model3d/ply.md), [named parts in Blender](references/model3d/blender-named-parts.md) and [collider vertex limits](references/model3d/collider-vertex-limit-status.md).
- **Materials** — Validate [PBR presets](references/pbr-material-presets.md) with `python scripts/pbr_library_contracts.py validate --file FILE`. See [procedural textures](references/lookdev-procedural-textures.md).
- [Plant contracts](references/botany-contracts.md) — `python scripts/botany.py validate --file FILE`.
- **Cinematics:** `python scripts/cinematics3d_contracts.py --validate FILE`; see [cinematic contracts](references/cinematics3d-contracts.md).
- [Stereo rigs and 360 panoramas](references/camera3d-stereo-contracts.md) — `python scripts/camera3d_stereo.py validate --file FILE`.
- **Cloth patterns:** `python scripts/cloth_pattern.py validate --file FILE`; see [cloth pattern contracts](references/cloth-pattern-contracts.md).
- [Studio gaffer rigs](references/lookdev-gaffer.md) size and power lights from world bounds.
- [Generate HDR environments](references/lookdev-hdri.md).
- [Mantaflow liquid demo and limits](references/physics-liquid.md).
- See [Render3D image verification](references/render3d-verification.md) for independent PNG and EXR checks and their evidence limits.
- [Archive and restore Render3D deliveries](references/render3d-archives.md).

Preserve Y-up/meters/XYZW conventions and all existing 2D semantics; use explicit 2D/3D adapters. Structural validation never proves payload availability, execution or approval. Final cinematic media require independently verified zero audio streams.

## Music

See [MIDI sequences, synth patches and score arrangements](references/midi-contracts.md) for record formats and validation.
