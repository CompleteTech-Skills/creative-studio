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
- **Decompose one existing character:** read [character decomposition](references/character-decomposition.md) and use `decompose`. Automatic geometry does not establish component meaning: supply semantic annotations or correct the local review desk, and preserve unassigned regions, uncertainty and review status. Enable assisted reconstruction explicitly, retain original extracted pixels and never label inferred artwork as source evidence. Export separately from the fixed Codex pet package; use `decompose-prepare` to reuse components in a new generation run.
- **Develop/test:** use labeled synthetic fixtures. A fixture receipt tests the gate; it is not production artwork acceptance. Never relabel fixtures as user artwork or model output.
- **Rig a genuine 3D model:** read [the rig workflow](references/rig-workflow.md) and use the separate `python scripts/hatch.py rig ...` workflow. Import GLB/glTF, OBJ or a packed Blender project and preserve original bytes. Canonical coordinates are right-handed, +Y up, +Z forward, meters, XYZW quaternions and seconds. Automatic fitting is an uncertain suggestion until corrected or reviewed. A 2D component or painted depth cue is not a mesh.

## Rig, animate and verify 3D characters

Read [the rig workflow](references/rig-workflow.md) before the first `rig` command. For a new unrigged mesh, run `rig doctor`, `templates list`, `import`, `analyze`, `auto`, `weights`, `validate` and `test-motion` in that order. Preserve an imported compatible skeleton unless replacement is explicit. Skeletal corrections invalidate dependent weights, clips and review. Bind every receipt to the current rig hash and exact evidence files, and never fabricate visual approval from successful numerical tests.

Run `python scripts/doctor.py` before unfamiliar workflows; `capabilities` lists bounded interfaces. Use [workflow](references/workflow.md) for lifecycle commands. Unsupported formats, policies and excessive allocations must fail clearly.

## Select expanded character states

Read [state selection](references/state-selection.md) before compiling. Discover definitions with `python scripts/hatch.py states list`, `states search`, `states show`, `states packs` and `states archetypes`, then compile a bounded subset with `states compile` before `prepare`. Every catalog entry is a definition, not generated artwork. Never generate the Complete Character Studio as one atlas. Expanded profiles are custom exports; they do not extend Codex's fixed nine rows.

## Select and preserve visual style

Read [style selection](references/style-selection.md) before preparing a run. Enumerate presets with `python scripts/hatch.py styles`, inspect one with `style --style-preset ID`, and select a stable ID with `--style-preset`. Resolve the style once: keep `pet_request.json.resolved_style`, its version/hash and exact contract unchanged through generation, retries, repair, resume and restoration. Explicit requirements, approved identity and the profile contract take precedence. Never restyle an imported base or label it generated because a preset was requested.

## Execute and preserve evidence

1. **Prepare** a new run with profile, concept, style, user constraints, structured identity and required references. Keep inferred brand guidance separate, attributed and subordinate to explicit requirements. Report unresolved conflicts. Structured identity helps inspection; it does not prove visual consistency.
2. **Acquire the base** through a claimed imagegen handoff or explicit import. Inspect canonical identity, transparency and color analysis, then record `base-review` before states.
3. **Acquire each state.** Claim only ready jobs. Keep the existing claim/token until its output is ingested or failure is recorded. Optional mirroring is not a generation dependency. Derive only where the profile permits it and explicit approval covers asymmetries, markings, props and direction; never when identity forbids mirroring.
4. **Extract and validate.** Preserve the conservative default. Use exact, hash-bound annotations for legitimate disconnected components or non-strip layouts; never disable validation globally. Keep one shared viewport and scale, including intended jump displacement. Choose validated resampling for the artwork. See [extraction and review](references/extraction-and-review.md) for diagnostics and calibration.
5. **Review actual artifacts.** Build `review-ui`, inspect references, sources, extracted frames and actual-size timed playback on multiple backgrounds. Record identity, action, direction, loop, extraction and reduced-motion verdicts plus warning-specific notes. Submit the exact bound receipt. A change to covered artifacts requires fresh review; numerical QA cannot supply a semantic verdict.
6. **Export/package.** An evaluation export may be unreviewed and must say so. Packaging requires current deterministic validation and passing visual review. Report source origin, fixture status, review status and exact output locations separately from integration status.

## Produce and reuse a cast

Read [cast production](references/cast-production.md) for the eight steps from identities to selective repair. Run `coverage` before generation and do not generate every combination. Keep one shared, versioned cast with exact provenance; hold character scale fixed and planted contacts stable. Treat offline masters as authoritative and browser timing as a preview. Bind final reviews to the completed shot manifest and actual rendered frames. Fixture success, metrics and synthetic receipts never stand in for production artwork review.

## Recovery and operational scope

`status` and `resume` reconcile existing claims and explain stale inputs; they never start duplicate model calls. Configure attempt, concurrency and call limits; optional budgets use explicit user estimates, not invented prices. Deterministic calibration changes reuse generation. Use `revise-profile` for controlled playback/extraction/export revisions. See [portability and operations](references/portability-and-operations.md) for migrations, verified archives and restoration.

Installation is a separate, explicitly requested action with verified backups and rollback. Package creation, exported adapters, local browser exercises, installation and live integration are different outcomes. Do not claim an external consumer was exercised without evidence. No live installation, publishing or deployment is implied. Never shut down or terminate WSL.

When authorized to delegate, one worker may own one existing generation claim or visual review; keep a single manifest owner. Handoffs retain token, prompt, image roles/hashes, identity and failure history. Workers follow imagegen's required output behavior and return the selected original source plus a QA note. Without delegation, execute sequentially.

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

- [Workflow](references/workflow.md): preparation, acquisition, validation, review and delivery commands.
- [Style catalog](references/style-catalog.md): complete IDs, aliases, modifiers, compatibility and extension schema.
- [Sources and identity](references/sources-and-identity.md): schemas and complete import recipe.
- [Extraction and review](references/extraction-and-review.md): annotations, filters, calibration and evidence UI.
- [2D particle strips](references/vfx2d-particles.md) for seeded effects such as landing dust, impact sparks and smoke.
- [Character decomposition](references/character-decomposition.md): image-to-layers workflow, masks, correction, reconstruction and reuse.
- [Portability and operations](references/portability-and-operations.md): limits, stale work, schema migration, archives and restore.
- See the [local artifact cache](references/studio-artifact-cache.md) for storing and restoring finished build outputs from Python.
- [Playback and extensions](references/playback-and-extensions.md): state-machine and exporter/consumer contracts.
- [Character states](references/character-states.md): catalog, packs, anatomy rules, compilation and migration.
- [Character state validation](references/character-state-validation.md): acceptance mapping, tested workflows and capability boundaries.
- [Ten uses](references/additional-uses.md): inputs, semantics, constraints, commands and external requirements.
- [Profiles and exports](references/profiles-and-exports.md), [QA rubric](references/qa-rubric.md), [Codex contract](references/codex-pet-contract.md), [default animation table](references/animation-rows.md).
- [Traceability](references/traceability.md): L01–L10 / I01–I10 / U01–U10 and validation evidence.
- [3D rigging](references/3d-rigging.md): contracts, commands, API, limits and troubleshooting.
- [Continuity replay timelines](references/continuity-temporal.md): timeline prerequisite and unmeasured storage limits.
- [Production contracts](references/production-contracts.md), [operations](references/production-operations.md), [rendering and editor handoff](references/production-rendering.md), [pilot recipe and migration](references/production-pilot.md).
- [Production traceability](references/production-traceability.md): P01–P15; [current validation](references/production-validation.md) and [demonstration index](examples/production-pilot/README.md).

Cleanup affects only exact run-owned files. Preview it first. Keep repair archives, original inputs, external imagegen outputs, failure history and unrelated files. Removing files cannot remove image payloads already embedded in a conversation.

## 3D document foundations

Read [3D foundations](references/3d-foundations.md) before authoring separately versioned 3D documents. Each bounded foundation validates its own contracts; none is a complete generator, editor, scheduler or renderer.

- **Animation:** `python scripts/animation3d.py validate --file FILE`; see [animation contracts](references/3d-animation-contracts.md).
- **Scenes:** `python scripts/scene3d_contracts.py PROJECT_ROOT` and `python scripts/scene3d_edit.py`; see [Scene3D contracts](references/scene3d-contracts.md) and [service](references/scene3d-service.md).
- **Models:** `python scripts/model3d.py validate --file MANIFEST --root PROJECT_ROOT` and `python scripts/model3d.py mesh ...`; see [Model3D contracts](references/model3d-contracts.md), [mesh foundation](references/model3d/mesh-foundation.md), and [collider vertex limit prerequisite and status](references/model3d/collider-vertex-limit-status.md).
- **Cinematics:** `python scripts/cinematics3d_contracts.py --validate FILE`; see [cinematic contracts](references/cinematics3d-contracts.md).
- Use [studio gaffer rigs](references/lookdev-gaffer.md) to size and power lights from a subject's world bounding box.

Preserve Y-up/meters/XYZW conventions and all existing 2D semantics; use explicit 2D/3D adapters. Structural validation never proves payload availability, execution or approval. Final cinematic media require independently verified zero audio streams.
