# Creative Studio capabilities

Creative Studio keeps the [hatch-pet skill](../SKILL.md) name. Run scripts from the repository root with `python scripts/NAME.py`. Python 3.12 is the tested version. **Works** means a command or Python function performs the stated task and a test exercises it. **Contract only** means you can write and validate records but cannot produce the described result. **Planned** means no implementation exists for that task. A fixture, a local adapter check and a live integration provide different evidence. Visual approval requires separate review.

## 2D characters and Codex pets

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Prepare a name, concept, sketch or brand brief with references, prompts and layout guides. Keep attributed brand inferences separate from user constraints. | Works | `hatch.py prepare` | [Workflow](../references/workflow.md), [identity](../references/sources-and-identity.md) |
| Claim one image at a time per job for external `$imagegen`. Review the canonical portrait before making strips with the base, references and guides. Work sequentially or delegate authorized claims. | Works | `hatch.py`, `source_interface.py` | [Acquisition](../references/workflow.md) |
| Import an existing image, strip or ordered frames with explicit origin and retain the approved rendering. | Works | `hatch.py import-source` | [Imports](../references/sources-and-identity.md) |
| Search 416 states across 16 categories by action, feeling, family or tags. Inspect key poses, requirements, 408 aliases, 16 packs and 15 archetype presets. Preview needs actual run or export art. | Works | `hatch.py states` with `list`, `search`, `show`, `packs` or `preview` | [Catalog](../references/character-states.md) |
| Compile a custom profile with nine animation and nine event recipes available. Match anatomy or specify alternatives and confirm props independently. The hashed manifest tracks dependencies, substitutions, omissions, frame counts, memory and call estimates through archive and export. Compilation makes no calls. | Works | `hatch.py states compile --selection examples/state-selections/expressive-cat.json --output PROFILE.json` | [Selection](../references/state-selection.md), [25-state cat, assistant, NPC, OBS, accessible feedback and studio subset](../references/character-states.md#worked-selections) |
| Search 205 styles covering 195 techniques, eight treatments and two adaptive selectors. Inspect seven guidance dimensions, avoidances, limits and extraction advice. Combine up to four of 14 modifiers. | Works | `hatch.py styles --search felt`, `styles --category printmaking --json`, `style --style-preset watercolor`, `style-modifiers` | [Catalog and original looks](../references/style-catalog.md), [historical illustration](../assets/art/styles.jpg) |
| Reuse pixel, plush, clay, sticker, flat-vector, 3d-toy, painterly, brand-inspired or auto styles. The historical illustration shows seven looks. | Works | `style_registry.py` | [Style compatibility](../references/style-selection.md) |
| Freeze the style version and hash through retries, resume, review, export and packaging. Identity and explicit settings win. Check chroma, scaling, GIF and cell-size warnings. | Works | `hatch.py prepare --run-dir DIR --pet-name Otter --style-preset linocut --style-modifier cozy --style-notes "Keep the white ear tip."` | [Selection](../references/style-selection.md), [403-test history](../references/style-validation.md), [integration](../references/state-style-integration.md) |
| Acquire directions independently. With explicit approval, mirror a generated right run frame by frame in place of generating the left strip. | Works | `hatch.py derive` | [Directions](../references/codex-pet-contract.md) |
| Extract frames with shared scale and source-bound annotations. Preserve explicit alpha, check incidental alpha for chroma and allow detached details where the profile permits. | Works | `extract_strip_frames.py`, `inspect_frames.py` | [Extraction](../references/extraction-and-review.md) |
| Build the fixed 1536×1872 atlas with 8 columns and 9 rows of 192×208 cells. Unused cells stay transparent. Extra states use custom profiles. | Works | `compose_atlas.py`, `profile_spec.py --table` | [Row order, counts and timing in milliseconds](../references/animation-rows.md), [package rules](../references/codex-pet-contract.md) |
| Check [Pip’s historical atlas](../assets/pet/contact-sheet.png) for geometry and transparency. This cannot recover provenance or verify app integration. | Works | `validate_atlas.py assets/pet/spritesheet.webp` | [Validation](../references/workflow.md) |
| Inspect all states at actual size with timed playback. Reject drift in silhouette, face, palette, materials or props even after automated checks. Repair the affected row. | Works | `hatch.py review-ui`, `hatch.py repair` | [Review desk](../references/extraction-and-review.md), [rubric](../references/qa-rubric.md) |
| Set budgets, resume interrupted jobs, archive, restore and preview cleanup of run-owned files. | Works | `hatch.py`, `portable_runs.py` | [Operations](../references/portability-and-operations.md) |
| Package validated, reviewed art in a new directory with `pet.json`, `spritesheet.webp`, profile, metrics, review and export metadata. Installation, backup and rollback are separate. | Works | `hatch.py package`, `install`, `rollback` | [Delivery](../references/workflow.md) |
| Export frames, stills, sheets, animations and browser playback with bounded state transitions. Ten example profiles are available. | Works | `export_assets.py` | [Profiles](../references/profiles-and-exports.md), [playback](../references/playback-and-extensions.md) |
| Write Aseprite and TexturePacker metadata without changing atlas pixels. | Works | `export_game_2d.py` | [Game exports](../references/profiles-and-exports.md#game-engine-atlas-metadata) |
| Use ten presets for assembly cards, learning sequences, product variants, flipbooks or zoetropes, communication boards, perception stimuli, graphics regression, animated cursors, protocols and craft grids. | Works | `asset_exporters.py` | [Print, data, browser, cursor and grid recipes](../references/additional-uses.md) |
| Build synthetic examples with review desks and acceptance records without model calls or installation. The state demo alone covers five selections. | Works | `demonstrate.py --all --output-dir DIR`, `demonstrate_states.py --all --output-dir DIR` | [Traceability](../references/traceability.md), [state evidence](../references/character-state-validation.md), [historical results](../references/validation-results.md) |

## Layered artwork, effects and tiles

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| List top-level SVG layers and render all or selected layers to aligned transparent PNGs at a chosen DPI or pixel size up to 16,384 per side and 16,777,216 pixels total. Scripts, DOCTYPEs and external references fail. Text and gradients fail unless explicitly omitted. | Works | `vector_svg.py inspect --file ART.svg`, `render --file ART.svg --layer ID --output ART.png` | [SVG](../references/vector-svg.md) |
| Overlay earlier and later frames and trace motion arcs. | Works | `puppet2d_onionskin.py` | [Onion skins](../references/extraction-and-review.md#onion-skins-and-motion-arcs) |
| Draw speech, thought and shout bubbles with fitted text and tails in PNG and SVG. | Works | `vfx2d_bubbles.py` | [Bubbles](../references/vfx2d-bubbles.md) |
| Generate seeded dust, sparks, sparkles, smoke and speed lines. | Works | `vfx2d_particles.py` | [Effect strips](../references/vfx2d-particles.md) |
| Add shadows, rim light and glow to transparent art. | Works | `vfx2d_compositor.py` | [Compositing](../references/vfx2d-compositor.md) |
| Squash, stretch and bend a sprite with area correction and ground-contact measurements. | Works | `vfx2d_squash.py` | [Squash and stretch](../references/vfx2d-squash.md) |
| Build 16- or 47-tile atlases and 2:1 isometric packs, check seams and write Tiled and Godot metadata. | Works | `sprite2d_isotiles.py` | [Tiles](../references/sprite2d-isotiles.md) |
| Describe cubic Bézier puppets on SVG group bones and interpolate shape keys across unequal segment counts with arc-length resampling. Lottie profiles remain contract-only. | Works | `vector_rig2d.py validate --file FILE`, `vector_rig2d_morph.interpolate_shape_key` | [Vector rigs](../references/vector-rig2d-contracts.md) |
| Bind supported SVG artwork and evaluate cubic outlines at an explicit bone pose. | Works | `vector_rig2d_bind.bind_svg` and `evaluate_outlines` | [SVG binding](../references/vector-rig2d-contracts.md#binding-svg-artwork) |
| Bake a vector puppet at multiple resolutions (rest pose only). | Works | `vector_rig2d.py bake-multidpi --rig RIG.json --scales 1,2,4 --destination DIR` | [Multi-DPI baking](../references/vector-rig2d-contracts.md#rest-pose-multi-dpi-baking) |
| Pack a PNG or SVG frame with fixed corners and detected or explicit margins. | Works | `vector_rig2d.py pack-nineslice --input FRAME.png --destination NEW_DIR` | [Nine-slice packing](../references/vector-rig2d-contracts.md#packing-a-nine-slice-frame) |
| Validate bone and shape key tracks for a 2D vector puppet. | Contract only | `vector_clip2d.py validate --file CLIP.json [--rig RIG.json]` | [Vector puppet clips](../references/vector-clip2d-contracts.md) |

## Decomposition

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Preserve a PNG, JPEG or WebP at native resolution. Extract observed pixels into transparent crops with full-size masks, placement, hierarchy, pivots, confidence and source hashes. Pixel art keeps its palette and nearest-neighbor previews. | Works | `hatch.py decompose --source IMAGE --run-dir DIR` | [Components](../references/character-decomposition.md) |
| Identify foreground offline and retain unassigned pixels. Use masks and labels to separate touching parts or group disconnected ones. Recomposition alone cannot establish anatomy. | Works | `hatch.py decompose-annotate` | [Annotation](../references/character-decomposition.md#supply-semantic-annotations) |
| Resume coarse OpenCV face and eye detection or check external proposals. All proposals await review. | Works | `decomposition_analysis.py` | [Analysis](../references/decomposition-analysis.md) |
| Inspect isolated parts, split or merge masks, change names, categories, order, attachments and pivots, undo or restore. Apply downloaded verdicts through the controller. Source hashes protect unaffected approvals during repairs. | Works | `hatch.py decompose-review-ui`, `decompose-review`, `decompose-restore` | [Corrections](../references/character-decomposition.md#inspect-and-correct) |
| Recolor, hide, move or reorder layers and keep inferred areas separate. Hidden-area reconstruction needs opt-in and an external handoff. | Works | `decomposition_layers.py`, `decomposition_assisted.py` | [Reconstruction](../references/character-decomposition.md) |
| Check `decomposition.json`, `identity.json`, deterministic comparisons, coverage and overlap. Measure semantic labels against independent evidence. | Works | `hatch.py decompose-validate`, `decomposition_quality.py` | [Quality protocol](../references/decomposition-quality-protocol.md) |
| Export and reload portable layers and prepare a forward run. The creature fixture imports the base and leaves animation pending. | Works | `hatch.py decompose-prepare`, `python examples/decomposition/build_fixture.py --case creature --output-dir DIR` | [Reuse](../references/character-decomposition.md#export-reload-and-forward-reuse), [integration](../references/decomposition-integration-validation.md) |

## Casts and scenes

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Version projects and layered characters, bind generated art, reuse clips and independent tracks for dialogue, walking, reactions, prop transfers and camera cuts. Check coverage and review affected work without installing a pet. | Works | `production.py`, `production_performance.py` | [Cast](../references/cast-production.md), [contracts](../references/production-contracts.md), [operations](../references/production-operations.md), [traceability](../references/production-traceability.md) |
| Verify five ordinary Git file bundles and restore Milo and Luma to a new folder without LFS, private storage or model access. Both films share one frontal rig per character, 20 clips and editable dialogue for the seed handoff and garden scene. Missing originals stop restoration. The 20 historical assistant reviews and hashed inspection images do not confer human approval. The four views are design references and changes need fresh review. | Works | `production_sources.py verify-delivery`, `restore-pilot --destination DIR` | [Recipe](../references/production-pilot.md), [public validation](../references/production-public-validation.md), [films and layers](../examples/production-pilot/README.md), [recovery](../DELIVERY_STATUS.md) |
| Rebuild three synthetic scenes with layered acting, full-frame replacements and synthetic reviews. | Works | `production_regression_demo.py --output-dir DIR --movie` | [Regression](../references/production-pilot.md#reproduce-the-synthetic-demonstration) |
| Export PNG/WAV and layered OpenRaster for Krita. A native test is separate. | Works | `production.py export-editor` | [Validation](../references/production-validation.md), [handoff](../references/production-rendering.md) |

## 3D rigs and animation

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Preserve GLB, glTF, OBJ or packed Blender sources, fit editable humanoid, quadruped, six-legged winged, robotic or custom skeletons, normalize weights and review corrections locally. | Works | `hatch.py rig doctor`, then `rig.py` with `import`, `auto`, `weights`, `validate`, `review-ui` | [Setup, commands and API](../references/3d-rigging.md) |
| Animate with FK, spatial IK, contacts and expressions, retarget proportions and map available clips to states with explicit gaps. | Works | `rig.py animate`, `retarget`, `state-map` | [Rig workflow](../references/rig-workflow.md) |
| Render rigs, export animated GLB and reopen Blender files. [Evidence](../examples/rig-3d/acceptance.json) covers three procedural characters with six motions each, a mechanical fixture and two retargets. Art approval is pending. | Works | `rig.py render`, `export`, `demo` | [Acceptance](../references/3d-rigging-acceptance.md) |
| Render transparent 3D frames into a 2D run for normal extraction and review. | Works | `rig_2d_bridge.py` | [Import](../references/rig-2d-bridge.md) |
| Validate versioned Animation3D documents and sample bone and morph channels at exact rational times. | Works | `animation3d.py capabilities`, `validate --file FILE`, `sample` | [Tracks](../references/3d-animation-contracts.md) |
| Coordinate one or mutual gaze between independently moving native rig actors at an exact scene time, using explicit partner bone or socket targets. | Works | `animation3d_partner_gaze` | [Partner gaze](../references/animation3d-partner-gaze.md) |
| Validate NLA timeline and F-curve documents, including ordered keys and strip overlap rules. | Contract only | `nla_animation.py capabilities`, `validate --file FILE`, `nla_contracts.schemas()` | [NLA contracts](../references/3d-animation-contracts.md#nla-timeline-and-curves) |
| Edit, blend, mirror, compare and store poses. | Works | `animation3d_poses` | [Pose library](../references/3d-animation-poses.md) |
| Sample deterministic rest-relative breathing and body sway for explicitly selected torso bones, then bake editable native rig tracks. | Works | `animation3d_idle_motion` | [Idle motion](../references/animation3d-idle-motion.md) |

## 3D models, scenes, materials, cameras

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Inspect providers and formats, check requests, lifecycle records, hashes and decoded geometry. Structural checks skip payloads and no provider runs. Corrupt required files fail full verification. | Works | `model3d_discovery_cli.py`, `model3d.py capabilities`, `model3d.py validate --file examples/model3d-contracts/robotic.json --root .` | [Discovery](../references/model3d/discovery.md), [validation](../references/model3d-contracts.md), [example](../examples/model3d-contracts/README.md) |
| Create editable primitives, preserve local source bytes, convert units, axes and pivots, measure topology and verify GLB, glTF and OBJ exports in 18 fixture round trips. | Works | `model3d.py mesh capabilities`, `demonstrate_model3d_mesh.py --destination NEW_DIR` | [Meshes](../references/model3d/mesh-foundation.md), [primitives](../references/model3d-primitives.md) |
| Validate bounded mesh-repair specs and diagnostic reports with portable file references, required hashes and report-to-spec consistency checks against verified spec bytes; `--structural-only` skips byte verification. Repair operations are not executed and mesh geometry is not independently measured. | Contract only | `mesh_repair.py capabilities`, `mesh_repair.py validate --file FILE` | [Mesh repair validation](../references/mesh-repair-validation.md), [Model3D contracts](../references/model3d-contracts.md) |
| Read and write PLY meshes and point clouds in Python. | Works | `model3d_ply` | [PLY](../references/model3d/ply.md) |
| Verify project dependencies, convert Blender and glTF transforms, edit hierarchies transactionally, import GLB/glTF and snapshot immutable nested prefabs. | Works | `scene3d_contracts.py`, `scene3d_edit.py` | [Documents](../references/scene3d-contracts.md), [service](../references/scene3d-service.md), [capture](../references/scene3d-capture.md) |
| Compare two studio projects and report changed targets and downstream staleness; plan target order and available input and dependency hashes. Build execution is not available until a runner exists. | Works | `studio diff --old OLD --new NEW [--json]`; `studio build --file PROJECT --dry-run [--target NAME] [--jobs 1–64]` | No guide yet |
| Build editable meshes and terrain from seeded recipes, including fantasy and science-fiction environments. | Works | `scene3d_environment.create_environment` | [Geometry](../references/scene3d-environment.md), [catalog](../references/scene3d-catalog.md) |
| Evaluate shot frames with node tracks, native clips and per-instance material choices. | Works | `scene3d_evaluate.evaluate_scene`, `scene3d_materials` | [Playback](../references/3d-animation-contracts.md#play-node-tracks-in-a-scene3d-shot), [materials](../references/scene3d-material-projection.md) |
| Validate records for branching trees, leaves, climbing vines and looping wind. No plants are generated. | Contract only | `botany.py validate --file FILE` | [Plant contracts](../references/botany-contracts.md) |
| Validate feature control frames and directional tolerance stack-up records offline, including ordered datum references, limits and bounded sampling settings. No geometric evaluation or stack solving is performed. | Contract only | `cad_tolerance.py capabilities`, `cad_tolerance.py validate --file FILE` | No guide yet |
| Check physical material values, estimates and sources without a preset library or rendering. | Contract only | `pbr_library_contracts.py validate --file PRESET` | [PBR presets](../references/pbr-material-presets.md) |
| Build Blender shaders and evaluate animated material and light parameters. | Works | `lookdev_blender`, `lookdev_tracks` | [Shaders](../references/lookdev-blender.md), [parameters](../references/lookdev-contracts.md) |
| Process textures and UVs and generate seeded hair-card maps. | Works | `lookdev_textures`, `groom_textures.py` | [Texture operations](../references/lookdev-textures.md) |
| Build bounded, deterministic eight-bit PNG mip derivative sets from exact texture source bytes. | Works | `lookdev_mip_assets.build_mip_assets` | [Compressed mip assets](../references/lookdev-mip-assets.md) |
| Size and power studio lights from subject bounds. | Works | `lookdev_gaffer_presets` | [Lights](../references/lookdev-gaffer.md) |
| Rotate scene-linear equirectangular HDR images and adjust their exposure in memory. | Works | `lookdev_hdri_gen.transform` | [HDRI yaw and exposure](../references/lookdev-hdri.md#python) |
| Apply style recipes and grade colors with 3D lookup tables. | Works | `lookdev_styles`, `lookdev_cube_lut` | [Styles](../references/lookdev-styles.md), [LUTs](../references/lookdev-cube-lut.md) |
| Compute perspective and orthographic projections and translate optics to Blender. | Works | `camera3d_math`, `camera3d_blender` | [Optics](../references/camera3d-optics.md) |
| Describe camera paths and constraints. | Contract only | `camera3d_contracts` | [Cameras](../references/camera3d-contracts.md) |
| Validate Camera3D stereo rigs, cubemaps, VR180 and 360 panoramas without rendering. | Contract only | `camera3d_stereo.py validate --file FILE` | [Stereo and 360 panorama contracts](../references/camera3d-stereo-contracts.md) |
| Describe cinematic effect stacks, immutable references and allowed operations without executing effects. | Contract only | `cinematics3d_contracts.py --validate FILE` | [Effects](../references/cinematics3d-contracts.md) |
| Meter straight scene-linear cinematic RGBA frames and produce smoothed shot exposure stops. | Works | `cinematics3d_autoexposure.AutoExposure` | [Exposure metering](../references/cinematics3d-contracts.md#shot-level-exposure-meter) |
| Validate Render3D requests and freeze rig or Scene3D dependencies with project, scene, shot and camera IDs. | Works | `render3d.py snapshot-rig`, `snapshot-scene` | [Snapshots](../references/render3d-contracts.md) |
| Preview a saved Render3D pass with explicit display mappings and bounded PNG output. | Works | `render3d.py preview` | [Preview](../references/render3d-preview.md) |
| Independently verify supplied PNG or EXR outputs. | Works | `render3d_verify` | [Verification](../references/render3d-verification.md) |
| Compare supplied RGBA arrays across explicitly tagged CPU and GPU devices with RMSE, SSIM and silhouette admission thresholds; synthetic comparisons do not prove real GPU rendering. | Works | `render3d_determinism` | [Verification](../references/render3d-verification.md) |
| Edit a complete 3D scene interactively. | Planned | None | [Scene scope](../references/scene3d-service.md) |
| Author a full animation timeline. | Planned | None | [Animation scope](../references/3d-animation-contracts.md) |
| Render a production cinematic from a 3D scene through final silent delivery. | Planned | None | [Render scope](../references/render3d-contracts.md) |

## Physics

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Validate world settings separately from solver availability. | Contract only | `physics_contracts.validate_contract` | [Audit](../references/physics-3d-audit.md), [configuration](../references/physics-3d-contracts.md) |
| Run bounded rigid-body simulations in Blender or PyBullet DIRECT, check collisions and verify timed caches. | Works | `physics_backends`, `physics_rigid` | [Workers](../references/physics-backends.md), [timing](../references/physics-timing.md), [controls](../references/physics-rigid-bodies.md) |
| Replay a verified DIRECT cache in Blender. | Works | `physics_rigid_render.render_direct_cache` | [Replay](../references/physics-rigid-replay.md) |
| Simulate point particles in a separate CPU worker. | Works | `physics_particles.ParticleBackend` | [Particles](../references/physics-particles.md) |

## Video

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Render resumable PNG/PCM masters and optional H.264/AAC review movies. Use offline frames and PCM for exact timing. | Works | `production.py render --project DIR --scene ID --destination NEW_DIR` with optional `--video` | [Rendering](../references/production-rendering.md) |
| Scrub, step, seek audio, toggle tracks and pin comparisons in each rendered scene’s `preview.html`. | Works | `production_render.write_preview`, then `python -m http.server 8765 --bind 127.0.0.1 --directory DIR` | [Local preview](../references/production-rendering.md#review-actual-output-locally) |
| Export SRT/WebVTT from authored dialogue. | Works | `production_subtitles.py` | [Timing and captions](../references/production-rendering.md) |
| Check archive restoration, both PCM masters, all 696 frames, reuse and both handoffs for [Seed Exchange](../examples/production-pilot/media/seed-exchange.mp4) (36 s, 432 frames) and [Garden Promise](../examples/production-pilot/media/garden-promise.mp4) (22 s, 264 frames). Tests default to 2D. Add `--test-scope all` for every top-level test module. | Works | `verify_public_delivery.py --destination DIR --tests --render --video` | [Tools, strict skips and reports](../references/production-public-validation.md) |
| Encode opaque PNG sequences as silent H.264 MP4 or VP9 WebM. Verify decoded frames and timestamps and reject audio before publishing. No HDR or EXR output. | Works | `silent_video.py` with FFmpeg and ffprobe | [API](../references/silent-video.md), [tests](../references/silent-video-capability-tests.md) |

## Assets, planning and continuity

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Import, store and check normalized GLB assets. Bind exact versions, promote and roll back. | Works | `asset_library.py`, `asset_library_import.py`, `asset_library_validation.py`, `asset_library_versions.py` | [Library](../references/asset-library-foundation.md), [storage](../references/asset-library-storage.md), [checks](../references/asset-library-validation.md), [versions](../references/asset-library-versions.md) |
| Plan two silent shots of robots exploring a laboratory using restricted wording. Check evidence, compile dependencies and trace affected work. | Works | `director_planner.py`, `director_graph.py` | [Intent](../references/director-contracts.md), [grammar](../references/director-local-planner.md), [capabilities](../references/director-capabilities.md), [budget](../references/director-budget.md), [graph](../references/director-graph.md) |
| Reserve and settle resource budgets, reconcile retries and retain evidence. | Works | `director_budget.BudgetLedger` | [Budget](../references/director-budget.md) |
| Build two procedural robots, a lab and a key as test assets. | Works | `director_assets.py` | [Assets](../references/director-assets.md) |
| Track identity revisions, migrate bindings and compare actual geometry, materials and landmarks. | Works | `continuity_registry.py`, `continuity_inspection.py` | [Identities](../references/continuity-contracts.md), [inspection](../references/continuity-inspection.md), [checks](../references/continuity-capability-admission.md) |
| Describe continuity events and snapshots. | Contract only | `continuity_contracts.py` | [Records](../references/continuity-contracts.md) |
| Replay continuity across shots. | Planned | None | [Timelines](../references/continuity-temporal.md) |
| Direct an entire 3D film from an unrestricted request. | Planned | None | [Director audit for issue #23](../references/director-baseline.md), [remaining work](../references/director-requirements-map.md) |
| Draw manifest dependencies as Mermaid or Graphviz DOT. | Works | `studio_graph_viz.py` | [Graphs](../references/3d-foundations.md) |
| Store finished outputs locally and restore them under size and entry limits. | Works | `studio_artifact_cache.ArtifactCache` | [Cache](../references/studio-artifact-cache.md) |
| Publish verified files and directories with platform-specific safeguards. | Works | `atomic_publish.py`, `atomic_windows.py` | [Publication](../references/atomic-publication.md), [Windows](../references/atomic-windows-publication.md) |

## Other contracts

| Capability | Status | Command or module | Guide |
| --- | --- | --- | --- |
| Check flat pattern panels, seams, tacks and cloth materials; mesh bounded simple panels through a Python API. Internal cutouts, darts and tacks are not meshed; no sewing or draping. | Works | `cloth_pattern.py validate --file FILE`, `cloth_pattern_mesh.mesh_pattern` (Python API) | [Patterns](../references/cloth-pattern-contracts.md) |
| Check lettering on lines or curves, beveled letters and engraved, raised or cut-out signs. No glyphs, meshes or plates produced. | Contract only | `typography.py validate --file FILE` | [Typography](../references/typography-contracts.md) |
| Validate surface materials, a box-shaped room and its impulse response. Predict decay time. No reverb is generated and silent video stays silent. | Contract only | `acoustic.py validate --file FILE` | [Room acoustics](../references/acoustic-contracts.md) |
| Import type 0 and type 1 Standard MIDI files as sequence records with conversion notices. | Works | `midi_smf.read_smf(path)` | [MIDI import](../references/midi-contracts.md#from-and-to-a-midi-file) |
| Serialize type 0 and 1 MIDI and optionally quantize note starts. | Works | `midi_smf.write_smf`, `midi_smf.quantize_starts` | [MIDI export](../references/midi-contracts.md#from-and-to-a-midi-file) |
| Check linked sequences, synth patches and score arrangements. No audio synthesis. | Contract only | `midi_seq.py validate --file FILE` | [Music](../references/midi-contracts.md) |
| Validate 3D editor projects, sessions and runtime state. | Contract only | `editor3d_contracts.py`, `editor3d_adapters.py` | [3D conventions](../references/3d-foundations.md), [editor design](scene-editor/architecture.md) |
| Author CAD or USD assets with OpenSCAD, FreeCAD, CadQuery/OCP or OpenUSD (`usd-core`). No installation needed today. | Planned | None | [Format scope](../references/model3d/discovery.md) |

## Pipeline scripts

| Script | Job |
| --- | --- |
| `scripts/hatch.py` | Locked lifecycle, imagegen/import handoffs, identity, review, archives, budgets, packaging and optional install/rollback |
| `scripts/profile_spec.py` | Validates Codex and custom 2D animation profiles |
| `scripts/state_catalog.py` | Searches definitions and packs, checks anatomy/props, and compiles bounded custom profiles and recipes |
| `scripts/state_selection.py` | Binds original catalog selection evidence to preparation, review and exports |
| `scripts/prepare_pet_run.py` | Prepares profile-driven prompts, constraints, layout guides and jobs |
| `scripts/style_registry.py` | Validates declarative styles/modifiers, searches metadata and freezes reproducible style contracts |
| `scripts/generate_style_reference.py` | Generates the complete category/ID reference and checks documentation drift |
| `scripts/derive_running_left_from_running_right.py` | Compatibility wrapper for approved controller mirroring |
| `scripts/extract_strip_frames.py` | Conservative slots, shared viewport/scale, masking and hash provenance |
| `scripts/inspect_frames.py` | Exact files/provenance, geometry, temporal and consistency measurements |
| `scripts/compose_atlas.py` | Composes a profile-sized PNG atlas (1536×1872 for Codex) with optional lossless WebP via `--webp-output` |
| `scripts/export_game_2d.py` | Aseprite and TexturePacker JSON for an existing atlas, whose pixels stay unchanged |
| `scripts/validate_atlas.py` | Checks geometry, used and unused cells, and transparency |
| `scripts/make_contact_sheet.py` | Lays out every frame on one sheet for a human-eye check |
| `scripts/render_animation_previews.py` | Renders one GIF per row so motion can be judged |
| `scripts/export_assets.py` | Frames, atlas, stills, GIF/WebP and bounded browser state-machine playback |
| `scripts/vfx2d_bubbles.py` | Draws speech, thought and shout [bubbles](../references/vfx2d-bubbles.md) with fitted text and a tail pointing to the speaker, as SVG and PNG |
| `scripts/asset_exporters.py` | Printable cards, flipbooks, boards, stimuli, Xcursor and craft grids |
| `scripts/vfx2d_particles.py` | Draws seeded dust, spark, sparkle, smoke and speed-line [effect strips](../references/vfx2d-particles.md) |
| `scripts/demonstrate.py` | Ten purpose fixtures plus five state selections with `--all` |
| `scripts/demonstrate_states.py` | Five catalog-to-profile import, extraction, review and export demonstrations |
| `scripts/production.py` | Project/cast validation, coverage, generation bindings, versioned imports, scoped reviews, impact, rendering and archive CLI |
| `scripts/production_contracts.py` / `scripts/production_performance.py` | Portable cast/clip/scene contracts, independent tracks, motion, dialogue, interaction and continuity evaluation |
| `scripts/production_render.py` / `scripts/production_adapter.py` | Deterministic PNG/PCM masters, resumable rendering, local preview and tested PNG/WAV/OpenRaster handoff |
| `scripts/production_demo.py` / `scripts/production_regression_demo.py` | Retained production-art pilot and separate model-free regression scenes |
| `scripts/production_sources.py` / `scripts/production_bundle.py` | Exact source transport and verified complete-project bundle transport |
| `scripts/character_decomposition.py` | Source-preserving character import, semantic component extraction, deterministic reconstruction and validation |
| `scripts/vfx2d_compositor.py` | Adds a ground shadow, a rim light and a glow to a [transparent drawing](../references/vfx2d-compositor.md) |
| `scripts/decomposition_masks.py` / `scripts/decomposition_spec.py` | Bounded source-space masks and strict extensible character contracts |
| `scripts/decomposition_review.py` | Source-bound component corrections, review evidence and revision restoration |
| `scripts/decomposition_package.py` / `scripts/decomposition_reuse.py` | Validated portable layer packages and provenance-tracked forward generation inputs |
| `scripts/sprite2d_isotiles.py` | [16/47-tile auto-tile atlases and 2:1 isometric tile packs](../references/sprite2d-isotiles.md) with exact seam checks and Tiled/Godot metadata |

[Setup](setup.md) lists the environments, optional tools and check commands.

## Adding a capability

Add one row to the matching table here and link its guide in `references/`. Change the README only when a whole new kind of work becomes possible.
