# Codex pets

[Overview](../README.md) · [What works today](capabilities.md) · [Setup](setup.md) · [Workflow commands](../references/workflow.md)

<img src="../assets/art/hero.jpg" alt="A speckled egg cracks open on a moonlit workbench; Pip the hatchling peeks out while tiny sprite frames drift up like fireflies." width="100%">

Codex can show an animated pet that reacts to what it is doing. This guide follows Pip, the pet that this skill hatched for itself, from an idea to an installable package.

## The story of a hatch

<div align="center">
<img src="../assets/art/story-1-ready.jpg" width="24%" alt="Chapter 1: an egg in a nest of sketches and swatches">
<img src="../assets/art/story-2-imagine.jpg" width="24%" alt="Chapter 2: the egg dreams of Pip's silhouette">
<img src="../assets/art/story-3-poses.jpg" width="24%" alt="Chapter 3: nine pose vignettes circle the cracking egg">
<img src="../assets/art/story-4-hatch.jpg" width="24%" alt="Chapter 4: Pip waves atop a quilt of sprite frames">
</div>

### Chapter I · Getting ready
A name, a description, reference art, and a style become a durable request. Brand research retains source attribution and separates inferred guidance from explicit user constraints.

### Chapter II · Imagining the main look
`$imagegen` paints the **canonical base**, a single portrait that every later frame has to match.

### Chapter III · Picturing the poses
Each state gets an animation strip grounded in the base, original references, and a layout guide. Generation can be sequential or delegated when authorized.

### Chapter IV · Hatching
Deterministic scripts preserve motion, validate provenance, compose the atlas, and render review assets. A passing visual review precedes packaging and optional installation.

## The pipeline

```mermaid
flowchart LR
    A([idea · brand · reference]) --> B[hatch.py prepare<br/>profile + prompts + layout guides]
    B --> C[[$imagegen<br/>canonical base]]
    C --> D[[$imagegen ×9<br/>row strips, or 8 with a mirrored left run]]
    D -->|explicit approved mirror| E[hatch.py derive]
    D --> F[extract_strip_frames.py]
    E --> F
    F --> G[inspect_frames.py]
    G --> H[compose_atlas.py]
    H --> I[validate_atlas.py]
    I --> J[make_contact_sheet.py<br/>render_animation_previews.py]
    J --> K{visual QA}
    K -->|fail: repair one row| D
    K -->|pass| L([pet.json + spritesheet.webp])
```

- **Models paint, scripts measure.** Image models never decide atlas geometry. Deterministic code does.
- **One claim per generated image** prevents duplicate generation. A reviewer sees all states and actual timed playback.
- **Identity evidence.** Every row retains canonical references and structured requirements. Visual review must reject drift even when automated checks pass.
- **Repair the row, not the sheet.** A failure regenerates only the smallest scope that broke.

## Nine states, one personality

Codex reads one fixed atlas: **8 columns × 9 rows** of `192×208` cells. Each row is a mood the app can show.

<div align="center">
<table>
<tr>
<td align="center"><img src="../assets/pet/states/idle.gif" width="128" alt="idle"><br><code>idle</code><br><sub>breathing, blinking</sub></td>
<td align="center"><img src="../assets/pet/states/running-right.gif" width="128" alt="running-right"><br><code>running-right</code><br><sub>off to the right</sub></td>
<td align="center"><img src="../assets/pet/states/running-left.gif" width="128" alt="running-left"><br><code>running-left</code><br><sub>and back again</sub></td>
</tr>
<tr>
<td align="center"><img src="../assets/pet/states/waving.gif" width="128" alt="waving"><br><code>waving</code><br><sub>hello!</sub></td>
<td align="center"><img src="../assets/pet/states/jumping.gif" width="128" alt="jumping"><br><code>jumping</code><br><sub>lift, peak, land</sub></td>
<td align="center"><img src="../assets/pet/states/failed.gif" width="128" alt="failed"><br><code>failed</code><br><sub>it happens</sub></td>
</tr>
<tr>
<td align="center"><img src="../assets/pet/states/waiting.gif" width="128" alt="waiting"><br><code>waiting</code><br><sub>needs your input</sub></td>
<td align="center"><img src="../assets/pet/states/running.gif" width="128" alt="running"><br><code>running</code><br><sub>hard at work</sub></td>
<td align="center"><img src="../assets/pet/states/review.gif" width="128" alt="review"><br><code>review</code><br><sub>looking closely</sub></td>
</tr>
</table>
</div>

<details>
<summary><b>See the whole atlas Pip was stitched into</b></summary>
<div align="center">
<img src="../assets/pet/contact-sheet.png" alt="Contact sheet of Pip's 9-row animation atlas" width="100%">
</div>

| Row | State | Frames | Timing |
| ---: | --- | ---: | --- |
| 0 | `idle` | 6 | 280 · 110 · 110 · 140 · 140 · 320 ms |
| 1 | `running-right` | 8 | 120 ms, last 220 ms |
| 2 | `running-left` | 8 | 120 ms, last 220 ms |
| 3 | `waving` | 4 | 140 ms, last 280 ms |
| 4 | `jumping` | 5 | 140 ms, last 280 ms |
| 5 | `failed` | 8 | 140 ms, last 240 ms |
| 6 | `waiting` | 6 | 150 ms, last 260 ms |
| 7 | `running` | 6 | 120 ms, last 220 ms |
| 8 | `review` | 6 | 150 ms, last 280 ms |

Unused cells stay perfectly transparent. The final atlas is `1536×1872`.
</details>

### Inspect Pip

Pip is the bundled historical sample artwork. Check its atlas geometry locally:

```bash
python scripts/validate_atlas.py assets/pet/spritesheet.webp
```

That check does not recreate generation provenance or prove current app integration. New runs use the review and packaging gates described in [the workflow](../references/workflow.md).

## More than nine states

Build custom character profiles from **416 canonical states across 16 categories**, with 408 aliases, sixteen composable packs, fifteen archetype presets, nine animation recipes and nine event/transition recipes. Discover states by action, emotion, family or tags, inspect their key poses and generation requirements, then compile only the states you need. The fixed Codex atlas above remains byte-for-byte unchanged; additional states are for custom profiles and exported consumers.

```bash
python scripts/hatch.py states list
python scripts/hatch.py states search curious
python scripts/hatch.py states packs
python scripts/hatch.py states show running-left
python scripts/hatch.py states compile --selection examples/state-selections/expressive-cat.json --output output/cat-profile.json
```

Compilation produces a strict runtime profile and a separate hash-bound selection manifest, with state/frame counts, raster resource estimates, baseline model-call estimates, dependencies, substitutions and omissions. It performs no model calls. The ordinary prepare → acquire/import → extract → validate → review → export workflow consumes that profile. The manifest accompanies the run, archive and exported assets.

Use an archetype as a starting point, then match its capabilities to the approved reference. Characters without hands, legs, tails, wings or expressive faces can use explicit alternatives. Required props must also appear in the independently supplied identity contract. Directional variants are generated independently; catalog selection never grants mirroring permission.

Worked selections cover a **cat with 25 expressive states**, a comprehensive coding assistant, a game NPC, an OBS mascot, accessible feedback and a reference-based character studio subset. [Character states](../references/character-states.md) documents commands, pack composition, custom definitions, recipes and operational limits. [Validation and acceptance](../references/character-state-validation.md) distinguishes definitions, fixture workflows, reviewed production art and external integrations.

```bash
python scripts/hatch.py states preview curious
python scripts/demonstrate_states.py --all --output-dir output/state-demos
```

The first command reports that artwork is unavailable unless you supply an existing run or export. The second builds explicitly synthetic integration fixtures with inspectable browser previews and review desks. It never presents the fixtures as production character performances.

## Styles

<div align="center">
<img src="../assets/art/styles.jpg" alt="Pip drawn seven ways: pixel, plush, clay, sticker, flat vector, 3D toy, painterly" width="100%">

The original looks remain available: `pixel` · `plush` · `clay` · `sticker` · `flat-vector` · `3d-toy` · `painterly` · `brand-inspired` · `auto`.
</div>

The [versioned style catalog](../references/style-catalog.md) provides **205 selectable entries: 195 distinct techniques, 8 palette/finish treatments and 2 adaptive selectors**, plus **14 separate thematic modifiers**. Explore pixel and game art, cartoons, comics, painting, printmaking, sculpture, textiles, paper craft, glass and unusual materials, historical design, contemporary graphics and electronic techniques. Every entry includes seven specific generation dimensions, avoidances, use cases, limitations and extraction guidance. The illustration above is the retained historical seven-look artwork; it is not a preview of the expanded catalog.

```bash
python scripts/hatch.py styles
python scripts/hatch.py styles --search "felt"
python scripts/hatch.py styles --category printmaking --json
python scripts/hatch.py style --style-preset watercolor
python scripts/hatch.py style-modifiers
python scripts/hatch.py prepare --run-dir output/otter-linocut --pet-name Otter --pet-notes "sleepy otter" --style-preset linocut --style-modifier cozy --style-notes "Keep the approved white ear tip."
```

The Codex profile still requires a **compact, readable silhouette** at `192×208`, a **consistent face, palette, materials and props** across nine rows, and clean transparency. The selected style is saved with a version and content hash and retained through retries, repairs, resume, review, export and packaging. Imported art keeps its origin and approved rendering. Explicit identity and user constraints take precedence over preset guidance. Compatibility warnings flag fragile chroma, scaling, GIF and small-cell combinations; subjective art quality still requires visual review. Transparency that the artwork declares is preserved. In automatic mode, leftover background colour at the edges can still be removed. Explicit profile extraction settings retain precedence. Custom profiles can explicitly permit detached character details.

The [style validation record](../references/style-validation.md) documents the style expansion's 403-test run, independent review, historical compatibility and the distinction between automated fixtures and production artwork. [Combined state and style validation](../references/state-style-integration.md) records the subsequent integration check.

## The finished package

Choose a new local run and package location. Package creation is separate from installing into Codex:

```text
chosen-package-directory/
├── pet.json
└── spritesheet.webp
```

Packages also retain profile, review, metrics, and export metadata. [Cross-platform commands](../references/workflow.md) cover preparation, generation handoffs, resume, repair, review, export, packaging, optional installation, rollback, and cleanup.

For other applications, see [profiles and exports](../references/profiles-and-exports.md). The ten existing character examples remain supported. Ten new [purpose-specific presets and recipes](../references/additional-uses.md) cover assembly cards, educational processes, product variants, flipbooks/zoetropes, communication boards, perception stimuli, graphics regression fixtures, animated cursors, protocols and craft grids. They reuse shared print, data, browser, cursor and grid exporters.

The revised pipeline adds [explicit imports and structured identity](../references/sources-and-identity.md), [source-bound extraction annotations and a local review desk](../references/extraction-and-review.md), [portable archives and operational budgets](../references/portability-and-operations.md), and [bounded state-machine playback](../references/playback-and-extensions.md). Exported files, local adapter tests and external integrations are reported separately; these examples do not establish live integrations.

<div align="center">
<img src="../assets/art/footer.jpg" alt="Pip asleep in an eggshell under a starry sky" width="100%">

<sub>Pip was hatched by <code>hatch-pet</code> itself. The artwork was painted by Codex with <code>$imagegen</code>.</sub>
</div>
