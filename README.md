<!-- showcase:banner:start -->
<p align="center">
  <img src="docs/images/banner.png" alt="creative-studio by CompleteTech LLC" width="100%">
</p>
<!-- showcase:banner:end -->

<!-- showcase:nav:start -->
**CompleteTech LLC Skills** · [What works today](docs/capabilities.md) · [Setup](docs/setup.md) · [Codex pets](docs/codex-pets.md) · [Agent instructions](SKILL.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
<!-- showcase:nav:end -->

<div align="center">

# Creative Studio

<!-- showcase:badges:start -->
![Type: agent skill for Codex](docs/images/badges/type.svg) ![Python 3.12](docs/images/badges/python.svg) ![License: Apache 2.0](docs/images/badges/license.svg)
<!-- showcase:badges:end -->

<!-- showcase:tagline:start -->
**Codex skill for reusable 2D characters, sprite animation, layered productions and optional 3D rigging, with provenance and review workflows.**
<!-- showcase:tagline:end -->

</div>

---

<img src="assets/art/studio.webp" alt="Pip, a small round hatchling with a green sprout, directs a workshop at night. Animation frames rise from a drawing desk, a bear and a rabbit act in a puppet theatre, and a clay figure with a glowing skeleton stands on a turntable." width="100%">

## About

Creative Studio turns an idea, a sketch or finished artwork into characters you can animate and use again. Codex paints the pictures. Scripts do the measuring, cutting, assembling and checking, and record where every picture came from.

It began as a skill that hatches animated pets for Codex. Today it also stages short films with a reusable cast and rigs 3D models.

## What It Does

<table>
<tr>
<td width="33%" valign="top">
<img src="assets/art/characters.webp" alt="Pip paints a portrait of itself while six glowing frames show it running, waving, jumping, sleeping, thinking and cheering." width="100%">

**Characters**

Make a Codex pet, a mascot or game sprites. Choose from 205 styles and 416 defined poses and moods, or split an existing picture into editable layers.

[Hatch a pet](docs/codex-pets.md) · [Split a picture](references/character-decomposition.md)

</td>
<td width="33%" valign="top">
<img src="assets/art/scenes.webp" alt="Pip sits in a director's chair in front of a puppet theatre where a jointed paper bear hands a seed packet to a rabbit." width="100%">

**Scenes**

Give a cast its walks, dialogue, props and camera cuts. Use the same characters and clips again in the next scene and render a film.

[Produce a scene](references/production-pilot.md) · [Reuse a cast](references/cast-production.md)

</td>
<td width="33%" valign="top">
<img src="assets/art/rigs.webp" alt="Pip watches a clay figure on a turntable. One half is solid, the other is clear and shows a glowing skeleton." width="100%">

**3D rigs**

Bring in a GLB, glTF, OBJ or Blender model. Fit a skeleton, animate it and export an animated GLB or an editable Blender file.

[Rig a model](references/rig-workflow.md) · [Full 3D guide](references/3d-rigging.md)

</td>
</tr>
</table>

## See It Work

The pictures above are illustrations. Everything in this section came out of the skill.

<img src="assets/pip-parade.webp" alt="Pip runs in from the left, waves, waits, works, reviews, stumbles, jumps for joy, idles, then runs home." width="100%">

<table>
<tr>
<td width="50%" valign="top">
<a href="examples/production-pilot/media/seed-exchange.mp4"><img src="assets/production-pilot.jpg" alt="Milo the bear and Luma the rabbit share a seed packet in a garden." width="100%"></a>

**Milo and Luma** share one cast across a [36-second film](examples/production-pilot/media/seed-exchange.mp4) and a [22-second film](examples/production-pilot/media/garden-promise.mp4).

</td>
<td width="50%" valign="top">
<a href="examples/rig-3d/README.md"><img src="examples/rig-3d/quadruped/preview/pose-sheet.png" alt="Six poses of a rigged 3D dog: head turn, neutral, sit, tail wag, trot and walk." width="100%"></a>

**A rigged 3D dog** in six poses. It is a synthetic engineering fixture, one of [three demonstration characters](references/3d-rigging-acceptance.md). Its visual approval is still pending.

</td>
</tr>
</table>

## Quick Start

Install the skill into Codex. Its name there is `hatch-pet`.

```bash
git clone https://github.com/CompleteTech-Skills/creative-studio "${CODEX_HOME:-$HOME/.codex}/skills/hatch-pet"
```

From the repository root, these commands check the 2D pipeline. They call no model and install nothing into Codex. The demonstrations write synthetic, labelled artwork with a review desk and `acceptance.json`.

```bash
python -m pip install -r requirements-delivery.txt
python scripts/doctor.py
python scripts/demonstrate.py --all --output-dir output/capability-demos
```

Creating a package and installing it into Codex are separate steps. Then ask for what you want:

```text
Use $hatch-pet to hatch a sleepy otter barista in a plush style.
Use $hatch-pet to make a mascot for Acme Robotics.
Use $hatch-pet to split ./character.png into editable layers.
Use $hatch-pet to rig ./robot.glb and make it walk.
```

Python 3.12 is the tested version. [Ordinary 2D work](references/workflow.md) needs Python 3.10 or later and Pillow 10.1 or later. 3D work, films and Blender files need [optional tools](docs/setup.md#environments-and-optional-tools).

## How It Works

```mermaid
flowchart LR
    A[Idea, sketch<br/>or artwork] --> B[Codex paints<br/>or you import]
    B --> C[Scripts cut,<br/>align and check]
    C --> D{You review}
    D -->|Repair one part| B
    D -->|Approve| E[Export<br/>or package]
```

- **Models paint, scripts measure.** The image model only paints. Frame sizes, timing and atlas layout come from the profile and the scripts.
- **Every picture keeps its origin.** Generated, imported and test artwork stay labelled as such.
- **Repairs stay small.** One bad row or layer is redone, and the approved rest stays.
- **Passing tests is not approval.** Packaging a pet waits for a visual review.

## Current Status

| Area | Today |
| --- | --- |
| 2D characters, pets, effects and tiles | Working |
| Splitting artwork into layers | Working. Naming the parts needs your input or review |
| Cast scenes and films | Working |
| 3D rigging and animation | Working, with optional tools |
| 3D models, scenes, materials and physics | Partly working, as separate tools |
| Sewing patterns, lettering, music and vector puppets | Partly working: checks, bindings, imports and file formats. No sewing, lettering output, audio synthesis or Lottie export |
| Interactive 3D editor and finished 3D films | Planned |

Passing tests and checks do not approve artwork. Image generation runs through the installed `imagegen` skill; the scripts do not call a model API.

[What works today](docs/capabilities.md) lists every capability with its command and guide.

## License

[Apache 2.0](LICENSE.txt). The original pet skill was imported from [openai/skills](https://github.com/openai/skills). CompleteTech LLC names, logos, seals, and brand assets are reserved and are not licensed for reuse except to identify this project.

<!-- showcase:credit:start -->
<!-- generated-by: github-showcase-skill v=1.0.0 std=ct-std-v1 -->
<p align="center"><sub>README styled with <a href="https://github.com/CompleteTech-Skills/github-showcase-skill">github-showcase-skill</a> by CompleteTech LLC · <a href="https://github.com/CompleteTech-Skills/github-showcase-skill#quick-start">Get the skill</a></sub></p>
<!-- showcase:credit:end -->

<!-- showcase:footer:start -->
<p align="center">
  <a href="https://www.complete.tech">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CompleteTech-Skills/github-showcase-skill/main/assets/brand/logo-dark.png">
      <img src="https://raw.githubusercontent.com/CompleteTech-Skills/github-showcase-skill/main/assets/brand/logo.png" alt="CompleteTech LLC" width="200">
    </picture>
  </a>
  <br>
  Built by <a href="https://www.complete.tech">CompleteTech LLC</a> · Innovation at Every Integration
</p>
<!-- showcase:footer:end -->
