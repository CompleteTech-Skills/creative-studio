# Setup

[Overview](../README.md) · [What works today](capabilities.md) · [Codex pets](codex-pets.md) · [Contributing](../CONTRIBUTING.md)

The repository is called **Creative Studio**. The installed skill keeps the name `hatch-pet`, so existing prompts, profiles and local installations go on working.

## Install the skill

```bash
git clone https://github.com/CompleteTech-Skills/creative-studio "${CODEX_HOME:-$HOME/.codex}/skills/hatch-pet"
```

Then ask Codex for what you need, starting with `Use $hatch-pet to ...`. Creating a package and installing it into Codex are separate steps. [Workflow commands](../references/workflow.md) cover preparation, resume, repair, review, export, packaging, rollback and cleanup.

### If you see two skills

In a full clone, Codex, Hermes and OpenCode also discover `.agents/skills/agents-sdk/SKILL.md`. This is a separate contributor tool, not a dependency of `hatch-pet`. SkillEvaluator 1.5.0 reports this as `CX-NESTED`, `HM-NESTED` and `OC-NESTED` respectively. These are expected harness exceptions for the full checkout.

To install only `hatch-pet`, run this from a clean checkout **outside** your skills directory. Extract the archive into an empty skills directory. It contains the committed files under `hatch-pet/` except for the contributor skills. Use the full clone for development and Tier 1 scans.

```bash
git archive --prefix=hatch-pet/ -o hatch-pet.tar HEAD -- . ':(exclude).agents/skills'
```

## Check a clone

These are the 2D commands. They call no model and install nothing into Codex.

```bash
python -m pip install -r requirements-delivery.txt
python scripts/doctor.py
python scripts/demonstrate.py --all --output-dir output/capability-demos
python scripts/test_rig_gate.py compatibility
```

Every demonstration writes real files, a review desk and `acceptance.json`. Their artwork is synthetic and labelled so. [Traceability](../references/traceability.md) links each requirement to its tests. The [validation results](../references/validation-results.md) are a record from October 2026 and do not cover later changes.

## Environments and optional tools

Install only the row you need. Ordinary 2D use needs no 3D package, Blender, Node or browser. The tested Python is 3.12, except where a row says otherwise.

| Use | Install with `python -m pip install` | What it adds |
| --- | --- | --- |
| **Minimal 2D**: hatch, export and test the 2D pipeline | `-r requirements-delivery.txt` | Pillow, defusedxml, jsonschema and the Playwright package |
| **3D commands**: `rig.py`, `model3d.py` and other 3D scripts | `"Pillow>=10.1" -r requirements-rig.txt` | NumPy, jsonschema and strict JPEG checks |
| **Full 3D rigging and contract suite** | `-r requirements-rig-test.txt` | The 3D packages, Pillow, defusedxml, Playwright and pygltflib |
| **Render3D image verification and `--test-scope all`** | `-r requirements-render3d-test.txt` | The rig test packages plus OpenEXR and pypng |
| Optional [image analysis](../references/decomposition-analysis.md) | `-r requirements-analysis.txt` | OpenCV |
| Optional [foreground instance segmentation](../references/decomposition-foreground.md) on Linux with procfs | `-r requirements-foreground.txt` | CPU builds of Torch and Torchvision. Download the pinned Mask R-CNN checkpoint separately. |
| Optional [PyBullet physics worker](../references/physics-backends.md) | `-r requirements-physics-pybullet.txt`, on Python 3.11 | PyBullet and its own NumPy |

Give each row its own virtual environment. `requirements-delivery.txt` and `requirements-rig-test.txt` pin different versions, so pip cannot install them together. `requirements-test.txt` only lists the oldest 2D versions; no gate uses it, and it has no 3D packages.

These external tools are optional, and pip does not install them:

| Tool | Tested version | Needed for | Setup |
| --- | --- | --- | --- |
| Blender | 4.5.3 LTS | `.blend` import and export, Blender renders, physics | [Checksum and install guide](../tools/rig/README.md), then set `HATCH_BLENDER` |
| Node.js with the Khronos glTF Validator | Node 22, validator 2.0.0-dev.3.10 | Independent glTF checks; Node alone also runs some 2D tests | `npm ci --ignore-scripts --prefix tools/rig` |
| Playwright Chromium | The build each Playwright version selects | Automated browser tests. Any normal browser opens the local previews | `python -m playwright install chromium`, in **each** environment |
| FFmpeg and ffprobe | No fixed version | Movies and silent video | On `PATH` |
| Krita | No fixed version | One native editor test | On `PATH`, or set `HATCH_KRITA_EXECUTABLE` |
| OpenSCAD, FreeCAD, CadQuery/OCP, OpenUSD (`usd-core`) | None yet | Planned CAD and USD work; no command or gate here runs them | Nothing to install |

`python scripts/doctor.py` and `python scripts/rig.py doctor` report what is installed. [Test environments and gates](../CONTRIBUTING.md#test-environments-and-gates) gives gate commands and links to the remaining CI checks and their setup. The tests do not call imagegen or confer artwork approval, and a skipped optional tool is not an interoperability pass.

`python tests/fixture_workflow.py --output-dir C:/work/hatch-fixture-demo --profile examples/web-status.json` creates a clearly labeled legacy demonstration without calling imagegen or installing a pet.

See [contributor and triage guidance](../CONTRIBUTING.md) for evidence terminology,
label governance and the separation between local tests, CI and production review.
The [24 October repository audit](audits/2026-10-24/README.md) records the
complete issue/PR inventory, subsystem findings and verified governance changes.
