# Contributing and repository triage

Creative Studio is the repository name. `hatch-pet` remains the compatible skill
name and installation directory. Preserve existing atlas, profile, source,
review, archive and CLI contracts when adding functionality.

The skill name is a documented exception to the rule that a skill's folder and
`name` field match: a checkout named `creative-studio` reports a
`name_consistency` finding because the retained name is `hatch-pet`. Do not
rename the skill to clear it. Check a clone in a folder named `hatch-pet`, as in
a real installation, where the two match:

```bash
git clone https://github.com/CompleteTech-Skills/creative-studio hatch-pet
skillevaluator validate hatch-pet --profile default --tiers 1 -c -r json,markdown -o reports
skillevaluator harness-check hatch-pet -v
```

Keep `SKILL.md` under 15,000 characters, because some harnesses refuse a larger
entry point. Put detail in `references/` and link it directly from `SKILL.md`.

## Before implementation

Find the existing issue and inspect its native parent, sub-issues and blocking
relationships. Read the complete parent requirements and any continuation
comments. Claim a bounded scope in the existing issue or PR; avoid duplicate
controllers, registries, approval stores and parallel implementations of the
same shared interface. Do not infer dependency order from issue numbers.

Existing acquisition claims, immutable source provenance, review records,
exclusive publication and recovery mechanisms remain authoritative. New 3D
interfaces must explicitly convert coordinate and time domains rather than
reinterpret the fixed 2D contracts. General 3D programs remain separate from
the implemented rigging and 2D production capabilities.

## Test environments and gates

The [setup matrix](docs/setup.md#environments-and-optional-tools) lists every
environment and optional tool. Run each gate in its own environment, on Python
3.12. A gate passes when its command exits with 0.

| Check | Environment | Command | Optional tools |
| --- | --- | --- | --- |
| 2D compatibility | `requirements-delivery.txt` | `python scripts/test_rig_gate.py compatibility` | Node and FFmpeg tests skip when missing. The component editor skips with its switch off, even if Chromium is installed. |
| 2D delivery | `requirements-delivery.txt` | `python scripts/verify_public_delivery.py --destination output/delivery-2d --tests --test-scope 2d` | Needs Git, Node, FFmpeg, ffprobe and Chromium; an unexpected skip fails |
| 3D contracts and math | `requirements-rig-test.txt` | `python scripts/test_rig_gate.py schema-math` | Also run `python scripts/generate_schemas.py --check` and `python scripts/generate_rig_templates.py --check` |
| Skinning | `requirements-rig-test.txt` | `python scripts/test_rig_gate.py skinning` | None needed |
| Animation and IK | `requirements-rig-test.txt` | `python scripts/test_rig_gate.py animation-ik` | None needed |
| Import and export | `requirements-rig-test.txt` | `python scripts/test_rig_gate.py interoperability` | Needs Node and the Khronos validator, with `HATCH_RIG_INTEROP_TEST=1` |
| Operations and archives | `requirements-rig-test.txt` | `python scripts/test_rig_gate.py operations-archive` | None needed |
| Studio pack measurements | `requirements-rig-test.txt` | `python scripts/test_rig_gate.py studio-pack` | None needed |
| Model3D | `requirements-rig-test.txt` | `python -m unittest discover -s tests -p "test_model3d_*.py" -v` | Khronos validator tests are skipped when it is missing |
| Everything, with strict skips | `requirements-render3d-test.txt` (includes `requirements-rig-test.txt`) | `python scripts/verify_public_delivery.py --destination output/delivery-all --tests --test-scope all` | Needs Linux, an account other than root, executable `/usr/bin/prlimit`, and the tools and switches for top-level tests below; an unexpected skip fails |

For the CI-equivalent 2D compatibility check, install Chromium in the 2D environment with `python -m playwright install --with-deps chromium` (on Linux), then run `HATCH_DECOMPOSITION_BROWSER_TEST=1 python scripts/test_rig_gate.py compatibility`. With the switch on, missing Chromium is an error. On PowerShell, set `$env:HATCH_DECOMPOSITION_BROWSER_TEST = '1'` before running the gate.

The Blender AssetLibrary check in the [rig workflow](.github/workflows/rig-3d.yml) also requires executable `/usr/bin/prlimit` on Linux; without it three tests skip and strict verification fails.

Other CI checks and their setup are in the [rig workflow](.github/workflows/rig-3d.yml) (including Three.js browser playback), [LookDev](.github/workflows/lookdev-pbr.yml), [physics](.github/workflows/physics-backends.yml), [Scene3D service](.github/workflows/scene3d-service.yml), [silent video](.github/workflows/silent-video.yml), [image analysis](.github/workflows/decomposition-analysis.yml), [Render3D image verification](.github/workflows/render3d-verification.yml), and the remaining [workflows](.github/workflows/).

`--destination` must name a new directory. Add `--render --video` to the 2D
delivery command for the complete gate that CI runs. CI runs the 3D checks as
separate jobs, never as `--test-scope all`.

CI tests every pull request on the latest `main`, so it doesn't test the merge again. The
workflows also run on Mondays and Thursdays. On pull requests the Linux
2D tests run once, in parallel, in the job Existing 2D compatibility. The twice-weekly run
also runs them in a single process.

To run every `tests/test_*.py` file directly in `tests/`, use the last command.
The separate `tests/optional/` suites run in their own workflows, linked above
and in the switch table below. Without every required tool the command ends with
an error, but it still runs the top-level files, and `tests.log` in the destination
lists each failure and skip. Avoid `python -m unittest discover -s tests` for this: it puts
all tests in one process, and the continuity tests that limit the memory of their
own process can then fail.

Some tests stay off until a switch is set to `1`:

| Switch | What it runs | Also set |
| --- | --- | --- |
| `HATCH_DECOMPOSITION_BROWSER_TEST` | Component editor in Chromium; the delivery command sets it itself | |
| `HATCH_RIG_INTEROP_TEST` | Khronos glTF Validator | |
| `HATCH_MODEL3D_SCIPY_TEST` | Explicit SciPy convex-hull collider test in `tests/test_model3d_colliders.py` | Install `requirements-model3d-scipy-test.txt` |
| `HATCH_RIG_BROWSER_TEST` | Three.js playback in Chromium | |
| `HATCH_RIG_BLENDER_TEST` | Rig and scene round trips in Blender | `HATCH_BLENDER` |
| `HATCH_CAMERA3D_BLENDER_TEST` | [Camera optics](references/camera3d-optics.md) in Blender | `HATCH_BLENDER`, `HATCH_CAMERA_TEST_SITE` |
| `HATCH_LOOKDEV_BLENDER_TEST`, `HATCH_LOOKDEV_TEXTURE_TEST` | Material renders in Blender | `HATCH_BLENDER` |
| `HATCH_LOOKDEV_STYLE_TEST` | [Style and OCIO renders](.github/workflows/lookdev-styles.yml) in Blender | Set `HATCH_BLENDER` to the executable and `HATCH_LOOKDEV_BLENDER_PYTHONPATH` to the directory containing Blender’s Python 3.11 `jsonschema` dependencies. Install `OpenEXR==3.3.4` in the test environment. |
| `HATCH_PHYSICS_BACKEND_TEST` | [Physics solvers](references/physics-backends.md) | `HATCH_BLENDER`, `HATCH_PYBULLET_PYTHON` |
| `HATCH_ANALYSIS_BACKEND_TEST` | OpenCV backend in `tests/optional/test_decomposition_analysis_backend.py`; [image analysis job](.github/workflows/decomposition-analysis.yml) | Install `requirements-analysis.txt` |
| `HATCH_FOREGROUND_BACKEND_TEST` | [Foreground instance segmentation](.github/workflows/decomposition-foreground.yml) in `tests/optional/test_decomposition_foreground_backend.py` | On Linux with procfs, install `requirements-foreground.txt` in a separate environment. Set `HATCH_FOREGROUND_WEIGHTS` to the [pinned checkpoint](references/decomposition-foreground.md#provision-explicitly) and `HATCH_FOREGROUND_PENNFUDAN` to the directory containing the verified `FudanPed00001.png` and `FudanPed00001_mask.png` for the two-person test. Optionally set `HATCH_FOREGROUND_EVIDENCE_DIRECTORY` to retain results. |
| `HATCH_SILENT_MEDIA_TEST` | `tests/test_silent_video.py` and native `tests/optional/test_silent_video*native.py`; [silent video job](.github/workflows/silent-video.yml) | FFmpeg and ffprobe |
| `HATCH_SILENT_BLENDER_TEST` | `tests/optional/test_silent_video_blender_adapter.py`; [rig Blender job](.github/workflows/rig-3d.yml) | `HATCH_BLENDER` |
| `HATCH_SCENE3D_WINDOWS_SNAPSHOT` | `tests/optional/test_scene3d_snapshot_publication_windows.py`; [filesystem job](.github/workflows/filesystem-publication.yml) | Windows |
| `HATCH_STORYBOARD_PRINT_TEST` | Chromium PDF page-count check for the storyboard sheet in `tests/test_storyboard_sheet.py` | Playwright Chromium |

In a POSIX shell, put a switch before the command, as in
`HATCH_RIG_INTEROP_TEST=1 python scripts/test_rig_gate.py interoperability`. In
PowerShell, run `$env:HATCH_RIG_INTEROP_TEST = '1'` first.

## Evidence and review

Describe the exact source revision, commands, environment, results and skips.
Keep implemented, tested, independently verified, visually reviewed and
production-approved as distinct claims. A merged PR, schema-valid document,
fixture, generated file or successful unit test does not establish rendering,
solver behavior, external interoperability or artistic acceptance.

Keep historical logs and receipts bound to their original revisions. New
evidence supplements them; it does not rewrite an earlier failure or approval.
For historical path redactions, see the [local path receipt](tests/results/local-path-scrub-20261225/receipt.json)
for #1158 and the [folder name receipt](tests/results/evidence-path-sanitization-1185.json)
for #1185. Where the two overlap, #1185 identifies the current copy.
Use repository-relative paths in new evidence. For paths outside the repository,
use a placeholder such as `<local-work-dir>/inputs/example.json`. Pull request
CI checks added text lines for absolute home-directory paths, including any
added lines in existing receipts.
The tests also scan every tracked text file for local paths. Run
`python scripts/check_evidence_paths.py --tracked HEAD` to check a commit.

The evidence path guard also supports `python scripts/check_evidence_paths.py --tracked`
to scan tracked working-tree files for restricted folder names in raw binary
content, ZIP and TAR members, and gzip, XZ and bzip2 streams. It uses the Python
standard library and applies limits to archive expansion and nesting. The guard
reports an incomplete scan if a recognized stream is corrupt or truncated or if
an archive exceeds either limit. It checks symbolic link targets as text and
scans submodule entries by name. Zstandard-compressed Blender data needs a
separate decompression check; the standard-library guard cannot inspect it.

The existing workflow files define independent 2D, rig/native and Model3D gates.
Preserve optional dependency isolation and all applicable integration gates.
Use PRs for substantial documentation or implementation changes. Check the
current head, discussions and CI again before deciding a PR is ready; a review
or green run on an older head does not qualify a changed head.

Do not merge as part of a triage-only task. Do not force-push shared branches,
delete preservation branches or remove original artifacts to tidy the backlog.

## Labels

Label names use lowercase `dimension:value` syntax. Descriptions start with the
dimension and state an observable meaning. The repository taxonomy has these
independent dimensions:

| Dimension | Policy | Color |
| --- | --- | --- |
| `type:*` | One primary intent: bug, feature, documentation, test, maintenance, security or research | `1d76db` |
| `area:*` | One primary subsystem; add another only for a real interface or independently changed component | `5319e7` |
| `priority:*` | Exactly one for active issues; historical priorities only when justified by evidence | Severity colors below |
| `status:*` | At most one actionable workflow condition on open work; never copy native open/closed/merged state | `f9d0c4` |
| `scope:*` | Optional `program` or `epic`, mutually exclusive, based on native hierarchy | `bfdadc` |

Areas are `2d`, `3d-model`, `rigging`, `animation`, `scene`, `camera`, `lookdev`,
`rendering`, `editor`, `director`, `physics`, `continuity`, `asset-library`,
`delivery`, `infrastructure` and `documentation`. Keep new areas tied to real
architecture rather than individual files or speculative products.

| Priority | Meaning | Color |
| --- | --- | --- |
| `priority:p0` | Immediate security, data loss or critical release blocker | `b60205` |
| `priority:p1` | Major functional blocker or shared prerequisite | `d93f0b` |
| `priority:p2` | Important planned engineering or acceptance work | `fbca04` |
| `priority:p3` | Lower-impact enhancement or maintenance | `c2e0c6` |
| `priority:p4` | Speculative or explicitly deferred work | `e4e669` |

Workflow labels are `needs-triage`, `ready`, `blocked`, `needs-evidence`,
`needs-design`, `needs-review` and `deferred`. `ready` means the bounded issue
has no known unsatisfied prerequisite; it never grants merge approval.
`blocked` needs a concrete prerequisite or blocker, preferably a native edge.
Completed historical items receive no modern workflow label. Conventional
`accessibility`, `good first issue` and `help wanted` remain optional signals;
assign them only when their meaning has been checked.

Maintainers own taxonomy changes. Recheck live labels and item contents before
mutation to preserve concurrent edits. Audit usage before removal; migrate
`bug` to `type:bug`, `documentation` to `type:documentation`, and `enhancement`
to the evidenced primary type. An unused ambiguous `duplicate`, `invalid`,
`question` or `wontfix` label can be retired, but retain the actual disposition
and authoritative issue link in history. Native relationships remain the source
of truth; do not build a disconnected second roadmap or assign every large
feature the highest priority.

## Scanner exceptions

Fix a scanner finding in the source first. If the flagged text must stay, record
an exception, one value at a time:

- `.gitleaksignore` holds Gitleaks false positives in files that do not change.
  Never list a real credential; remove and revoke it instead.
- `pii-waivers.yaml` holds personal-data exceptions for SkillEvaluator, such as
  the addresses in the Flite copyright notice. Each entry names the person who
  reviewed it, or `pending-review`, and expires within a year. The scanner reads
  the file only when it is passed:

```bash
skillevaluator validate . --profile default --tiers 1 -c --pii-waivers pii-waivers.yaml
```

## Security and release governance

Do not post secrets or sensitive exploit details in public issues. Use the
repository's private vulnerability reporting control if enabled, otherwise
establish a private maintainer channel before transmitting sensitive material.
No dedicated security inbox is promised here.

Branch rules, CODEOWNERS, supported Python versions and release approvals must
be established by maintainers around checks that actually run. The absence of
branch protection is not permission to bypass review. Preserve Apache-2.0,
upstream OpenAI skill attribution and separately recorded third-party asset,
speech and dependency licenses. Repository licensing does not silently
relicense imported artwork or third-party components.
