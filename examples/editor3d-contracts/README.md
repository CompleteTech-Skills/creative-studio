# Editor contract fixtures

These self-authored engineering fixtures exercise the #99 editor binding contract.
They are not an editable scene, browser demo or accepted production artwork.

`project.json`, `scene.json`, `node.json`, and `asset.json` form an exact editor
binding closure. The asset pins actual bytes from the retained Model3D robotic
manifest. The scene pins an intentionally missing Scene3D document; the absent
`unavailable/scene.json` must never be generated or relabeled as a native scene.
`animation.json` is a standalone root example not bound in that base project.
The other roots illustrate intent/revision/session/derived/service records;
`response.json` explicitly records unavailable execution.

Run `python scripts/editor3d_contracts.py --validate FILE` for one root. If the
file cannot be opened, the `EDITOR3D_FILE` report gives the system's reason and
the document basename. On Windows, all path styles use Windows basename rules
to strip native directories. On POSIX, the default `auto` mode recognizes
drive-prefixed paths, backslash-rooted paths, mixed-separator UNC paths, and
paths containing backslashes with no forward slashes as Windows spellings.
Other spellings use POSIX rules, including `./` and `../` relative paths and
double-slash paths that use only forward slashes.

For an ambiguous spelling on POSIX, pass `--path-style posix` or
`--path-style windows`. The CLI option requires `--validate FILE`. Python callers
can pass the same value as the `path_style` keyword to `load_document`. The
setting controls the reported name only. On POSIX, `//server/share/report\2026.json`
gives `report\2026.json` with `posix` and `2026.json` with `windows`. Pass the
original spelling as a string to preserve prefixes such as `./` that `Path` removes.

Run `test_rig_editor3d_contracts` for relational closure and negative controls. Structural
admission and exact JSON hashes cannot establish native resource truth, actual
persistence, rendering, browser behavior, source licensing or visual approval.
See `docs/scene-editor/architecture.md` for authority and operation boundaries.
