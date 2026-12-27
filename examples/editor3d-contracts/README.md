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
a filename when one can be safely identified. On Windows, all path styles use
Windows basename rules. On POSIX, the default `auto` mode uses Windows rules
for drive-letter paths and POSIX rules for other forward-slash-only paths.
It also uses Windows rules for paths containing backslashes. On POSIX, both
`auto` and `windows` report a Windows name only if it is a suffix of the
final POSIX component. For example, `assets/folder\doc.json` reports
`doc.json`, and the `asset` is empty when the interpretations have no shared
filename suffix.

For an ambiguous spelling on POSIX, pass `--path-style posix` or
`--path-style windows`. The CLI option requires `--validate FILE`. Python callers
can pass the same value as the `path_style` keyword to `load_document`. The
setting controls the reported name only. On POSIX, use `posix` to preserve a
literal backslash in a name such as `report\2026.json`.

Run `test_rig_editor3d_contracts` for relational closure and negative controls. Structural
admission and exact JSON hashes cannot establish native resource truth, actual
persistence, rendering, browser behavior, source licensing or visual approval.
See `docs/scene-editor/architecture.md` for authority and operation boundaries.
