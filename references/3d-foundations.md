# 3D document foundations

Read this before authoring animation, scene, model or cinematic documents. Each section names its complete contract guide.

## Animation3D foundation

Validate separately versioned animation documents with `python scripts/animation3d.py validate --file FILE`; inspect supported operations with `python scripts/animation3d.py capabilities`. The [foundation guide](3d-animation-contracts.md) covers exact rational time, strict contracts and native rig channel sampling. Full timeline, scene evaluation and cinematic rendering remain downstream work.

## Scene3D documents

For additive 3D scene documents, read [Scene3D contracts](scene3d-contracts.md). Use `python scripts/scene3d_contracts.py PROJECT_ROOT` to verify a hash-bound document closure. Use the [Scene3D service](scene3d-service.md) for transactional hierarchy edits, real native imports, immutable nested prefabs and portable snapshots: `python scripts/scene3d_edit.py --project PROJECT_ROOT --scene SCENE.json --evaluate` or a bounded command batch with `--commands BATCH.json --destination NEW_SNAPSHOT`. Graph evaluation is the authored base pose; evaluate retained animation through the native clip owner. Interactive editing, scene geometry construction, scene rendering and visual approval remain separate work. Preserve production v1 pixel fields and use explicit 2D/3D adapters.

## Model3D contract foundation

Use `python scripts/model3d.py validate --file MANIFEST --root PROJECT_ROOT` for
independently versioned Model3D documents and their actual payload closure. Read
[the contract guide](model3d-contracts.md) before authoring manifests.
The validator reuses the existing rig import/geometry authority, checks actual
files in a verified temporary snapshot, and never starts generation or a provider.
`--structural-only` does not prove payload availability. Job/export state, licensing
claims and review references are not authenticated approval. Preserve Y-up/meters/
XYZW conventions and all existing 2D semantics. Do not call this bounded foundation
a complete Model3D generator, asset library, editor, scheduler or renderer.

## Bounded Model3D mesh workflows

For actual primitives and local geometry import/export, read
[mesh foundation](model3d/mesh-foundation.md) and use
`python scripts/model3d.py mesh ...`. Keep native import snapshots alive until
originals are persisted. The standalone import CLI preserves captured original
bytes and receipts beside the derived mesh; its geometry-only exporter rejects
skins/animation rather than dropping them. Explicit basis/unit/pivot transforms
produce copies and never convert 2D coordinates implicitly. Use native owners
for source hierarchies, skinning, animation and camera semantics. This bounded
foundation does not implement reconstruction, model providers or artistic review.

To move, group, hide, split, combine or replace the named parts of a model from
Python, read [editing named parts](model3d/semantic-editing.md).

## Cinematic authoring contracts

For cinematic effect configurations, read [cinematic contracts](cinematics3d-contracts.md). Use `cinematics3d_contracts.py` for strict validation and `cinematics3d_example.py` for native-source and relocation checks. Reuse native scene/camera/material/animation/render owners. Registry entries describe parameters, not available renderer features; admission never proves execution. Final cinematic media require independently verified zero audio streams, while legacy audio-capable workflows remain unchanged.

## Project dependency graphs

`scripts/studio_graph_viz.py` draws what a manifest depends on, as Mermaid or Graphviz DOT text. It reads Model3D, Scene3D, Director, OpenCAD, asset-library and look-development manifests. It follows referenced `.json` files up to 32 MiB when they contain a supported manifest.

```sh
python scripts/studio_graph_viz.py --file MANIFEST --root PROJECT_ROOT
python scripts/studio_graph_viz.py --file MANIFEST --file ANOTHER --format dot --output graph.dot
```

Arrows run from a dependency to the record that uses it, and from a job, export, build or other processing record to the files it made. Other records, Director results included, are drawn as users of every file they name. Each box shows the ID, kind, path relative to the root, first 12 characters of the SHA-256 and one status, which also sets its color:

| Status | Meaning |
| --- | --- |
| `verified` | The bytes match every hash recorded for them. A manifest also passed its own contract. |
| `stale` | A record expects different bytes. The dashed `hash differs` arrow shows which one. |
| `missing` | There is no regular file at the recorded path. |
| `invalid` | The file cannot be read safely, the JSON decoder rejects it, or the manifest fails its contract. The decoder rejects malformed JSON, repeated keys, nonfinite numbers and nesting deeper than 64 levels. |
| `affected` | It depends, directly or not, on something above. A record that already pins the new bytes of a stale file is not affected. |
| `unchecked` | No bytes were compared. This covers files skipped with `--no-check`, asset-library versions without a supplied manifest, and look-development identity and style snapshots, which have no paths. |
| `step` | A planned Director operation, not a file. |

- Paths in the graph are relative to `--root`, which defaults to the folder of the first manifest. Asset-library payload paths are relative to their own manifest. Pass library dependency manifests with `--file` to link them. Byte-identical copies keep their own file nodes and payload paths. Version references link to the first copy read. Different manifests for one asset version or a rejected `--file` manifest cause exit status 2. Validation needs `requirements-rig.txt`, and OpenCAD records also need `scripts/opencad_contracts.py`.
- The same files give the same text on any machine. Graphviz is not needed to write DOT. `--output` never replaces a file, and prints a JSON summary with a count for each status. Punctuation in Mermaid labels is written as `#N;` codes, and control or text-direction characters appear as `U+N`. Mermaid 11.4 through 11.9 can still interpret inline Markdown such as underscores in names. Use DOT when literal labels are needed on those releases.
- **Limits:** 4,096 files, 1 GiB read, 8,192 boxes and 32,768 arrows. Mermaid itself refuses more than 500 arrows or 50,000 characters unless its `maxEdges` and `maxTextSize` settings are raised; use DOT for larger projects.

The graph works at file level. It does not draw parts inside a model, nodes inside a scene or nodes inside a material graph. `verified` means unchanged, not reviewed or approved.
