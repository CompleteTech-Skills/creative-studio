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

## Cinematic authoring contracts

For cinematic effect configurations, read [cinematic contracts](cinematics3d-contracts.md). Use `cinematics3d_contracts.py` for strict validation and `cinematics3d_example.py` for native-source and relocation checks. Reuse native scene/camera/material/animation/render owners. Registry entries describe parameters, not available renderer features; admission never proves execution. Final cinematic media require independently verified zero audio streams, while legacy audio-capable workflows remain unchanged.

## Volumetric effect contracts

For cloud fields, god-ray rigs, particle splashes, heat haze, caustics or aerial haze, read
[volumetric VFX contracts](vfx-volumetrics-contracts.md). Check a record and the files it declares with
`python scripts/vfx_volumetrics.py validate --file SPEC.json`. No effect runs yet.
