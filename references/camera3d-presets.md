# Camera3D preset resolution

A preset is an immutable, versioned recipe for starting repeated shots from one
published camera. It names that camera by its complete registry reference and
may override only its local transform and optics reference. Preset resolution
does not edit or republish either source document.

## Resolve a preset

Load a registry with `camera3d_contracts.load_registry(root, registry)` and pass
the same root and registry plus the exact preset identity to
`camera3d_presets.resolve_preset`. Identity includes kind, ID, and version;
there is no `latest` lookup. The resolver uses the verified registry snapshot,
so stale file hashes, missing references, and mismatched identities are errors.

The returned mapping contains detached, validated effective camera settings at
`result['camera']`. It also names the same settings under `derived_settings`,
the preset and source camera references under `published_resources`, and the
retained parent/animation references under `bindings`. The effective transform
is the preset override when present, otherwise the source camera transform.
The effective optics reference is the preset override when present, otherwise
the source camera's optics reference. All other camera settings are retained.
An empty override therefore resolves to the source camera settings.

The result distinguishes derived settings from published resources. The
effective camera settings are derived in memory; they are not a new published
camera document and do not acquire a new resource identity or content hash.
The source camera and preset identities remain available as provenance. Each
call returns detached data, so editing a result cannot mutate the registry
documents or affect a later resolution.

The camera's parent binding and animation reference are preserved unchanged.
Resolution does not look up a scene node's evaluated transform, evaluate
animation, run constraints, or claim that either binding was executed. A
consumer that needs a world camera transform must obtain the appropriate
parent state and combine it under its owning scene/animation contract.

## Project a point

For a static, unparented camera, `camera3d_math.world_transform` converts the
resolved local transform to a camera world matrix. Look up the optics document
in the verified registry documents using
`result['published_resources']['effective_optics']`, then derive a projection
matrix with `camera3d_math.projection_matrix(optics, render)`. The following example
projects a world-space point to top-left-origin pixel-edge coordinates:

```python
import camera3d_math

world = camera3d_math.world_transform(resolved['camera']['transform'])
projection = camera3d_math.projection_matrix(optics, render)
sample = camera3d_math.project(
    [0.0, 0.0, -5.0], world, projection, render['width'], render['height'])
print(sample['pixel'], sample['inside'])
```

`project` also returns NDC coordinates, camera-space distance in meters, and an
`inside` flag. A parented camera needs an explicitly supplied evaluated parent
world transform when composing its world matrix; preset resolution itself does
not provide one. Projection is numerical camera math and does not render an
image or execute animation.

Presets do not override paths, smoothing, rig motion, or rendering. They do not
add an animation or constraint evaluator, a scene loader, or a publication
workflow. See [Camera3D contracts](camera3d-contracts.md) for registry
references and [Camera3D optics](camera3d-optics.md) for projection details.
