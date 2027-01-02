# Exporting resolved LookDev materials to GLB

`lookdev_material_export.py` binds constant LookDev surface factors to native,
unrigged `rig_models.Geometry` meshes and writes a self-contained GLB. It uses
`Registry.effective_material()` to resolve inherited material instances and
variants, `lookdev_gltf_pbr.translate_material()` to translate supported
factors, and `rig_gltf.build_static_gltf()` to encode geometry. The exporter
does not create or replace a LookDev registry.

## API

```python
from pathlib import Path

from lookdev_contracts import Registry
from lookdev_material_export import export_materials
from rig_models import Geometry, Mesh
import numpy as np

registry = Registry([
    ("materials/body.json", body_resource_bytes),
    ("materials/body-instance.json", instance_resource_bytes),
])
geometry = Geometry([
    Mesh("body", np.asarray(positions), np.asarray(triangles)),
])
bindings = {
    "body": registry.reference("body-instance", "1.0.0"),
}
report = export_materials(geometry, registry, bindings, Path("body.glb"))
print(report["output"]["sha256"])
```

Each mesh id must have exactly one explicit binding to a resource reference
from the supplied registry. References use the registry's exact `{id, version,
path, sha256, kind}` identity; stale, unknown, extra, or missing bindings fail
the export. Identical resolved materials share one glTF material entry. The
exporter preserves mesh-to-material assignments on each mesh primitive.

For materials with a volume, provide `mesh_to_world` as a mapping from mesh id
to the effective 3×3 linear transform from mesh coordinates to meters:

```python
report = export_materials(
    geometry, registry, bindings, Path("body.glb"),
    mesh_to_world={"body": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
)
```

Volume thickness is converted through this transform. The transform must be
finite, positive, uniform, and axis aligned. It must include the complete
ancestor and unit conversion, and match the geometry transform used by the
export. The exporter preserves supplied 3×3 transforms on the corresponding
GLB mesh nodes. Bake rotation, shear, reflection, and nonuniform scale into
geometry before exporting volume materials. When omitted, the transform is
identity.

The returned loss report identifies source material revisions and the actual
written GLB digest, and lists unsupported features. A JSON loss report is also
written alongside the GLB as `<destination>.loss.json`. The export fails before
publishing when any required mesh binding or material feature cannot be
honored. Use the reported digest to identify the output bytes; a successful
export does not represent renderer validation or artistic approval.

## Supported factors and limits

The translator handles constant metallic-roughness factors, IOR, clearcoat,
transmission, volume under the transform requirements above, alpha mask/blend,
and double-sided state. Used `KHR_materials_*` extensions are declared in the
GLB. Unsupported requirements and active unsupported surface lobes are
rejected rather than silently approximated.

Texture slots, embedded surface textures, normal/height/occlusion maps,
displacement, material graphs, and active specular, emission, subsurface,
sheen, anisotropy, or iridescence lobes are outside this exporter. Shader
translation, texture baking, lighting, and rendering remain with their
respective owners. An inherited variant or instance can be exported when its
resolved effective surface is supported.

The input is static geometry. This interface does not export a rig, skin,
animation, or renderer-specific shader graph. For low-level factor conversion,
see `lookdev_gltf_pbr.translate_material`; for static GLB geometry construction,
see `rig_gltf.build_static_gltf`.
