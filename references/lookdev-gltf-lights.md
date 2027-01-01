# Exporting LookDev lighting rigs to glTF

`lookdev_gltf_lights.py` exports a pinned `lighting-rig3d` and its resolved
`light3d` resources as a glTF JSON scene using `KHR_lights_punctual`. It does
not publish files or alter source resources. The exporter consumes the exact
references resolved by `lookdev_contracts.Registry`, so the source pin and its
content hash remain available in the returned sidecar.

## Supported subset and losses

Point, spot and directional lights are supported. Point and spot intensity is
kept in candela and directional intensity in lux. Light color is emitted in
linear RGB, decoding an sRGB source when needed. Translation in meters and the
source XYZW quaternion are retained. Spot inner
and outer cone angles are checked against glTF's valid cone interval before
the export result is produced. Each emitted node points at the index of its
light definition; repeated references can share one light definition while
remaining separate rig entries/nodes.

Area and environment lights do not have a faithful mapping to
`KHR_lights_punctual`. The sidecar explicitly lists those unsupported lights;
they are not silently approximated. Required features other than point, spot,
directional and `punctual-lights` cause an actionable error. A required shadow
feature also fails because the extension cannot preserve that requirement.
Optional shadow settings and emitter radius are listed as losses. The exporter
fails with guidance when the pinned rig has no exportable point, spot or
directional light.

The JSON result is an interchange document; successful export does not
establish renderer support, runtime behavior or visual equivalence.

## Local example

Run from the repository root. The example reads the retained self-authored
fixture, resolves the exact rig pin, and writes the returned glTF and sidecar
as JSON. `out/` must already exist.

```python
import json
from pathlib import Path
import sys

sys.path.insert(0, 'scripts')
from lookdev_contracts import Registry
from lookdev_gltf_lights import export_lighting_rig

root = Path('examples/lookdev-contracts')
registry = Registry([
    ('key.json', (root / 'key.json').read_bytes()),
    ('studio.json', (root / 'studio.json').read_bytes()),
])
rig_ref = registry.reference('studio', '1.0.0')
result = export_lighting_rig(registry, rig_ref)
Path('out/lights.gltf.json').write_text(json.dumps(result['gltf'], indent=2) + '\n')
Path('out/lights.sidecar.json').write_text(json.dumps(result['sidecar'], indent=2) + '\n')
```

The rig fixture currently contains one point light. Its source is the pinned
`key.json` resource. The conversion checks JSON structure and source pins; it
does not load a preset or perform exposure adjustment.

Run its focused contract tests with:

```bash
python -m unittest discover -s tests -p 'test_lookdev_gltf_lights.py' -v
```
