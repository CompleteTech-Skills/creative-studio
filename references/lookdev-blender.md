# Executable Blender surface adapter

`lookdev_blender.py` translates the existing, hash-bound LookDev material registry
into Blender 4.5 LTS shader nodes. The adapter is called inside a trusted worker;
it is not a second scene loader, scheduler, persistence service, or renderer.
Scene and Render3D owners retain those responsibilities. The module imports no
Blender dependency until `probe()`, `build_material()` or `apply_displacement()`
is invoked.

The host resolves an exact reference before it starts Blender:

```python
from lookdev_blender import material_plan
plan = material_plan(registry, exact_material_reference, engine='CYCLES')
```

This validates native inheritance and the effective render policy, then copies
its immutable values and exact source reference into a hash-bound internal plan.
The trusted worker sets the planned engine and calls `build_material(plan)`.
`assign_material` validates existing integer mesh slots and isolates shared mesh
data before assignment, preserving other linked object instances.
The plan is an internal handoff; external JSON still enters through the canonical
LookDev `Registry`. Inherited materials never mutate the base resource.
The plan's `sha256` is an integrity digest anyone can recompute, not a
signature, so `build_material` and `gltf_material` revalidate the full surface
against the canonical `Surface` schema (without needing jsonschema inside
Blender), the contract invariants, and the same per-engine feature and closure
restrictions `material_plan` applies. Editing the engine or nested fields and
recomputing the digest cannot widen what executes.

## Mappings

The implementation uses Blender's actual Principled BSDF sockets for linear
base color, metallic, roughness, IOR, dielectric reflection strength/tint,
transmission, coat, sheen, anisotropy and emission. Canonical specular strength
1 maps to Blender's neutral IOR Level 0.5. Anisotropy combines the authored 2D
direction and radian rotation before conversion to Blender turns.

Opaque coverage ignores alpha, mask coverage applies its explicit threshold,
and blend coverage retains continuous alpha. Optical transmission remains a
separate shader property. Backfaces on single-sided materials become transparent
through a Geometry/Transparent shader mixture; double-sided surfaces retain the
same shader on both sides.

Subsurface scattering rejects metallic or transmissive mixtures until independent
closure fidelity is verified. For opaque dielectrics it mixes two Principled closures with identical coverage,
reflection and emission properties. One uses actual subsurface transport with
authored color, radius in meters and selected random-walk or Burley method. It is not a diffuse color change. EEVEE does not
receive a strict-physical subsurface or transmission capability from this
adapter. Equal minimum/maximum thin-film thickness and full iridescence weight
map to Principled thin film; variable thickness and partial weight currently
reject rather than silently approximate.

`apply_displacement` evaluates actual subdivision and an image-driven Displace
modifier into new mesh coordinates. It checks vertices, spatial bounds, UVs,
object scale, image size and degenerate faces, and replaces mesh data only after
validation. Existing modifiers are rejected so a material operation cannot bake
away someone else's rig. The caller must resolve and verify the image through
the texture owner first. Global self-intersection detection is not performed;
the geometry owner must validate that requirement for production acceptance.

Textures, shader graphs and volume attenuation currently require their dedicated
execution adapters. A render policy cannot turn their absence into a compatible
flat material. `gltf_material(plan)` emits core factors and supported extension
fields for the existing native geometry exporter; it explicitly rejects native
subsurface scattering because this subset has no corresponding glTF extension.
Returning glTF fields alone does not establish a rendered export roundtrip.

### Several looks in one glTF

`lookdev_gltf_variants` stores several looks of the same meshes in one GLB or glTF
through `KHR_materials_variants`. Geometry and textures are written once.

```python
from lookdev_gltf_variants import MaterialVariants, import_variants
from rig_gltf import export_geometry

# Per native mesh ID: variant index -> index into geometry.materials.
looks = MaterialVariants(['painted_red', 'brushed_steel'], {'body': {0: 0, 1: 1}})
export_geometry(geometry, 'product.glb', variants=looks)
model, looks = import_variants('product.glb')
```

`export_gltf` takes the same argument for a rigged character, and
`model3d_interchange.export_mesh` for a published mesh. `export_mesh` reads the looks back
before publishing and lists their names as `material_variants` in its manifest. OBJ
cannot hold them and is refused.

A mesh without a mapping for the active variant keeps its default material. The index
identifies a variant, because the extension allows repeated names. Material extensions
that any look uses are declared in `extensionsUsed`. Export and import reject invalid
indices, a variant mapped twice on one primitive, and a look whose textures need a
coordinate set the mesh lacks.

Use `import_variants` for these files. The other importers still refuse them, because
their geometry records hold one material per mesh and would lose the other looks.
Names and extras on individual mappings are not kept; `report['material_variants']`
lists any that were left behind. A file that lists the extension in
`extensionsRequired` is refused.

## Verification and limitations

Run ordinary admission tests without Blender:

```bash
python -m unittest discover -s tests -p test_rig_lookdev_blender.py -v
```

Run actual bounded Cycles frames, mesh displacement and fresh-process Blender
reopening with the integration gate:

```bash
HATCH_LOOKDEV_BLENDER_TEST=1 HATCH_BLENDER=/path/to/blender \
  HATCH_LOOKDEV_EVIDENCE=/new/evidence/directory \
  python -m unittest discover -s tests -p test_rig_lookdev_blender.py -v
```

The fixture is self-authored geometry, not production artwork. It measures
shader parameters, nonidentical actual rendered responses, displaced coordinates
and a reopened render. Artist approval, all material laboratory cases, browser
parity, volume absorption and complete scene/texture integration are distinct
acceptance work. Nothing in this document closes parent issue #15.

The socket reference is the [Blender 4.5 Principled BSDF manual](https://docs.blender.org/manual/en/4.5/render/shader_nodes/shader/principled.html)
and [Blender 4.5 RNA documentation](https://docs.blender.org/api/4.5/bpy.types.ShaderNodeBsdfPrincipled.html).
Runtime probing checks the supported version and actual socket names before
allocating a production material.

## Mapping classification and requirement traceability

| Requirement | Execution classification | Evidence |
| --- | --- | --- |
| Metallic/roughness | Native Cycles Principled; translated glTF core factors | Actual glossy/rough/metal pixels and socket checks; `test_gltf_factors_and_extensions_preserve_supported_values` |
| IOR/specular/coat/sheen/emission/anisotropy | Native shader sockets; translated named KHR extensions | Actual advanced socket assertions; glTF field tests (export visual equivalence remains unverified) |
| Alpha mask/blend, single-sided coverage | Native shader coverage and transparent backface mixture | Admission and implementation; extended visual cases remain under #90 |
| Subsurface | Native Cycles transport for opaque dielectrics | Actual SSS-on/off pixel difference; metallic/transmissive mixtures reject |
| Displacement | Baked into real mesh vertices | Actual 0.075 m coordinate change; original mesh preserved; budget/modifier rejection tests |
| EEVEE SSS/transmission/iridescence/anisotropy/sheen | Unsupported for strict verified mapping | Backend-specific capability and admission rejection tests |
| Variable/partial iridescence, volume, unresolved textures/graphs | Unsupported in this adapter | Explicit preallocation rejection; dedicated owner integration required |

No approximate mapping is silently selected. Supported constant iridescence uses
native thin-film sockets; browser appearance and glTF render equivalence are not
established by serialization. #90 owns the complete material laboratory and
cross-engine image comparisons; those acceptance checks remain open.

EEVEE anisotropy is unsupported and its sheen layer is approximate in the
[Blender 4.5 supported-node reference](https://docs.blender.org/manual/en/4.5/render/eevee/limitations/nodes_support.html).
Both reject in this adapter until a separately labeled and verified approximation
exists; socket assignment alone does not establish effect support.
