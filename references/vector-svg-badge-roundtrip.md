# Layered SVG to 3D badge roundtrip acceptance

`tests/test_rig_vector_svg_acceptance.py` completes the 3D side of SVG
acceptance alongside the existing 2D mask-only suite
`tests/test_vector_svg_acceptance.py`. It runs offline without Blender or
Inkscape.

## Pipeline under test

1. **Parse layered fixture** (`vector_svg.parse_svg`): a 40 × 32 SVG with three
   top-level layers (`torso`, `head`, `badge`). The `badge` layer is an
   asymmetric notched shape (top half `x = 20..30`, bottom half `x = 20..36`,
   `y = 4..26`) with an off-center through-hole (`x = 23..28`, `y = 16..22`).
2. **Decompose** (`vector_svg_decomp.convert_svg`): produces real decomposition
   layers and validates the manifest via `character_decomposition.load_decomposition`
   and `validate_decomposition(..., write=False)`.
3. **Trace masks** (`vector_svg_trace.trace_svg`): reads the actual
   decomposition PNG masks in `z_index` order, traces them with
   `epsilon_px=0.0`, and re-parses the SVG bytes with `vector_svg.parse_svg`.
4. **Extrude** (`vector_svg_extrude.extrude_shape`): passes each traced layer
   through the native extrusion owner with `meters_per_unit=0.01` and
   `thickness_m=0.02`. Verifies closed manifold topology on all three layers
   (genus 0, `V - E + F = 2` for `torso` and `head`; genus 1, `V - E + F = 0`
   for `badge`).
5. **Export GLB** (`model3d_interchange.export_mesh`): writes `manifest.json`
   and `model.glb` twice and checks identical SHA-256 bytes across runs.
6. **Independently reopen GLB** (`pygltflib.GLTF2`): decodes the binary chunk,
   `POSITION` accessor, and triangle `indices` accessor without `rig_import`,
   and cross-checks vertex and triangle counts against
   `rig_import.load_character_model`.
7. **Geometry and orientation checks**:
   - Dimensions in meters: X span `0.16 m` (`[0.20, 0.36]`), Y span `0.22 m`
     (`[-0.26, -0.04]`), Z span `0.02 m` (`[0.0, 0.02]`).
   - Y-up flip: SVG top (`y = 4`) maps to max Y (`-0.04 m`); SVG bottom
     (`y = 26`) maps to min Y (`-0.26 m`). The upper-right notch `(33, 7)` stays
     open on both caps while the lower-right solid corner `(33, 22)` is covered.
   - Through-hole position: interior side-wall bounds match `[0.23, 0.28]` in X
     and `[-0.22, -0.16]` in Y (center `(0.255, -0.190)`), with no cap
     triangles covering the hole center and solid coverage on all four walls.
   - Volume and manifoldness: indexed geometry is closed and manifold (zero
     duplicate directed half-edges, zero missing opposite half-edges, zero
     boundary edges, zero non-manifold edges, zero degenerate triangles, Euler
     characteristic `0`). Measured volume matches both the traced contour area
     (`286.0 px^2 * 0.01^2 * 0.02 = 0.000572 m^3`) and the nominal fixture area
     because the marching-squares corner chamfers cancel on this polygon
     (`-5/8 + 1/8 + 4/8 = 0 px^2`).
8. **Fail-before-output check**: self-intersecting, open, and hole-touching-outer
   contours raise `ValueError` in `vector_svg_extrude.extrude_shape` before
   `export_mesh` creates any output directory or `model.glb`.

## Native checks vs. independent and Khronos validation

| Check | Tooling | Runs offline by default? |
| --- | --- | --- |
| SVG parse, decomposition, trace, extrusion, export | `vector_svg`, `vector_svg_decomp`, `vector_svg_trace`, `vector_svg_extrude`, `model3d_interchange` | Yes |
| Independent GLB decode, bounds, orientation, volume, manifold edge counts | `pygltflib` (outside `rig_import`) | Yes |
| Khronos glTF 2.0 specification validation | `node` + `scripts/rig_validate_gltf.cjs` (`rig_interop.validate_gltf`) | Only when `node` and the pinned `tools/rig/node_modules/gltf-validator` package (or `HATCH_GLTF_VALIDATOR_ROOT`) are present |

The Khronos validator test is separate (`test_khronos_validation_when_available`)
and skips cleanly when the local validator package is absent. Passing native or
`pygltflib` checks does not substitute for Khronos validation.

## Measured fixture output

On the 40 × 32 fixture (`meters_per_unit=0.01`, `thickness_m=0.02`), the
exported badge GLB measured:

- Vertices: 40, undirected edges: 120, triangles: 80, Euler `V - E + F`: 0
- Duplicate directed / missing opposite / boundary / non-manifold / degenerate: 0
- Bounds (float32 GLB): X `[0.20, 0.36] m`, Y `[-0.26, -0.04] m`, Z `[0.0, 0.02] m`
- Signed volume: `0.0005720000015050158 m^3` (traced area `286.0 px^2`, nominal `286 px^2`)
- GLB size: 2,856 bytes

## Reproducible commands

Install the existing 3D test environment (`requirements-rig-test.txt`) on
Python 3.12, then run:

```sh
python -m unittest discover -s tests -p 'test_rig_vector_svg_acceptance.py' -v
python -m unittest discover -s tests -p 'test_vector_svg*.py' -v
python scripts/test_rig_gate.py compatibility
```

To also run the Khronos validator test when the pinned offline Node package is
installed:

```sh
npm --prefix tools/rig ci
python -m unittest discover -s tests -p 'test_rig_vector_svg_acceptance.py' -v
```

## Limitations

- Marching-squares tracing introduces 0.5-pixel corner chamfers on binary
  masks. On the asymmetric notched fixture those chamfers cancel to `0 px^2`,
  but arbitrary shapes can differ slightly from the nominal SVG area.
- Only straight, closed, filled contours are extruded in this suite; curved
  segments, strokes, bevels, gradients, and clip paths are covered separately
  or outside this fixture.
- No Blender, FreeCAD, OpenSCAD, or Chromium visual inspection is performed.
- Without `tools/rig/node_modules/gltf-validator` installed locally, the
  Khronos validation test skips.
