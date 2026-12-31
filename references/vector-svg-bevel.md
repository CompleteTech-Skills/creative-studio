# Beveled SVG badges

`scripts/vector_svg_bevel.py` builds a bounded metric bevel for simple convex SVG
badges. It returns native `Geometry`; `model3d_interchange.export_mesh` owns the
GLB export. Zero bevel uses the straight SVG extrusion implementation so its
existing mesh contract is retained.

## Python example

```python
from vector_svg import IDENTITY, parse_svg
from vector_svg_bevel import bevel_shape
from model3d_interchange import export_mesh

document = parse_svg(b'''<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
  <path fill="#d94a32" d="M0 0 L20 0 L20 12 L0 12 Z"/>
</svg>''')
shape = document.layers[0].node
geometry = bevel_shape(shape, IDENTITY, 0.001, 0.004, 0.001)
export_mesh(geometry, "output/badge", format="glb")
```

The supplied six-number SVG matrix is the complete shape and ancestor transform,
applied once before scaling. `meters_per_unit` converts transformed SVG units to
meters. The SVG vertical axis is flipped into canonical 3D `+Y up`; the back is
at `Z=0` and the front at positive `Z`. Thickness and bevel are finite positive
meter values, except that zero bevel is supported and selects straight
extrusion. The bevel is a metric offset, so its apparent size changes with the
SVG-to-meter scale only through the transformed outline.

For a positive bevel the front and back caps use inset rings, and the bevel
bands share ring indices with adjacent surfaces. This keeps the mesh closed and
consistently wound. The inset offset is refused if it collapses or becomes
invalid. The bevel must be less than half the extrusion thickness, leaving a
nonzero straight wall; excessive bevel is refused instead of silently clamped.

## Supported outline

Use one filled, closed, straight-edged convex polygon with no holes. Simple
convex badges such as a square, rectangle or regular polygon are supported.
Affine transforms, including reflection, are supported when the transformed
outline remains valid. `curve_tolerance_m` may flatten curves under the same
explicit metric tolerance used by straight extrusion, but curved outlines still
must satisfy the supported convex contour checks. The mesh builder reports
invalid inputs with `ValueError`.

Holes, open contours, self-intersections, collapsed offsets and concave or
otherwise unsupported contours are rejected. The function does not call
Blender, FreeCAD, OpenSCAD, CadQuery or OCP; export is through the repository's
native mesh interchange.

The mesh can be checked with `model3d_topology.topology_report` and
`opencad_manifold.solid_measure_report`. These reports verify mesh topology and
measurements; they do not establish artistic or production approval.
