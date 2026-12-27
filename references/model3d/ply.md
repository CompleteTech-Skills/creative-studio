# PLY meshes and point clouds

`scripts/model3d_ply.py` reads and writes Stanford PLY 1.0 files as `ascii` or
`binary_little_endian`, using NumPy only. It is a Python interface: the
`model3d.py mesh` commands and the rig importer do not accept `.ply`.

```python
from model3d_ply import read_ply, write_ply

model = read_ply('scan.ply')          # sRGB colors unless color_encoding='linear'
if not model.is_point_cloud:
    geometry = model.geometry()       # canonical rig_models.Geometry
write_ply('copy.ply', model.mesh)     # encoding='ascii' for text
```

`parse_ply` and `serialize_ply` do the same work on bytes.

## What is read

| PLY data | Result |
| --- | --- |
| `x y z`, any scalar type | Positions in the file's own units and axes |
| `nx ny nz` | `NORMAL`, scaled to unit length |
| `red green blue`, optional `alpha`; `uchar`, `ushort` or floating point | `COLOR_0` |
| `s t`, `u v` or `texture_u texture_v` | `TEXCOORD_0`, with the vertical axis flipped to the native top-left origin |
| Face list `vertex_indices` or `vertex_index` | Triangles |
| Face `red green blue`, optional `alpha` | `COLOR_0`, described below |

`model.ignored` names every other property, such as splat coefficients, scan
quality or texture coordinates stored on faces. Comments, including texture file
names, are skipped.

PLY records no units, axes or color encoding. Convert units and axes explicitly
with `model3d_coordinates`. Native `COLOR_0` is linear, so colors are treated as
sRGB unless the caller says `color_encoding='linear'`. Alpha is always linear, and
the material stays opaque: set `alphaMode` to make it visible.

A file without faces is a point cloud: `model.mesh` has zero triangles, and
`model.geometry()` refuses it because canonical geometry needs faces. When every
normal is zero, as splat files write them, the normals are reported as ignored. A
file with only some zero normals is refused.

### Face colors

`COLOR_0` belongs to vertices, and Blender's `wm.ply_import` also shows only vertex
colors. A face color is therefore copied to the face's vertices. Where faces of
different colors share a vertex, each further color gets its own copy of that
vertex, so every face keeps its flat color and nothing is blended. The original
vertices keep their indices, copies follow them, and `model.split_vertices` counts
the copies. Copies count toward the vertex limit. The mesh is then open along
color borders for topology checks. Vertices outside every face become white.

Use `with_face_colors(mesh, colors)` to write a mesh whose colors belong to its
triangles. It returns a copy with the same vertex splitting; `colors` holds one
linear RGB or RGBA row per triangle.

If a file has colors on both vertices and faces, the vertex colors are used and the
face colors are listed in `model.ignored`.

### Polygons

Faces have 3 to 256 corners. Convex quads and larger polygons are split into a
fan from their first corner. A slightly bent polygon is judged along its average
normal. For faces with four or more corners, the reader rejects concave,
self-crossing and zero-area polygons, including loops that revisit a corner.
The reader allows small rounding errors along straight edges but rejects a
fan that reverses winding. Triangulate ambiguous faces in the source application.

The reader keeps zero-area triangles. A fan can also produce one when its
first three corners lie on a straight line. If at least one nondegenerate
triangle remains, use `model3d_topology.clean_mesh(mesh, remove_degenerate=True)`
to remove zero-area triangles.

## What is written

Positions, normals and texture coordinates are written as doubles. Positions
and unit normals roundtrip exactly. Flipping the vertical texture coordinate
on write and read can round it because `1 - (1 - v)` can differ from `v`
by about 1e-16 for values between 0 and 1.

Colors are written per vertex as 8-bit `red green blue alpha`, so other
values are rounded. Triangles use `property list uchar int vertex_indices`.

The writer takes one mesh. It refuses morphs, tangents, a second set of texture
coordinates, glTF extensions and any material other than the neutral one that
`model.geometry()` returns. Pass the `Mesh` itself to write a shape without its
material. Names are not stored. An existing file is never replaced.

## Limits

`limits` can lower the `file_bytes`, `vertices`, `triangles` and `memory_bytes`
values of `model3d_contracts.LIMITS`, not raise them. Counts and file size are
checked before arrays are allocated. Big-endian files, vertex list properties,
trailing data and files cut short at any byte raise `RigError`. An ASCII file must
end with a line ending, because its last number could otherwise be cut short.

Gaussian splat rendering is not implemented; a splat file is read as a point cloud.
