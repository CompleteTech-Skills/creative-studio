# Cloth source topology admission

`scripts/physics_cloth_topology.py` adds cloth-specific checks after
`physics_component_sources.admit_component_meshes` has admitted the exact
Scene3D source, identity, counts and world transform. It reads the native OBJ
through the existing reader, so returned positions and measured edge lengths
are in world coordinates. Triangles and pin indices retain the importer’s
native vertex numbering. Pin positions are copied from those transformed
vertices.

The supported input is a triangle surface with at least three vertices. It may
have open boundaries and may contain multiple surface components. Each triangle
must have nonzero area in world space. Faces cannot repeat, every vertex must
belong to a face, each edge can touch at most two faces, and two faces sharing
an edge must traverse it in opposite directions. Each vertex's incident faces
must form one connected fan. These rules admit orientable 2-manifold sheets,
including boundary edges, and reject inconsistent winding and nonmanifold
edges or vertices. This does not test garment seams, self-intersection,
solver stability or physical material settings.

`admit_cloth_topology(root, world, bundle, component_id)` returns native
triangles, world-space positions, sorted edge records with lengths and
adjacent face indices, pin membership and positions, source identity, and
actual vertex/triangle/edge/boundary-edge work counts. The result is prepared
geometry only: no constraints are allocated, no solver runs, and no bake or
collision claim is made.

Before shared mesh decoding or topology expansion, declared vertices and
triangles are checked against the world’s geometry, cloth and temporary-byte
budgets and adapter caps of 100,000 vertices and 200,000 triangles. A
conservative working estimate is charged at 128 bytes per vertex and 512 bytes
per triangle. The shared source reader then rechecks exact bytes and decoded
counts. Actual geometry is checked again before edge and face adjacency output
is assembled.

Run the focused tests with:

```bash
python -m unittest discover -s tests -p 'test_physics_cloth_topology.py'
```

The tests use a real `Scene3D` source closure and transformed two-triangle
sheet. They independently check transformed pin coordinates and a diagonal
edge length, and exercise repeated faces, degenerate triangles, isolated
vertices, inconsistent winding, nonmanifold edges, a bow-tie vertex, changed
source bytes and a world vertex budget below the source declaration.
