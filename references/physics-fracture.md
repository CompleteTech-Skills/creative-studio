# Preparing convex fracture fragments

`physics_fracture.prepare_fracture` converts a `rig_models.Mesh` and an
ordered sequence of interior Voronoi seeds into prefractured rigid-body input
records. Source positions and seeds use canonical right-handed, Y-up
coordinates in meters. `source_id` identifies the source geometry and
`total_mass` is its positive mass in kilograms. The function does not load
assets, mutate the source mesh, or run a physics backend.

The function delegates cutting to the existing
`vfx_particle_mesh.fracture_convex` algorithm. That algorithm requires one
welded, closed, consistently outward, convex triangle mesh, distinct strictly
interior seeds, and bounded geometry and seed counts. Preparation also applies
aggregate fragment, vertex, and triangle budgets. Invalid mass, degenerate or
invalid source geometry, unrepresentable shards, and budget excess raise
`ValueError`; no partial result is returned.

## Returned data

`prepare_fracture(mesh, seeds, *, source_id, total_mass,
initial_velocities=None, impulse=0.0, budgets=None)` returns a dictionary
containing `source_id`, `fragments`, and `source_to_fragments`. Each fragment
record contains a stable ID, its ordered `seed_index`, a recentered `Mesh`, an
explicit `placement_transform`, volume, allocated mass, local `center_of_mass`,
source-space `source_center_of_mass`, authored initial linear velocity, and
convex `collider` data. The source
mapping lists the ordered fragment IDs owned by the source.

Volume and center of mass are calculated from each shard's actual closed
triangles using signed tetrahedra. Degenerate or non-positive-volume results
are rejected. Fragment mass is allocated in proportion to shard volume, with
the allocations summing to the requested source mass. Geometry is recentered
around its center of mass, so each fragment's local `center_of_mass` is zero.
`source_center_of_mass` records that center in source coordinates, and the
placement transform's translation is the same source-space point. Applying
the placement transform to a local vertex reconstructs the corresponding
source-space vertex.

The collider is a `convex-hull` shape compatible with the collider shape in
`physics_contracts`: it retains source identity and provides local vertices
and triangle indices. Scale must already be baked into the input geometry;
physics transforms contain translation and normalized rotation only. These
prepared records are not a complete `PhysicsWorld`. Callers remain responsible
for creating validated bodies, colliders, materials, asset references, and
world budgets. Contract validity does not demonstrate backend acceptance.

IDs are deterministic for the same source identity and ordered seeds. Seed
order is retained in `seed_index` and the source mapping; reordering seeds
changes the ordered fragment identity assignment.

## Authored motion and evidence

The `impulse` option produces authored initial velocities through the clipping
helper when `initial_velocities` is omitted. Supplying `initial_velocities`
overrides those derived velocities. These values are kept distinct from
measured break evidence: neither field records an observed impulse, event, or
physical threshold. Establishing a measured break requires separate backend
execution and evidence. This API prepares prefractured geometry and mass
properties; it does not activate fragments, execute a solver, implement a
break trigger, or establish force or torque thresholds.

## Example

```python
from physics_fracture import prepare_fracture
from rig_models import Mesh

source = Mesh("crate", positions, triangles)
prepared = prepare_fracture(
    source,
    [[-0.2, 0.0, 0.0], [0.3, 0.0, 0.0]],
    source_id="crate-geometry",
    total_mass=12.0,
)
```

The example expects a bounded closed convex mesh in meters and seeds strictly
inside it. `budgets`, when supplied, bounds the total output fragments,
vertices, and triangles.
