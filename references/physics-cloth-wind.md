# Cloth wind force sampling

[`scripts/physics_cloth_wind.py`](../scripts/physics_cloth_wind.py) exposes
`cloth_wind_forces(positions, velocities, triangles, *, time, preset='steady_breeze',
direction=(1,0,0), speed=0.0, density=1.225, drag_coefficient=1.0,
center=(0,0,0), falloff=0.0, amplitude=1.0, period=1.0, seed=0)`. It computes
instantaneous aerodynamic pressure drag for a triangulated cloth surface and
returns one world-space force vector in Newtons per vertex. It can be called
independently of a cloth solver. It does not advance positions or velocities,
enforce pins, resolve seams or contact, publish a cache, or bake cloth output.

All geometry is in meters, velocities and sampled wind in meters/second, time in
seconds, air density in kilograms/cubic meter, drag coefficient dimensionless,
and returned forces in Newtons. Inputs are evaluated in the caller's world
coordinate system; transform geometry and velocities consistently before
calling. Wind preset direction, speed, center, falloff, amplitude, period and
seed use the units and meanings documented in
[`physics_wind_presets.py`](../scripts/physics_wind_presets.py). The supplied
sample time is passed to the preset unchanged.

For each current triangle, the routine computes its area and unit normal from
current positions and samples air velocity at the triangle centroid. It
subtracts the mean of the triangle's three vertex velocities from air velocity,
then keeps the component along the face normal. The face drag is

`F = 0.5 * rho * Cd * A * abs(vn) * vn * n`

where `rho` is air density, `Cd` is the normal drag coefficient, `A` is current
triangle area, `n` is the unit normal, and `vn` is the signed normal component
of air velocity relative to cloth. The signed expression makes the force act
with the normal flow component from either side; reversing triangle winding
does not change the physical force. Tangential flow produces no force in this
normal-only model. Each face force is split equally among its three vertices.
Because the force is applied at the face centroid, equal vertex shares preserve
the face's total force and moment. Shared vertices accumulate contributions
from all incident faces.

The function accepts at most 1,000,000 vertices and 1,000,000 faces, checking
these bounds before allocating the result. It requires finite numeric values,
valid triangle indices and noncollapsed triangles; nonfinite intermediate
arithmetic is rejected rather than returned as partial forces. Gust and
turbulence presets are deterministic for the same inputs and seed using the
existing preset sampler. Determinism is within the same Python implementation
and numeric platform; no cross-platform bitwise guarantee is made.

The returned forces are unconstrained aerodynamic loads. A caller with pinned
vertices must pass these forces to its constraint solver and let the solver
compute pin reaction forces. The wind function returns loads on all vertices,
including pinned ones. The caller can sum forces on unconstrained vertices for
its free-node load accounting; pin reactions are separate solver forces and
should not be attributed to wind. A report of net force should distinguish
applied wind force from constraint reactions.

This helper is an engineering load model, not a validated cloth simulation or
visual result. It has no tangential skin drag, pressure-side variation, lift,
self-shadowing, porosity, seam mechanics, pinning, collisions, or moving
collider coupling. A successful force calculation does not establish a cloth
bake, cache, visual review, or production approval.
