# Bounded numerical soft body

`physics_soft_body.py` provides a local CPU solver for a small regular 3D lattice with a triangulated outer surface. It uses SI units: positions in meters, vertex mass in kilograms, spring stiffness in newtons per meter, spring dashpot damping in kilograms per second, time in seconds, and gravity in meters per second squared. A fixed explicit integration step advances actual vertex positions and velocities. Mass, structural edge springs, face-diagonal and body-diagonal springs, gravity, optional pinned vertices, and unilateral contact with a stationary horizontal plane contribute to the motion.

## Gelatin block example

This standalone example drops a regular block onto the plane and prints the resulting sample and measured statistics. It calls the local solver directly; it does not register a backend or import a scene mesh.

```python
from physics_soft_body import simulate_soft_body

result = simulate_soft_body(
    lattice=(5, 5, 5),               # lattice vertices per axis
    spacing_m=0.1,
    vertex_mass_kg=0.0064,
    stiffness_n_per_m=180.0,
    damping_kg_per_s=1.8,
    gravity_m_per_s2=(0.0, -9.81, 0.0),
    initial_position_m=(0.0, 0.55, 0.0),
    floor_height_m=0.0,
    fixed_step_s=0.0005,
    duration_s=0.8,
    sample_interval_s=0.01,
)
print("sample times (s):", result.times)
print("surface triangles:", len(result.surface_faces))
print("contact and deformation:", result.statistics)
```

The block spans 0.4 m per axis and starts with its lowest vertices 0.55 m above the plane. The result contains sampled positions, outer-surface triangle indices, sample times, and measured contact and deformation statistics. Stiffness and damping change the actual computed trajectory; compare runs with the same geometry, mass, step, duration, and initial position to isolate those effects.

Admission conservatively bounds lattice size, output samples, total integration work, and explicit-step stability before allocating solver state. Oversized or unstable settings fail before simulation. The solver stops on nonfinite or divergent state rather than returning a successful partial run. Floating-point results and elapsed time may vary slightly across platforms.

## Limits

The springs resist changes in edge lengths but do not enforce enclosed volume. This is a deformable spring lattice, not an incompressible gelatin or pressure solver; substantial compression can collapse or distort the shape. There is no pressure, self-collision, vertex/triangle collision, friction, moving floor, rigid-body coupling, general mesh import, cache publication, or renderer integration. Surface triangles are topology output and do not imply a rendered or visually reviewed result. This local solver is separate from registered Blender and PyBullet backends.

Numerical tests cover free fall, impact compression, settling, pin stability, floor contact, stiffness and damping response, and rejected oversized or unstable settings. Passing those checks establishes behavior only for tested settings and tolerances. It does not establish native backend equivalence, artistic acceptance, volume preservation, or completion of the broader soft-body issue.
