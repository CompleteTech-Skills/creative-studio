# Local wind for an anchored spring chain

[`physics_spring_chain.solve_chain`](../scripts/physics_spring_chain.py) can
optionally couple a simulated chain to the standalone
[`physics_wind_presets.sample_wind`](../scripts/physics_wind_presets.py) sampler.
The solver keeps its existing fixed-step clock, world-space rest segments,
prescribed root, and per-substep length and bend-cone projections. With wind
omitted, legacy behavior and output are unchanged.

## Sampling and coupling

Wind is a velocity field in world space, measured in metres per second. The
sampler is evaluated at each moving chain point's current world position and
the current substep time. Each point uses its own world-space velocity relative
to the sampled air velocity. The root remains prescribed by the input root
samples and is not pushed by wind. A translating root therefore carries its
attached chain while the remaining points respond to the local air flow.

Pass `wind` as a mapping containing the sampler's required `preset` and any
sampler keyword arguments, for example `{'preset': 'steady_breeze',
'direction': (1, 0, 0), 'speed': 2}`. The optional `wind_coupling` rate is
measured in inverse seconds and defaults to zero. It converts relative air
velocity into acceleration as `wind_coupling * (air_velocity - point_velocity)`.
The acceleration magnitude is capped at 10,000 m/s², and the rate must satisfy
`wind_coupling * dt <= 1` for the fixed substep `dt = 1 / (fps * substeps)`.
Wind acceleration joins the existing gravity and spring accelerations; drag
and damping continue to apply through the existing velocity decay. The
subsequent projections preserve segment lengths and enforce the existing
world-space rest-direction cones.

Presets may be steady, gusting, vortex, or seeded turbulence. The sampler's
seed and all of its parameters are inputs, so a repeated solve with the same
inputs is repeatable. Seeded turbulence is spatially and temporally varying;
it is not a random draw from a mutable per-frame generator. Reverse the preset
direction to reverse directed flow. A zero coupling rate disables wind while
retaining the supplied preset configuration. The no-force stationary
optimization does not suppress nonzero wind.

Wind sampling adds work to the solver's bounded work accounting. Invalid
coupling values and invalid sampler parameters used by an active coupling are
rejected. As with the
existing chain solver, positions must retain enough float64 precision to
represent projected segment lengths and directions.

## Scope

This is a local velocity-field force on an anchored spring chain. It does not
add wind to the rigid-body backend, rig binding, collisions, self-collision,
cache formats, or rendering. The solver output is numerical world-space
positions; it is not a rendered or visually approved strand result.
