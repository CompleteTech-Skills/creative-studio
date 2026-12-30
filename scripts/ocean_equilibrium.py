"""Solve static buoyancy equilibrium for a closed canonical Y-up hull.

Coordinates and draft are in metres, mass is in kilograms, density is in
kg/m³, and force residual is in newtons. The hull remains at a fixed
orientation. A proper +90 degree rotation about X converts canonical
(x, y, z) coordinates to the Z-up convention used by ocean_buoyancy.
"""

from dataclasses import dataclass
import math

from ocean_buoyancy import hydrostatics


@dataclass(frozen=True)
class Equilibrium:
    """Static equilibrium result in canonical coordinates."""

    draft: float
    force_residual: float
    center_of_buoyancy: tuple[float, float, float]


def _rotate_to_z_up(point):
    """Apply the proper +90 degree X rotation: (x,y,z) -> (x,-z,y)."""
    x, y, z = point
    return (x, -z, y)


def _rotate_to_y_up(point):
    """Invert the canonical-to-hydrostatics rotation."""
    x, y, z = point
    return (x, z, -y)


def solve_equilibrium(vertices, faces, mass, density, center_of_mass, gravity=9.81):
    """Find the waterline where buoyancy balances the hull's weight.

    ``vertices`` and ``center_of_mass`` use canonical right-handed Y-up
    coordinates. ``draft`` is the waterline height above the hull's lowest
    canonical Y coordinate. The orientation stays fixed; dynamic motion and
    pitch are outside this calculation.

    Raises ValueError for invalid input or hulls, a load that cannot be
    supported by the hull, or a root whose force balance cannot be resolved
    to the stated numerical tolerance.
    """
    try:
        canonical_vertices = [tuple(float(value) for value in point)
                              for point in vertices]
        faces = [tuple(face) for face in faces]
        center = tuple(float(value) for value in center_of_mass)
        mass, density, gravity = float(mass), float(density), float(gravity)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid equilibrium input') from exc

    if (not canonical_vertices or any(len(point) != 3 for point in canonical_vertices)
            or len(center) != 3
            or any(not math.isfinite(value) for point in canonical_vertices for value in point)
            or any(not math.isfinite(value) for value in center)
            or not all(math.isfinite(value) for value in (mass, density, gravity))
            or mass <= 0 or density <= 0 or gravity <= 0):
        raise ValueError('invalid equilibrium input: mass, density, gravity and coordinates must be finite and positive where required')

    z_vertices = [_rotate_to_z_up(point) for point in canonical_vertices]
    z_center = _rotate_to_z_up(center)
    bottom = min(point[1] for point in canonical_vertices)
    top = max(point[1] for point in canonical_vertices)
    weight = mass * gravity
    if not math.isfinite(weight):
        raise ValueError('invalid equilibrium input: weight is not finite')

    # This call validates the complete mesh and gives the maximum displacement
    # available when the hull is fully submerged at its top.
    full = hydrostatics(z_vertices, faces, top, density, z_center, gravity)
    maximum_buoyancy = full.force[2]
    if weight > maximum_buoyancy:
        raise ValueError('impossible load: hull cannot displace enough water to support the mass')
    if full.center_of_buoyancy is None:
        raise ValueError('invalid hull: no displaced volume is available')
    if weight == maximum_buoyancy:
        return Equilibrium(top - bottom, 0.0,
                           _rotate_to_y_up(full.center_of_buoyancy))

    low, high = bottom, top
    best = None
    tolerance = weight * 1e-10
    for _ in range(128):
        level = low + (high - low) * 0.5
        if level == low or level == high:
            break
        result = hydrostatics(z_vertices, faces, level, density, z_center, gravity)
        residual = weight - result.force[2]
        best = (level, residual, result.center_of_buoyancy)
        if abs(residual) <= tolerance:
            break
        if residual > 0:
            low = level
        else:
            high = level

    if best is None or best[2] is None or abs(best[1]) > tolerance:
        raise ValueError('equilibrium precision unresolved within bounded iterations')
    return Equilibrium(best[0] - bottom, best[1],
                       _rotate_to_y_up(best[2]))
