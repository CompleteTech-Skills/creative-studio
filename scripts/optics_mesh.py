"""Bounded, deterministic meshes for rotationally symmetric singlet lenses."""
import math
from dataclasses import dataclass

import numpy as np

from scene3d_geometry import Mesh, count, revolve
from scene3d_graph import require


MAX_RADIAL_SAMPLES = 256
MAX_ANGULAR_SAMPLES = 256


@dataclass(frozen=True)
class Singlet:
    """A checked singlet mesh and its independent analytic thickness measure."""
    mesh: Mesh
    front: dict
    back: dict
    clear_radius_m: float
    center_thickness_m: float

    def thickness_at(self, radius_m):
        radius = _finite_number(radius_m, 'measurement radius')
        require(0 <= radius <= self.clear_radius_m,
                'Measurement radius is outside the clear aperture.', 'OPTICS_MESH')
        return (self.center_thickness_m + sag(self.back, radius) -
                sag(self.front, radius))


def _finite_number(value, name):
    require(type(value) in (int, float) and math.isfinite(value),
            name + ' must be a finite number.', 'OPTICS_MESH')
    return float(value)


def sag(surface, radius_m):
    """Return sag in meters for a plane, sphere, or conic parameter mapping.

    Curved surfaces use ``radius_m``; conics may also specify
    ``conic_constant`` (default zero). A signed radius controls sag direction.
    """
    require(isinstance(surface, dict), 'Surface must be a parameter mapping.', 'OPTICS_MESH')
    kind = surface.get('type')
    allowed = {'plane': {'type'}, 'sphere': {'type', 'radius_m'},
               'conic': {'type', 'radius_m', 'conic_constant'}}
    require(kind in allowed and not set(surface) - allowed[kind],
            'Surface type or parameters are invalid.', 'OPTICS_MESH')
    r = _finite_number(radius_m, 'radius')
    require(r >= 0, 'Radius must be nonnegative.', 'OPTICS_MESH')
    if kind == 'plane':
        return 0.0
    curvature_radius = _finite_number(surface.get('radius_m'), 'curvature radius')
    require(curvature_radius != 0, 'Curvature radius must be nonzero.', 'OPTICS_MESH')
    curvature = 1.0 / curvature_radius
    conic = 0.0 if kind == 'sphere' else _finite_number(surface.get('conic_constant', 0.0), 'conic constant')
    radicand = 1.0 - (1.0 + conic) * curvature * curvature * r * r
    require(math.isfinite(radicand) and radicand >= 0,
            'Surface sag is outside the real conic domain.', 'OPTICS_MESH')
    value = curvature * r * r / (1.0 + math.sqrt(radicand))
    require(math.isfinite(value), 'Surface sag is nonfinite.', 'OPTICS_MESH')
    return value


def _surface_samples(surface, radius, samples):
    radii = np.linspace(0.0, radius, samples + 1)
    return [sag(surface, float(r)) for r in radii]


def _interior_thickness_critical_radius(front, back, clear_radius):
    """Find the only possible nonzero stationary radius of conic thickness."""
    def terms(surface):
        if surface['type'] == 'plane':
            return 0.0, 0.0
        curvature = 1.0 / float(surface['radius_m'])
        conic = 0.0 if surface['type'] == 'sphere' else float(surface.get('conic_constant', 0.0))
        return curvature, (1.0 + conic) * curvature * curvature

    cf, qf = terms(front)
    cb, qb = terms(back)
    if cf * cb <= 0:
        return None
    denominator = cb * cb * qf - cf * cf * qb
    numerator = cb * cb - cf * cf
    if denominator == 0:
        return None
    radius_squared = numerator / denominator
    if not 0 < radius_squared < clear_radius * clear_radius:
        return None
    return math.sqrt(radius_squared)


def build_singlet(front, back, clear_radius_m, center_thickness_m,
                  radial_samples=32, angular_samples=64):
    """Build a watertight singlet mesh in meters with its optical axis along +Z.

    ``front`` and ``back`` are surface mappings accepted by :func:`sag`. Their
    vertex planes are at z=0 and z=center_thickness_m respectively.
    """
    radius = _finite_number(clear_radius_m, 'clear radius')
    thickness = _finite_number(center_thickness_m, 'center thickness')
    require(radius > 0, 'Clear radius must be positive.', 'OPTICS_MESH')
    require(thickness > 0, 'Center thickness must be positive.', 'OPTICS_MESH')
    count(radial_samples, 'radial samples', 2, MAX_RADIAL_SAMPLES)
    count(angular_samples, 'angular samples', 3, MAX_ANGULAR_SAMPLES)
    # Check the radial domain and its possible interior thickness extremum
    # before constructing any triangles.
    radii = np.linspace(0.0, radius, radial_samples + 1)
    front_sags = _surface_samples(front, radius, radial_samples)
    back_sags = _surface_samples(back, radius, radial_samples)
    thicknesses = [thickness + b - f for f, b in zip(front_sags, back_sags)]
    critical_radius = _interior_thickness_critical_radius(front, back, radius)
    if critical_radius is not None:
        thicknesses.append(thickness + sag(back, critical_radius) - sag(front, critical_radius))
    require(all(math.isfinite(t) and t > 0 for t in thicknesses),
            'Lens surfaces cross or have nonpositive edge thickness.', 'OPTICS_MESH')

    profile = [(float(r), float(z)) for r, z in zip(radii, front_sags)]
    profile.extend((float(r), thickness + float(z)) for r, z in
                   zip(radii[::-1], back_sags[::-1]))
    # revolve works about +Y. This proper rotation maps that axis to +Z and
    # leaves its outward winding intact.
    mesh = revolve(profile, angular_samples)
    vertices = np.asarray(mesh.vertices, dtype=float)
    old_y = vertices[:, 1].copy()
    vertices[:, 1] = -vertices[:, 2]
    vertices[:, 2] = old_y
    result = Mesh(vertices.tolist(), mesh.triangles).validate()
    require(_closed(result), 'Lens mesh is not a closed manifold.', 'OPTICS_MESH')
    require(_signed_volume(result) > 0, 'Lens mesh must have positive signed volume.', 'OPTICS_MESH')
    return Singlet(result, dict(front), dict(back), radius, thickness)


def _closed(mesh):
    edges = {}
    for face in mesh.triangles:
        for a, b in zip(face, (face[1], face[2], face[0])):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
    return bool(edges) and all(uses == 2 for uses in edges.values())


def _signed_volume(mesh):
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.triangles, dtype=int)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)
