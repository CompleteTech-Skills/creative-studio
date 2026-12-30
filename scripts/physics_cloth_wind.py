"""Standalone normal pressure-drag loads for current world-space cloth meshes.

Positions are in metres, velocities in metres/second, and returned nodal
forces in Newtons. This helper evaluates loads only; it is not a cloth solver.
"""
import math
import operator

from physics_wind_presets import sample_wind


MAX_VERTICES = 1_000_000
MAX_FACES = 1_000_000


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be finite numeric data')
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite numeric data') from exc
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite numeric data')
    return value


def _vector(value, name):
    try:
        parts = tuple(value)
    except TypeError as exc:
        raise ValueError(f'{name} must have three components') from exc
    if len(parts) != 3:
        raise ValueError(f'{name} must have three components')
    return tuple(_finite(part, name) for part in parts)


def _length(value, name):
    try:
        return len(value)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must be a bounded sequence') from exc


def _triangle_area_normal(a, b, c):
    ab = tuple(y - x for x, y in zip(a, b))
    ac = tuple(y - x for x, y in zip(a, c))
    if not all(math.isfinite(x) for x in ab + ac):
        raise ValueError('triangle edge arithmetic must remain finite')
    scale = max(map(abs, ab + ac))
    if scale == 0:
        raise ValueError('collapsed triangle')
    u = tuple(x / scale for x in ab)
    v = tuple(x / scale for x in ac)
    cross = (u[1] * v[2] - u[2] * v[1],
             u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0])
    cross_length = math.hypot(*cross)
    if not math.isfinite(cross_length) or cross_length == 0:
        raise ValueError('collapsed triangle')
    # Dividing by scale before squaring keeps the normal stable over a wide
    # coordinate range; an area outside float range is rejected explicitly.
    try:
        area = (0.5 * scale * scale) * cross_length
    except OverflowError as exc:
        raise ValueError('triangle area arithmetic must remain finite') from exc
    if not math.isfinite(area) or area == 0:
        raise ValueError('triangle area arithmetic must remain finite and nonzero')
    normal = tuple(component / cross_length for component in cross)
    return area, normal


def cloth_wind_forces(positions, velocities, triangles, *, time,
                      preset='steady_breeze', direction=(1, 0, 0), speed=0.0,
                      density=1.225, drag_coefficient=1.0, center=(0, 0, 0),
                      falloff=0.0, amplitude=1.0, period=1.0, seed=0):
    """Return accumulated per-vertex normal pressure-drag forces in Newtons.

    Air velocity is sampled at each current face centroid. The face velocity
    is the arithmetic mean of its three vertex velocities. The two-sided load
    is ``0.5 * density * Cd * area * abs(vn) * vn * normal``. Equal shares
    at each corner preserve that face's total force and moment.
    """
    vertex_count = _length(positions, 'positions')
    velocity_count = _length(velocities, 'velocities')
    face_count = _length(triangles, 'triangles')
    if vertex_count > MAX_VERTICES or face_count > MAX_FACES:
        raise ValueError('cloth mesh exceeds vertex or face work limits')
    if vertex_count != velocity_count:
        raise ValueError('positions and velocities must have the same vertex count')

    positions = tuple(_vector(value, 'position') for value in positions)
    velocities = tuple(_vector(value, 'velocity') for value in velocities)
    time = _finite(time, 'time')
    density = _finite(density, 'density')
    drag_coefficient = _finite(drag_coefficient, 'drag_coefficient')
    if density < 0 or drag_coefficient < 0:
        raise ValueError('density and drag coefficient must be nonnegative')
    # Validate sampler inputs even for an empty mesh so the API behaves
    # consistently regardless of topology.
    direction = _vector(direction, 'direction')
    center = _vector(center, 'center')
    speed = _finite(speed, 'speed')
    falloff = _finite(falloff, 'falloff')
    amplitude = _finite(amplitude, 'amplitude')
    period = _finite(period, 'period')
    if speed < 0 or falloff < 0 or amplitude < 0 or period <= 0:
        raise ValueError('wind speed, falloff and amplitude must be nonnegative; period must be positive')
    if preset not in ('steady_breeze', 'gusting_wind', 'radial_vortex', 'turbulence_noise'):
        raise ValueError('unknown wind preset')
    if not any(direction):
        raise ValueError('wind direction must be nonzero')
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError('wind seed must be an integer')

    # Allocate only after the caller-provided counts have passed their bounds.
    forces = [[0.0, 0.0, 0.0] for _ in range(vertex_count)]
    for triangle in triangles:
        try:
            corners = tuple(triangle)
        except TypeError as exc:
            raise ValueError('each triangle must have three vertex indices') from exc
        if len(corners) != 3:
            raise ValueError('each triangle must have three vertex indices')
        indices = []
        for index in corners:
            if isinstance(index, bool):
                raise ValueError('triangle indices must be integers in range')
            try:
                index = operator.index(index)
            except TypeError as exc:
                raise ValueError('triangle indices must be integers in range') from exc
            if index < 0 or index >= vertex_count:
                raise ValueError('triangle index is out of range')
            indices.append(index)
        ia, ib, ic = indices
        a, b, c = positions[ia], positions[ib], positions[ic]
        area, normal = _triangle_area_normal(a, b, c)
        centroid = tuple(a[i] / 3 + b[i] / 3 + c[i] / 3 for i in range(3))
        air = sample_wind(preset, position=centroid, time=time, direction=direction,
                          speed=speed, center=center, falloff=falloff,
                          amplitude=amplitude, period=period, seed=seed)
        if not all(math.isfinite(value) for value in air):
            raise ValueError('sampled air velocity must be finite')
        cloth = tuple(velocities[ia][i] / 3 + velocities[ib][i] / 3 +
                      velocities[ic][i] / 3 for i in range(3))
        relative = tuple(air[i] - cloth[i] for i in range(3))
        if not all(math.isfinite(value) for value in relative):
            raise ValueError('relative velocity arithmetic must remain finite')
        normal_speed = sum(relative[i] * normal[i] for i in range(3))
        if not math.isfinite(normal_speed):
            raise ValueError('normal velocity arithmetic must remain finite')
        scalar = 0.5 * density * drag_coefficient * area * abs(normal_speed) * normal_speed
        if not math.isfinite(scalar):
            raise ValueError('face force arithmetic must remain finite')
        share = tuple(scalar * normal[i] / 3 for i in range(3))
        if not all(math.isfinite(value) for value in share):
            raise ValueError('nodal force arithmetic must remain finite')
        for index in indices:
            row = forces[index]
            for axis in range(3):
                row[axis] += share[axis]
                if not math.isfinite(row[axis]):
                    raise ValueError('accumulated nodal force must remain finite')
    return tuple(tuple(row) for row in forces)
