"""Bounded local explicit spring lattice solver for soft body experiments.

This module is intentionally independent of backend registration and scene
contracts. Positions use meters, masses kilograms, time seconds and forces N.
"""
from dataclasses import dataclass
import math
from collections.abc import Sequence

import numpy as np


MAX_VERTICES = 512
MAX_STEPS = 200_000
MAX_WORK = 12_000_000
MAX_SAMPLES = 20_001
MAX_COORDINATE_M = 1e6
STABILITY_LIMIT = 1.5


@dataclass(frozen=True)
class SoftBodyResult:
    positions: np.ndarray
    surface_faces: np.ndarray
    times: np.ndarray
    statistics: dict


def _finite_scalar(value, name, low, high):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'invalid {name}')
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f'invalid {name}')
    return number


def _vector(value, name, *, nonzero=False):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f'invalid {name} shape')
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if not np.isfinite(result).all() or np.max(np.abs(result)) > MAX_COORDINATE_M:
        raise ValueError(f'invalid {name}')
    if nonzero and not np.any(result):
        raise ValueError(f'{name} must be nonzero')
    return result


def _lattice_shape(value):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError('lattice must contain three integer dimensions')
    dims = []
    for item in value:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError('lattice dimensions must be integers')
        if not 2 <= item <= 16:
            raise ValueError('lattice dimensions are outside the supported range')
        dims.append(int(item))
    count = math.prod(dims)
    if count > MAX_VERTICES:
        raise ValueError('lattice vertex limit exceeded')
    return tuple(dims), count


def _mesh_topology(shape):
    nx, ny, nz = shape

    def index(x, y, z):
        return (x * ny + y) * nz + z

    # Include structural axis edges, face shear diagonals and cell body
    # diagonals. Pair deduplication keeps shared cell springs singular.
    edges = set()
    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                corners = [index(x + dx, y + dy, z + dz)
                           for dx, dy, dz in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
                                             (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))]
                for a in range(8):
                    for b in range(a + 1, 8):
                        edges.add((corners[a], corners[b]))
    faces = []

    def quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    for x in (0, nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                quad(index(x, y, z), index(x, y + 1, z),
                     index(x, y + 1, z + 1), index(x, y, z + 1))
    for y in (0, ny - 1):
        for x in range(nx - 1):
            for z in range(nz - 1):
                quad(index(x, y, z), index(x + 1, y, z),
                     index(x + 1, y, z + 1), index(x, y, z + 1))
    for z in (0, nz - 1):
        for x in range(nx - 1):
            for y in range(ny - 1):
                quad(index(x, y, z), index(x + 1, y, z),
                     index(x + 1, y + 1, z), index(x, y + 1, z))
    return np.asarray(sorted(edges), dtype=np.int32), np.asarray(faces, dtype=np.int32)


def simulate_soft_body(*, lattice=(4, 4, 4), spacing_m=0.1,
                       vertex_mass_kg=0.01, stiffness_n_per_m=200.0,
                       damping_kg_per_s=1.0,
                       gravity_m_per_s2=(0.0, -9.81, 0.0),
                       initial_position_m=(0.0, 0.5, 0.0),
                       floor_height_m=0.0, fixed_step_s=0.001,
                       duration_s=1.0, sample_interval_s=0.01,
                       pinned_vertices=()):
    """Simulate a regular lattice with axial, face and body diagonal springs.

    The lattice tuple is the vertex count on X/Y/Z. ``initial_position_m`` is
    the lower corner, and pins are integer ``(x, y, z)`` lattice coordinates.
    Samples include time zero and the terminal time; both duration and sample
    interval must be integral multiples of the fixed integration step.
    """
    shape, count = _lattice_shape(lattice)
    spacing = _finite_scalar(spacing_m, 'spacing_m', 1e-5, 1e3)
    mass = _finite_scalar(vertex_mass_kg, 'vertex_mass_kg', 1e-9, 1e6)
    stiffness = _finite_scalar(stiffness_n_per_m, 'stiffness_n_per_m', 0., 1e8)
    damping = _finite_scalar(damping_kg_per_s, 'damping_kg_per_s', 0., 1e6)
    dt = _finite_scalar(fixed_step_s, 'fixed_step_s', 1e-6, 0.1)
    duration = _finite_scalar(duration_s, 'duration_s', dt, 1e5)
    sample_interval = _finite_scalar(sample_interval_s, 'sample_interval_s', dt, duration)
    gravity = _vector(gravity_m_per_s2, 'gravity_m_per_s2')
    origin = _vector(initial_position_m, 'initial_position_m')
    floor = _finite_scalar(floor_height_m, 'floor_height_m', -MAX_COORDINATE_M, MAX_COORDINATE_M)
    steps_float, samples_float = duration / dt, sample_interval / dt
    if not math.isclose(steps_float, round(steps_float), rel_tol=0., abs_tol=1e-9):
        raise ValueError('duration_s must be an integer number of fixed steps')
    if not math.isclose(samples_float, round(samples_float), rel_tol=0., abs_tol=1e-9):
        raise ValueError('sample_interval_s must be an integer number of fixed steps')
    steps, stride = int(round(steps_float)), int(round(samples_float))
    if steps % stride:
        raise ValueError('sample_interval_s must divide duration_s')
    sample_count = steps // stride + 1
    if steps > MAX_STEPS or sample_count > MAX_SAMPLES:
        raise ValueError('soft body step or sample limit exceeded')
    edges, faces = _mesh_topology(shape)
    if steps * len(edges) > MAX_WORK:
        raise ValueError('soft body integration work limit exceeded')
    degree = np.bincount(edges.ravel(), minlength=count)
    max_degree = int(degree.max())
    omega = math.sqrt(stiffness * max_degree / mass) if stiffness else 0.
    if dt * omega > STABILITY_LIMIT:
        raise ValueError('fixed step exceeds conservative spring stability bound')
    # Bound the explicit dashpot contribution in the highest-degree relative
    # mode; ordinary damping settings retain their declared coefficient.
    effective_damping = min(damping, .8 * mass / (dt * max_degree))

    pins = set()
    if not isinstance(pinned_vertices, Sequence) or isinstance(pinned_vertices, (str, bytes)):
        raise ValueError('pinned_vertices must be a sequence of lattice coordinates')
    for coordinate in pinned_vertices:
        if (not isinstance(coordinate, Sequence) or isinstance(coordinate, (str, bytes))
                or len(coordinate) != 3):
            raise ValueError('invalid pinned vertex coordinate')
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in coordinate):
            raise ValueError('pinned vertex coordinates must be integers')
        x, y, z = map(int, coordinate)
        if not (0 <= x < shape[0] and 0 <= y < shape[1] and 0 <= z < shape[2]):
            raise ValueError('pinned vertex is outside the lattice')
        pins.add((x * shape[1] + y) * shape[2] + z)

    # All validation and work admission precedes these solver state arrays.
    axes = [np.arange(size, dtype=np.float64) for size in shape]
    xx, yy, zz = np.meshgrid(*axes, indexing='ij')
    initial = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel())) * spacing + origin
    if not np.isfinite(initial).all() or np.max(np.abs(initial)) > MAX_COORDINATE_M:
        raise ValueError('initial lattice coordinates exceed supported range')
    endpoints = initial[edges]
    rest_vectors = endpoints[:, 1] - endpoints[:, 0]
    rest = np.linalg.norm(rest_vectors, axis=1)
    if not np.isfinite(rest).all() or np.any(rest <= 0):
        raise ValueError('invalid spring rest geometry')
    positions = initial.copy()
    velocities = np.zeros_like(positions)
    pin_indices = np.asarray(sorted(pins), dtype=np.int32)
    pin_positions = initial[pin_indices].copy()
    free_mask = np.ones(count, dtype=bool)
    free_mask[pin_indices] = False
    bottom = np.min(initial[:, 1])
    if bottom < floor - 1e-12:
        raise ValueError('initial soft body intersects the floor')
    initial_extent = float(np.ptp(initial[:, 1]))
    output = np.empty((sample_count, count, 3), dtype=np.float64)
    times = np.arange(sample_count, dtype=np.float64) * (stride * dt)
    output[0] = positions
    contact_samples = 0
    max_compression = 0.
    max_penetration = 0.
    max_deformation = 0.
    peak_speed = 0.
    late_speed = 0.
    settling_time = None
    touched_floor = False
    out_index = 1
    for step in range(1, steps + 1):
        delta = positions[edges[:, 1]] - positions[edges[:, 0]]
        lengths = np.linalg.norm(delta, axis=1)
        if not np.isfinite(lengths).all():
            raise ValueError('soft body state became nonfinite or divergent')
        directions = delta / np.maximum(lengths[:, None], 1e-12)
        collapsed = lengths < 1e-12
        directions[collapsed] = rest_vectors[collapsed] / rest[collapsed, None]
        relative_speed = np.einsum('ij,ij->i', velocities[edges[:, 1]] - velocities[edges[:, 0]], directions)
        forces = (stiffness * (lengths - rest) + effective_damping * relative_speed)[:, None] * directions
        acceleration = np.broadcast_to(gravity, positions.shape).copy()
        np.add.at(acceleration, edges[:, 0], forces / mass)
        np.add.at(acceleration, edges[:, 1], -forces / mass)
        velocities[free_mask] += acceleration[free_mask] * dt
        positions[free_mask] += velocities[free_mask] * dt
        if len(pin_indices):
            positions[pin_indices] = pin_positions
            velocities[pin_indices] = 0.
        below = positions[:, 1] < floor
        if np.any(below):
            contact_samples += int(np.count_nonzero(below))
            touched_floor = True
            positions[below, 1] = floor
            downward = below & (velocities[:, 1] < 0.)
            velocities[downward, 1] = 0.
        if not np.isfinite(positions).all() or not np.isfinite(velocities).all() or np.max(np.abs(positions)) > MAX_COORDINATE_M:
            raise ValueError('soft body state became nonfinite or divergent')
        max_penetration = max(max_penetration, max(0., floor - float(np.min(positions[:, 1]))))
        extent = float(np.ptp(positions[:, 1]))
        max_compression = max(max_compression, max(0., initial_extent - extent))
        max_deformation = max(max_deformation, float(np.max(np.linalg.norm(positions - initial, axis=1))))
        speed = float(np.max(np.linalg.norm(velocities, axis=1)))
        peak_speed = max(peak_speed, speed)
        if step * dt >= .9 * duration:
            late_speed = max(late_speed, speed)
        if touched_floor and speed < .2:
            if settling_time is None:
                settling_time = step * dt
        elif touched_floor:
            settling_time = None
        if step % stride == 0:
            output[out_index] = positions
            out_index += 1
    if out_index != sample_count:
        raise ValueError('internal sample schedule mismatch')
    statistics = {
        'max_compression_m': max_compression,
        'max_deformation_m': max_deformation,
        'contact_samples': contact_samples,
        'max_floor_penetration_m': max_penetration,
        'settling_time_s': duration if settling_time is None else settling_time,
        'late_vertical_speed_m_per_s': late_speed,
        'peak_speed_m_per_s': peak_speed,
    }
    return SoftBodyResult(output, faces, times, statistics)
