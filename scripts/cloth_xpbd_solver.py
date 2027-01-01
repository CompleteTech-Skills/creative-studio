"""Bounded NumPy XPBD stretch, bending and sewing constraints for pre-drape meshes.

This module deliberately leaves contact and topological welding to separate
stages. Coordinates and all lengths are in meters.
"""
from __future__ import annotations

import math

import numpy as np


_MAX_VERTICES = 2000
_MAX_ITERATIONS = 256
_MAX_SUBSTEPS = 128
_MAX_CAPSULES = 64
_MAX_CONTACT_WORK = 8_000_000


def _finite_scalar(value, name, *, positive=False, nonnegative=False):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if not math.isfinite(number) or (positive and number <= 0) or (nonnegative and number < 0):
        raise ValueError(f'invalid {name}')
    return number


def _index(value, count, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) < count:
        raise ValueError(f'invalid {name}')
    return int(value)


def _validated_capsules(capsules, substeps):
    if not isinstance(capsules, (list, tuple)) or len(capsules) > _MAX_CAPSULES:
        raise ValueError('invalid capsules')
    result = []
    for capsule in capsules:
        if not isinstance(capsule, dict) or set(capsule) != {'start', 'end', 'radius'}:
            raise ValueError('invalid capsule')
        radius = _finite_scalar(capsule['radius'], 'capsule radius', positive=True)
        endpoints = []
        for key in ('start', 'end'):
            try:
                points = np.asarray(capsule[key], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError('invalid capsule endpoint') from exc
            if points.shape == (3,):
                points = np.repeat(points[None, :], substeps + 1, axis=0)
            if points.shape != (substeps + 1, 3) or not np.isfinite(points).all():
                raise ValueError('capsule endpoints must be finite 3-vectors or substeps+1 samples')
            endpoints.append(points)
        result.append((endpoints[0], endpoints[1], radius))
    return result


def _closest_axis(point, start, end):
    axis = end - start
    denom = float(np.dot(axis, axis))
    t = 0.0 if denom <= 1e-24 else min(1.0, max(0.0, float(np.dot(point - start, axis) / denom)))
    return start + t * axis


def _closest_segments(p0, p1, q0, q1):
    """Closest pair on two finite segments (particle sweep and capsule axis)."""
    u, v, w = p1 - p0, q1 - q0, p0 - q0
    a, b, c = float(np.dot(u, u)), float(np.dot(u, v)), float(np.dot(v, v))
    d, e = float(np.dot(u, w)), float(np.dot(v, w))
    den = a * c - b * b
    s = 0.0 if a <= 1e-24 else min(1.0, max(0.0, (b * e - c * d) / den if den > 1e-24 else -d / a))
    t = 0.0 if c <= 1e-24 else min(1.0, max(0.0, (b * s + e) / c))
    if a > 1e-24:
        s = min(1.0, max(0.0, (b * t - d) / a))
    return p0 + s * u, q0 + t * v


def _dihedral_angle_and_gradients(p0, p1, p2, p3):
    """Return signed dihedral angle and vertex gradients for hinge (p0, p1, p2, p3).

    Returns ``None`` if the hinge edge or either incident triangle is degenerate.
    """
    edge = p1 - p0
    edge_sq = float(np.dot(edge, edge))
    if edge_sq <= 1e-24:
        return None
    edge_len = math.sqrt(edge_sq)
    n1 = np.cross(edge, p2 - p0)
    n2 = np.cross(p3 - p0, edge)
    n1_sq = float(np.dot(n1, n1))
    n2_sq = float(np.dot(n2, n2))
    if n1_sq <= 1e-24 or n2_sq <= 1e-24:
        return None
    n1_hat = n1 / math.sqrt(n1_sq)
    n2_hat = n2 / math.sqrt(n2_sq)
    edge_hat = edge / edge_len
    phi = math.atan2(
        float(np.dot(np.cross(n1_hat, n2_hat), edge_hat)),
        float(np.dot(n1_hat, n2_hat)),
    )
    g2 = -(edge_len / n1_sq) * n1
    g3 = -(edge_len / n2_sq) * n2
    t1 = float(np.dot(p2 - p0, edge)) / edge_sq
    t2 = float(np.dot(p3 - p0, edge)) / edge_sq
    g0 = (t1 - 1.0) * g2 + (t2 - 1.0) * g3
    g1 = -t1 * g2 - t2 * g3
    return phi, (g0, g1, g2, g3)


def _build_bending_hinges(panels, coordinates, bend_stiffness):
    """Build deterministic interior-edge dihedral bending hinges within each panel."""
    hinges = []
    if bend_stiffness <= 0.0:
        return hinges
    for panel_id in sorted(panels.keys()):
        panel = panels[panel_id]
        edge_map = {}
        for triangle in panel['triangles']:
            ids = tuple(int(i) for i in triangle)
            pattern_points = coordinates[list(ids)]
            u, v = pattern_points[1] - pattern_points[0], pattern_points[2] - pattern_points[0]
            pattern_area = abs(float(u[0] * v[1] - u[1] * v[0])) * 0.5
            for i, j, k in ((ids[0], ids[1], ids[2]), (ids[1], ids[2], ids[0]), (ids[2], ids[0], ids[1])):
                if i < j:
                    edge = (i, j)
                    forward = True
                else:
                    edge = (j, i)
                    forward = False
                edge_map.setdefault(edge, []).append((forward, k, pattern_area))
        for a, b in sorted(edge_map.keys()):
            adjacent = edge_map[(a, b)]
            if len(adjacent) == 1:
                continue
            if len(adjacent) > 2:
                raise ValueError(f'nonmanifold bending hinge in panel {panel_id!r} on edge {(a, b)}')
            (fwd0, opp0, area0), (fwd1, opp1, area1) = adjacent
            if opp0 == opp1:
                raise ValueError(f'degenerate bending hinge in panel {panel_id!r} on edge {(a, b)}')
            if fwd0 == fwd1:
                raise ValueError(f'nonmanifold or inconsistently wound bending hinge in panel {panel_id!r} on edge {(a, b)}')
            if fwd0:
                c, d = opp0, opp1
            else:
                c, d = opp1, opp0
            p0 = np.array((coordinates[a, 0], coordinates[a, 1], 0.0), dtype=np.float64)
            p1 = np.array((coordinates[b, 0], coordinates[b, 1], 0.0), dtype=np.float64)
            p2 = np.array((coordinates[c, 0], coordinates[c, 1], 0.0), dtype=np.float64)
            p3 = np.array((coordinates[d, 0], coordinates[d, 1], 0.0), dtype=np.float64)
            edge_len = float(np.linalg.norm(p1 - p0))
            if edge_len <= 1e-15 or area0 <= 1e-15 or area1 <= 1e-15:
                raise ValueError(f'degenerate bending hinge in panel {panel_id!r} on edge {(a, b)}')
            rest_state = _dihedral_angle_and_gradients(p0, p1, p2, p3)
            if rest_state is None:
                raise ValueError(f'degenerate bending hinge in panel {panel_id!r} on edge {(a, b)}')
            rest_angle = rest_state[0]
            compliance = (area0 + area1) / (bend_stiffness * edge_len * edge_len)
            hinges.append({
                'panel': panel_id,
                'vertices': (a, b, c, d),
                'rest_angle': rest_angle,
                'compliance': compliance,
            })
    return hinges


def solve_cloth(mesh, material, *, pinned_vertices=(), gravity=(0.0, -9.81, 0.0),
                dt=1 / 60, substeps=4, iterations=12, seam_ramp_interval=0.5,
                masses=None, grain_angles_deg=None, capsules=(), friction=0.0):
    """Advance a mesh through bounded XPBD stretch, bending and seam constraints.

    ``grain_angles_deg`` optionally maps panel ids to their warp direction in
    the panel's pattern coordinates. Otherwise each panel must carry the
    pattern contract's ``grain_angle_deg`` field. Explicit ``masses`` are per-vertex
    kilograms; otherwise masses are accumulated from triangle areas and the
    material's areal density (defaulting to 1 kg/m² when omitted).
    ``capsules`` is a bounded sequence of mappings with ``start``, ``end`` and
    positive ``radius`` in the garment's metric frame. Endpoints may be static
    3-vectors or sampled arrays with one 3-vector per substep boundary. Swept
    particle contact and final-pose projection use those samples. ``friction``
    is a nonnegative Coulomb coefficient applied to tangential velocity relative
    to capsule motion; unsatisfiable pinned contacts are returned by vertex and
    capsule index.
    """
    if not isinstance(mesh, dict) or not isinstance(material, dict):
        raise ValueError('mesh and material must be mappings')
    try:
        positions = np.asarray(mesh['positions'], dtype=np.float64)
        coordinates = np.asarray(mesh['pattern_coordinates'], dtype=np.float64)
        panels = mesh['panels']
        stitch_pairs = mesh['stitch_pairs']
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('invalid mesh') from exc
    if (positions.ndim != 2 or positions.shape[1] != 3 or not 1 <= len(positions) <= _MAX_VERTICES or
            coordinates.shape != (len(positions), 2) or not np.isfinite(positions).all() or
            not np.isfinite(coordinates).all() or not isinstance(panels, dict) or not isinstance(stitch_pairs, (list, tuple))):
        raise ValueError('invalid mesh arrays')
    step = _finite_scalar(dt, 'time step', positive=True)
    ramp = _finite_scalar(seam_ramp_interval, 'seam ramp interval', nonnegative=True)
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or not 1 <= substeps <= _MAX_SUBSTEPS:
        raise ValueError('invalid substeps')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or not 1 <= iterations <= _MAX_ITERATIONS:
        raise ValueError('invalid iterations')
    friction = _finite_scalar(friction, 'friction', nonnegative=True)
    capsule_tracks = _validated_capsules(capsules, int(substeps))
    contact_work = (len(positions) * len(capsule_tracks) * int(substeps) *
                    (int(iterations) + 2))
    if contact_work > _MAX_CONTACT_WORK:
        raise ValueError('capsule contact work exceeds limit')
    gravity = np.asarray(gravity, dtype=np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all():
        raise ValueError('invalid gravity')
    warp = _finite_scalar(material.get('warp_stretch_compliance_m_per_n'), 'warp compliance', nonnegative=True)
    weft = _finite_scalar(material.get('weft_stretch_compliance_m_per_n'), 'weft compliance', nonnegative=True)
    bend_stiffness = _finite_scalar(material.get('bend_stiffness_n_m', 0.0), 'bend stiffness', nonnegative=True)
    density = _finite_scalar(material.get('areal_density_g_per_m2', 1000.0), 'areal density', positive=True) * 0.001

    # Every triangle contributes one third of its panel area to each vertex.
    area_mass = np.zeros(len(positions), dtype=np.float64)
    edge_panels = {}
    grain_angles_deg = {} if grain_angles_deg is None else grain_angles_deg
    if not isinstance(grain_angles_deg, dict):
        raise ValueError('invalid grain angles')
    for panel_id, panel in panels.items():
        if not isinstance(panel, dict) or not isinstance(panel.get('triangles'), (list, tuple)):
            raise ValueError('invalid panel')
        angle = grain_angles_deg.get(panel_id, panel.get('grain_angle_deg'))
        if angle is None:
            raise ValueError('missing panel grain angle')
        angle = _finite_scalar(angle, 'grain angle')
        radians = math.radians(angle)
        grain = np.array((math.cos(radians), math.sin(radians)))
        for triangle in panel['triangles']:
            if not isinstance(triangle, (list, tuple)) or len(triangle) != 3:
                raise ValueError('invalid triangle')
            ids = tuple(_index(i, len(positions), 'triangle index') for i in triangle)
            if len(set(ids)) != 3:
                raise ValueError('degenerate triangle')
            p0, p1, p2 = positions[list(ids)]
            area = float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)) * 0.5)
            if not math.isfinite(area) or area <= 1e-15:
                raise ValueError('degenerate triangle')
            area_mass[list(ids)] += area * density / 3.0
            pattern_points = coordinates[list(ids)]
            u, v = pattern_points[1] - pattern_points[0], pattern_points[2] - pattern_points[0]
            pattern_area = abs(float(u[0] * v[1] - u[1] * v[0])) * 0.5
            if not math.isfinite(pattern_area) or pattern_area <= 1e-15:
                raise ValueError('degenerate pattern triangle')
            for i, j in ((ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])):
                edge = tuple(sorted((i, j)))
                delta = coordinates[j] - coordinates[i]
                length = float(np.linalg.norm(delta))
                if length <= 1e-15:
                    raise ValueError('degenerate pattern edge')
                direction = delta / length
                along = float(np.dot(direction, grain))
                strip_width = 2.0 * pattern_area / length
                compliance = (warp * along * along + weft * (1.0 - along * along)) * length / strip_width
                previous = edge_panels.get(edge)
                if previous is None:
                    edge_panels[edge] = [compliance, 1]
                else:
                    previous[0] += compliance
                    previous[1] += 1
    if masses is None:
        masses_array = area_mass
    else:
        try:
            masses_array = np.asarray(masses, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError('invalid masses') from exc
        if masses_array.shape != (len(positions),):
            raise ValueError('invalid masses')
    if not np.isfinite(masses_array).all() or np.any(masses_array <= 0):
        raise ValueError('invalid masses')
    inverse_mass = 1.0 / masses_array
    pinned = {_index(i, len(positions), 'pinned vertex') for i in pinned_vertices}
    inverse_mass[list(pinned)] = 0.0

    structural = []
    for (a, b), (value, occurrences) in sorted(edge_panels.items()):
        structural.append({'vertices': (a, b), 'compliance': value / occurrences})
    bending_hinges = _build_bending_hinges(panels, coordinates, bend_stiffness)
    rests = []
    for pair in stitch_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 3:
            raise ValueError('invalid stitch pair')
        a = _index(pair[0], len(positions), 'stitch index')
        b = _index(pair[1], len(positions), 'stitch index')
        rest = _finite_scalar(pair[2], 'stitch rest length', nonnegative=True)
        rests.append((a, b, rest))

    x = positions.copy()
    original = positions.copy()
    velocity = np.zeros_like(x)
    total_time = step
    h = total_time / int(substeps)
    unsatisfiable = set()
    for substep in range(int(substeps)):
        previous = x.copy()
        free = inverse_mass > 0
        x[free] += velocity[free] * h + h * h * gravity
        # Continuous point sweep against the capsule axis over this substep.
        # Relative translation keeps the start axis fixed. Radius expansion
        # covers the endpoint motion that differs from the average translation.
        for starts, ends, radius in capsule_tracks:
            a0, b0 = starts[substep], ends[substep]
            a1, b1 = starts[substep + 1], ends[substep + 1]
            shift = ((a1 - a0) + (b1 - b0)) * 0.5
            sweep_radius = radius + max(float(np.linalg.norm(a1 - a0 - shift)),
                                        float(np.linalg.norm(b1 - b0 - shift)))
            for i in range(len(x)):
                if inverse_mass[i] == 0:
                    continue
                # Existing penetration is resolved by the final-pose projection;
                # treating it as a new crossing would push by a full radius twice.
                if np.linalg.norm(previous[i] - _closest_axis(previous[i], a0, b0)) < radius:
                    continue
                relative_end = x[i] - shift
                hit, axis_point = _closest_segments(previous[i], relative_end, a0, b0)
                delta = hit - axis_point
                distance = float(np.linalg.norm(delta))
                if distance < sweep_radius:
                    # Stop at the first contact point so a clear final endpoint
                    # on the far side cannot hide a crossing through the capsule.
                    relative_motion = relative_end - previous[i]
                    motion_sq = float(np.dot(relative_motion, relative_motion))
                    minimum_fraction = (0.0 if motion_sq <= 1e-24 else
                                        min(1.0, max(0.0, float(np.dot(hit - previous[i], relative_motion) / motion_sq))))
                    # The closest pair gives the minimum-distance fraction, not
                    # the first surface crossing. Distance to a segment is
                    # convex along the path, so bisect the descending interval.
                    low, high = 0.0, minimum_fraction
                    for _ in range(48):
                        middle = (low + high) * 0.5
                        point = previous[i] + relative_motion * middle
                        axis_point = _closest_axis(point, a0, b0)
                        if float(np.linalg.norm(point - axis_point)) <= sweep_radius:
                            high = middle
                        else:
                            low = middle
                    contact_fraction = high
                    x[i] = previous[i] + relative_motion * contact_fraction + shift * contact_fraction
        normal_contact_budget = np.zeros(len(x), dtype=np.float64)
        stretch_lambda = np.zeros(len(structural), dtype=np.float64)
        bend_lambda = np.zeros(len(bending_hinges), dtype=np.float64)
        seam_lambda = np.zeros(len(rests), dtype=np.float64)
        elapsed = (substep + 1) * h
        fraction = 1.0 if ramp == 0 else min(1.0, elapsed / ramp)
        for _ in range(int(iterations)):
            for k, edge in enumerate(structural):
                a, b = edge['vertices']
                delta = x[b] - x[a]
                length = float(np.linalg.norm(delta))
                if length <= 1e-15:
                    continue
                rest_length = float(np.linalg.norm(original[b] - original[a]))
                constraint = length - rest_length
                alpha = edge['compliance'] / (h * h)
                denominator = inverse_mass[a] + inverse_mass[b] + alpha
                if denominator <= 0:
                    continue
                change = (-constraint - alpha * stretch_lambda[k]) / denominator
                stretch_lambda[k] += change
                correction = change * (delta / length)
                x[a] -= inverse_mass[a] * correction
                x[b] += inverse_mass[b] * correction
            for k, hinge in enumerate(bending_hinges):
                a, b, c, d = hinge['vertices']
                state = _dihedral_angle_and_gradients(x[a], x[b], x[c], x[d])
                if state is None:
                    continue
                phi, grads = state
                diff = phi - hinge['rest_angle']
                constraint = math.atan2(math.sin(diff), math.cos(diff))
                alpha = hinge['compliance'] / (h * h)
                w_sum = (
                    inverse_mass[a] * float(np.dot(grads[0], grads[0]))
                    + inverse_mass[b] * float(np.dot(grads[1], grads[1]))
                    + inverse_mass[c] * float(np.dot(grads[2], grads[2]))
                    + inverse_mass[d] * float(np.dot(grads[3], grads[3]))
                )
                denominator = w_sum + alpha
                if denominator <= 1e-18:
                    continue
                change = (-constraint - alpha * bend_lambda[k]) / denominator
                bend_lambda[k] += change
                x[a] += inverse_mass[a] * change * grads[0]
                x[b] += inverse_mass[b] * change * grads[1]
                x[c] += inverse_mass[c] * change * grads[2]
                x[d] += inverse_mass[d] * change * grads[3]
            for k, (a, b, rest) in enumerate(rests):
                delta = x[b] - x[a]
                length = float(np.linalg.norm(delta))
                if length <= 1e-15:
                    continue
                # Sewing is intentionally much stiffer than fabric stretch.
                target = rest * (1.0 - fraction)
                alpha = 1e-10 / (h * h)
                denominator = inverse_mass[a] + inverse_mass[b] + alpha
                if denominator <= 0:
                    continue
                change = (-(length - target) - alpha * seam_lambda[k]) / denominator
                seam_lambda[k] += change
                correction = change * (delta / length)
                x[a] -= inverse_mass[a] * correction
                x[b] += inverse_mass[b] * correction
            # Final-pose contact projection participates in every XPBD iteration.
            for capsule_index, (starts, ends, radius) in enumerate(capsule_tracks):
                ca, cb = starts[substep + 1], ends[substep + 1]
                for i in range(len(x)):
                    closest = _closest_axis(x[i], ca, cb)
                    delta = x[i] - closest
                    distance = float(np.linalg.norm(delta))
                    if distance >= radius:
                        continue
                    if inverse_mass[i] == 0:
                        unsatisfiable.add((i, capsule_index))
                        continue
                    normal = delta / distance if distance > 1e-15 else np.array((1.0, 0.0, 0.0))
                    depth = radius - distance
                    x[i] += normal * depth
                    normal_contact_budget[i] = max(normal_contact_budget[i], depth / h)
        x[inverse_mass == 0] = original[inverse_mass == 0]
        velocity[free] = (x[free] - previous[free]) / h
        velocity[~free] = 0.0
        if friction > 0.0:
            for starts, ends, radius in capsule_tracks:
                ca, cb = starts[substep + 1], ends[substep + 1]
                collider_velocity = ((starts[substep + 1] - starts[substep]) +
                                     (ends[substep + 1] - ends[substep])) / (2.0 * h)
                for i in range(len(x)):
                    if not free[i]:
                        continue
                    closest = _closest_axis(x[i], ca, cb)
                    delta = x[i] - closest
                    distance = float(np.linalg.norm(delta))
                    if distance <= radius + 1e-8:
                        normal = delta / distance if distance > 1e-15 else np.array((1.0, 0.0, 0.0))
                        relative = velocity[i] - collider_velocity
                        tangent = relative - normal * float(np.dot(relative, normal))
                        tangent_length = float(np.linalg.norm(tangent))
                        if tangent_length > 1e-15:
                            # Coulomb bound: tangential velocity change is limited
                            # by the normal velocity correction from this contact.
                            limit = friction * normal_contact_budget[i]
                            velocity[i] -= tangent * (min(tangent_length, limit) / tangent_length)

    seam_gaps = [max(0.0, float(np.linalg.norm(x[b] - x[a])) - rest * (1.0 - (1.0 if ramp == 0 else min(1.0, total_time / ramp))))
                 for a, b, rest in rests]
    strains = []
    for edge in structural:
        a, b = edge['vertices']
        rest_length = float(np.linalg.norm(original[b] - original[a]))
        if rest_length > 0:
            strains.append(abs(float(np.linalg.norm(x[b] - x[a])) - rest_length) / rest_length)
    if not np.isfinite(x).all():
        raise ValueError('solver produced non-finite positions')
    return {'positions': x.tolist(), 'max_seam_gap': max(seam_gaps, default=0.0),
            'max_strain': max(strains, default=0.0), 'structural_edges': structural,
            'bending_hinges': bending_hinges,
            'unsatisfiable_contacts': [{'vertex': vertex, 'capsule': capsule}
                                       for vertex, capsule in sorted(unsatisfiable)]}
