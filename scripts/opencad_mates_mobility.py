"""Solved-pose numerical and topological diagnostics for rigid mate graphs.

The numerical result describes the local residual Jacobian at the supplied
pose. It does not establish global uniqueness or classify a singularity.
"""
import math

import numpy as np

import opencad_mates_solver as solver
from opencad_mates_contracts import validate_mate_graph

# Guard before allocating the dense finite-difference Jacobian.
_MAX_JACOBIAN_ELEMENTS = 2_000_000
_TRANSLATION_STEP_M = 1e-6
_ROTATION_STEP_RAD = 1e-6


def _signature(mate):
    """Canonical exact constraint identity, independent of endpoint order."""
    a = (mate['part_a'], mate['datum_a'])
    b = (mate['part_b'], mate['datum_b'])
    endpoints = tuple(sorted((a, b)))
    options = tuple((key, mate[key]) for key in ('flip_normal', 'offset_m', 'angle_rad')
                    if key in mate)
    return mate['type'], endpoints, options


def _groups(mates):
    buckets = {}
    for index, mate in enumerate(mates):
        buckets.setdefault(_signature(mate), []).append(index)
    return [indices for _, indices in sorted(buckets.items(), key=lambda item: item[0])
            if len(indices) > 1]


def _scaled_residual(vector, mates, distance_scale_m, angle_scale_rad):
    """Scale residual components by their physical units before differentiation."""
    scaled = np.asarray(vector, dtype=float).copy()
    offset = 0
    for mate in mates:
        position_count = 1 if mate['type'] == 'coplanar' else 3
        scaled[offset:offset + position_count] /= distance_scale_m
        offset += position_count
        scaled[offset:offset + 3] /= angle_scale_rad
        offset += 3
    return scaled


def analyze_mobility(graph, datum_sets, transforms, *, distance_scale_m=1e-3,
                     angle_scale_rad=1e-3, position_tolerance_m=1e-5,
                     angle_tolerance_rad=1e-4, max_jacobian_elements=_MAX_JACOBIAN_ELEMENTS):
    """Analyze local freedom at a solved pose.

    The returned ``numerical_rank`` and ``nullity`` come from the normalized
    finite-difference residual Jacobian. ``topological_mobility`` counts one
    independent mate group once, using 3 constraints for coplanar and 4 for
    coaxial or concentric constraints. Duplicate exact groups are reported
    separately and are not counted twice in that estimate.
    """
    scales = (distance_scale_m, angle_scale_rad, position_tolerance_m,
              angle_tolerance_rad)
    if not all(math.isfinite(value) and value > 0 for value in scales):
        raise ValueError('Scales and solved-pose tolerances must be positive and finite')
    if type(max_jacobian_elements) is not int or max_jacobian_elements < 1:
        raise ValueError('max_jacobian_elements must be a positive integer')

    validate_mate_graph(graph, datum_sets)
    # Use the same deterministic row order for the base and all perturbations.
    mates = sorted(graph['mates'], key=lambda m: tuple((k, str(v)) for k, v in sorted(m.items())))
    ordered_graph = dict(graph, mates=mates)
    _, state = solver._prepare(ordered_graph, datum_sets, transforms)
    grounded = graph['grounded_part_id']
    parts = sorted(set(state) - {grounded})
    vector, details = solver.mate_residuals(ordered_graph, datum_sets, transforms)
    if any(item['position_m'] > position_tolerance_m or
           item['angle_rad'] > angle_tolerance_rad for item in details):
        raise ValueError('Mobility analysis requires a solved pose with converged residuals')

    rows, columns = len(vector), 6 * len(parts)
    if rows * columns > max_jacobian_elements:
        raise ValueError('Mobility Jacobian exceeds max_jacobian_elements')
    groups = _groups(mates)
    # Count unique exact mate groups rather than solver residual vector components.
    seen = set()
    constraints_by_pair = {}
    independent_by_type = {'coplanar': 3, 'coaxial': 4, 'concentric': 4}
    for mate in mates:
        identity = _signature(mate)
        if identity not in seen:
            seen.add(identity)
            pair = tuple(sorted((mate['part_a'], mate['part_b'])))
            constraints_by_pair.setdefault(pair, []).append(mate['type'])
    constraints = 0
    for types in constraints_by_pair.values():
        count = sum(independent_by_type[kind] for kind in types)
        # An aligned coplanar mate shares two direction constraints with a
        # coaxial/concentric mate between the same rigid parts.
        if 'coplanar' in types and ('coaxial' in types or 'concentric' in types):
            count -= 2
        constraints += count
    topological = max(0, columns - constraints)

    jacobian = np.empty((rows, columns), dtype=float)
    for column in range(columns):
        part_index, component = divmod(column, 6)
        part = parts[part_index]
        step = _TRANSLATION_STEP_M if component < 3 else _ROTATION_STEP_RAD
        delta = np.zeros(columns, dtype=float)
        delta[column] = step
        plus_state = solver._step(state, parts, delta)
        minus_state = solver._step(state, parts, -delta)

        def to_transforms(sample_state):
            result = {}
            for name, (translation, rotation) in sample_state.items():
                result[name] = {'translation': translation.tolist(),
                                'quaternion': solver._quaternion(rotation)}
            result[grounded] = dict(transforms[grounded])
            return result

        plus, _ = solver.mate_residuals(ordered_graph, datum_sets, to_transforms(plus_state))
        minus, _ = solver.mate_residuals(ordered_graph, datum_sets, to_transforms(minus_state))
        plus = _scaled_residual(plus, mates, distance_scale_m, angle_scale_rad)
        minus = _scaled_residual(minus, mates, distance_scale_m, angle_scale_rad)
        jacobian[:, column] = (plus - minus) / (2 * step)

    singular_values = np.linalg.svd(jacobian, compute_uv=False) if rows and columns else np.array([])
    largest = float(singular_values[0]) if len(singular_values) else 0.0
    tolerance = float(max(jacobian.shape, default=0) * np.finfo(float).eps * largest)
    rank = int(np.count_nonzero(singular_values > tolerance))
    return {
        'numerical_rank': rank,
        'nullity': columns - rank,
        'singular_values': singular_values.tolist(),
        'tolerance': tolerance,
        'topological_mobility': topological,
        'redundant_mate_groups': groups,
    }
