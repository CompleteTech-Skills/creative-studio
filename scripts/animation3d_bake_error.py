"""Compare two native rig clips through evaluated joints and skinned vertices."""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

from rig_animation import evaluate_animation, validate_animation
from rig_errors import require
from rig_math import decompose, qangle
from rig_skeleton import evaluate_fk
from rig_skinning import evaluate_deformation


_DEFAULT_MAX_SAMPLES = 4096


def _tolerance(name: str, value: float) -> float:
    require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)) and value >= 0,
            'RIG_BAKE_ERROR_TOLERANCE',
            f'{name} must be a finite, nonnegative number.', stage='animation3d-bake-error')
    return float(value)


def _sampling_times(source: dict, candidate: dict, max_samples: int) -> tuple[list[float], int]:
    keys = {0.0, float(source['duration'])}
    for clip in (source, candidate):
        keys.update(float(time) for track in clip['tracks'] for time in track['times'])
    exact = sorted(keys)
    require(len(exact) <= max_samples, 'RIG_BAKE_ERROR_SAMPLE_BUDGET',
            'Exact key times exceed the bake comparison sample budget.',
            stage='animation3d-bake-error', expected=max_samples, observed=len(exact))
    # Add one midpoint to every key interval first. This catches interior
    # reductions and gives a clear, bounded coverage guarantee per interval.
    mids = [(a + b) * 0.5 for a, b in zip(exact, exact[1:]) if b > a]
    require(len(exact) + len(mids) <= max_samples,
            'RIG_BAKE_ERROR_SAMPLE_BUDGET',
            'Sample budget cannot cover every exact key and one midpoint per interval.',
            stage='animation3d-bake-error', expected=len(exact) + len(mids), observed=max_samples)
    samples = sorted(set(exact + mids))
    return samples, len(exact)


def compare_bake_error(rig, source: dict, candidate: dict, *,
                       position_tolerance: float, angular_tolerance: float,
                       morph_tolerance: float, vertex_tolerance: float,
                       vertex_indices=None, max_samples: int = _DEFAULT_MAX_SAMPLES) -> dict:
    """Measure worst evaluated differences across source and baked clips.

    The sample set contains every key time from either clip, both boundaries,
    and a midpoint in each interval when the supplied sample budget permits.
    Vertex indices, when provided, are applied to every mesh and must exist on
    each mesh. The limit is per clip pair; each sample evaluates both clips.
    """
    tolerances = {
        'position': _tolerance('position_tolerance', position_tolerance),
        'angular': _tolerance('angular_tolerance', angular_tolerance),
        'morph': _tolerance('morph_tolerance', morph_tolerance),
        'vertex': _tolerance('vertex_tolerance', vertex_tolerance),
    }
    require(isinstance(max_samples, Integral) and not isinstance(max_samples, (bool, np.bool_))
            and 2 <= max_samples <= _DEFAULT_MAX_SAMPLES,
            'RIG_BAKE_ERROR_SAMPLE_BUDGET',
            f'max_samples must be an integer in [2, {_DEFAULT_MAX_SAMPLES}].',
            stage='animation3d-bake-error')
    validate_animation(rig, source)
    validate_animation(rig, candidate)
    require(source['duration'] == candidate['duration'], 'RIG_BAKE_ERROR_DURATION',
            'Source and candidate clips must have exactly matching durations.',
            stage='animation3d-bake-error', expected=source['duration'], observed=candidate['duration'])
    samples, exact_count = _sampling_times(source, candidate, int(max_samples))

    indices = None
    if vertex_indices is not None:
        require(isinstance(vertex_indices, (list, tuple, set)) and bool(vertex_indices)
                and all(isinstance(index, Integral) and not isinstance(index, (bool, np.bool_))
                        and index >= 0 for index in vertex_indices),
                'RIG_BAKE_ERROR_VERTEX_SELECTION',
                'vertex_indices must be a nonempty sequence of nonnegative integers.',
                stage='animation3d-bake-error')
        indices = sorted(set(map(int, vertex_indices)))

    max_position = max_angular = max_morph = max_vertex = 0.0
    worst = {'joint_position': None, 'joint_angular': None, 'morph': None, 'vertex': None}
    meshes = rig.geometry.by_id()
    for mesh_id, mesh in meshes.items():
        selected = range(len(mesh.positions)) if indices is None else indices
        require(all(index < len(mesh.positions) for index in selected),
                'RIG_BAKE_ERROR_VERTEX_SELECTION',
                'A selected vertex index is outside a mesh.', stage='animation3d-bake-error', asset=mesh_id)

    for time in samples:
        evaluated = []
        for clip in (source, candidate):
            pose = evaluate_animation(rig, clip, time)['pose']
            world = evaluate_fk(rig.skeleton, pose)
            deformation = evaluate_deformation(rig, pose)
            evaluated.append((pose, world, deformation))
        (pose_a, world_a, deformation_a), (pose_b, world_b, deformation_b) = evaluated

        for joint in world_a:
            matrix_a, matrix_b = world_a[joint], world_b[joint]
            position = float(np.linalg.norm(matrix_a[:3, 3] - matrix_b[:3, 3]))
            angular = qangle(decompose(matrix_a)['rotation'], decompose(matrix_b)['rotation'])
            if position > max_position:
                max_position = position
                worst['joint_position'] = {'time': time, 'joint': joint, 'error': position}
            if angular > max_angular:
                max_angular = angular
                worst['joint_angular'] = {'time': time, 'joint': joint, 'error': angular}

        for mesh_id, mesh in meshes.items():
            names = list(mesh.morphs)
            weights_a = pose_a.get('morphs', {}).get(mesh_id, {})
            weights_b = pose_b.get('morphs', {}).get(mesh_id, {})
            for morph in names:
                default = mesh.morph_defaults.get(morph, 0.0)
                error = abs(float(weights_a.get(morph, default)) - float(weights_b.get(morph, default)))
                if error > max_morph:
                    max_morph = error
                    worst['morph'] = {'time': time, 'mesh': mesh_id, 'morph': morph, 'error': error}
            selected = range(len(mesh.positions)) if indices is None else indices
            for index in selected:
                delta = deformation_a[mesh_id]['positions'][index] - deformation_b[mesh_id]['positions'][index]
                distance = float(np.linalg.norm(delta))
                if distance > max_vertex:
                    max_vertex = distance
                    worst['vertex'] = {'time': time, 'mesh': mesh_id, 'vertex': int(index), 'displacement': distance}

    return {
        'within_tolerance': (max_position <= tolerances['position']
                             and max_angular <= tolerances['angular']
                             and max_morph <= tolerances['morph']
                             and max_vertex <= tolerances['vertex']),
        'sample_times': samples,
        'sampling': {'exact_key_times': exact_count, 'midpoint_coverage': True,
                     'intervals': max(0, exact_count - 1), 'sample_budget': int(max_samples),
                     'evaluations': len(samples) * 2},
        'max_joint_position_error': max_position,
        'max_joint_angular_error': max_angular,
        'max_morph_error': max_morph,
        'max_vertex_displacement': max_vertex,
        'worst': worst,
        'worst_vertex': worst['vertex'],
        'tolerances': tolerances,
    }
