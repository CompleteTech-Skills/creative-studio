"""Offline rigid vessel animation export and checked ocean look description.

Input poses are column-vector 4x4 transforms in metres, in the glTF
right-handed Y-up coordinate convention. The static mesh is retained beneath a
single animated parent node. This module does not simulate or render water.
"""
from __future__ import annotations

import math

import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_gltf import build_static_gltf
from rig_math import matrix_quaternion

MAX_SAMPLES = min(100_000, DEFAULT_LIMITS['keyframes'])


def _number(value, name, low, high):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and low <= value <= high and math.isfinite(value),
            'OCEAN_MATERIAL', f'{name} must be finite and in [{low}, {high}].')
    return float(value)


def _checked_material(material):
    require(isinstance(material, dict), 'OCEAN_MATERIAL', 'Material parameters must be an object.')
    required = {'absorption', 'foam_roughness', 'wet_roughness', 'wet_darkening'}
    require(set(material) == required, 'OCEAN_MATERIAL', 'Material parameters must contain exactly the supported fields.')
    return {
        'ior': 1.333,
        'absorption': _number(material['absorption'], 'absorption', 0.0, 100.0),
        'foam_roughness': _number(material['foam_roughness'], 'foam_roughness', 0.0, 1.0),
        'wet_roughness': _number(material['wet_roughness'], 'wet_roughness', 0.0, 1.0),
        'wet_darkening': _number(material['wet_darkening'], 'wet_darkening', 0.0, 1.0),
    }


def _validated_samples(poses, times):
    try:
        pose_values = list(poses)
        time_values = np.asarray(list(times), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('poses and times must be finite sequences') from exc
    require(1 <= len(pose_values) <= MAX_SAMPLES and time_values.shape == (len(pose_values),),
            'OCEAN_SAMPLES', f'Animation needs 1 to {MAX_SAMPLES} matching samples.')
    require(np.isfinite(time_values).all() and np.all(time_values >= 0)
            and np.all(np.diff(time_values) > 0), 'OCEAN_TIMES', 'Times must be finite, nonnegative and strictly increasing.')
    with np.errstate(over='ignore', invalid='ignore'):
        encoded_times = time_values.astype(np.float32)
    require(np.isfinite(encoded_times).all() and np.all(np.diff(encoded_times) > 0),
            'OCEAN_TIMES', 'Times must remain distinct after float32 conversion.')
    translations, rotations = [], []
    previous = None
    for item in pose_values:
        matrix = np.asarray(item, dtype=np.float64)
        require(matrix.shape == (4, 4) and np.isfinite(matrix).all(),
                'OCEAN_POSE', 'Each pose must be a finite 4x4 matrix.')
        require(np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0),
                'OCEAN_POSE', 'Pose must be affine with a canonical final row.')
        linear = matrix[:3, :3]
        require(np.allclose(linear.T @ linear, np.eye(3), atol=1e-6, rtol=0)
                and np.linalg.det(linear) > 0,
                'OCEAN_POSE', 'Pose rotation must be proper and rigid; scale and shear are not supported.')
        q = matrix_quaternion(linear)
        if previous is not None and np.dot(previous, q) < 0:
            q = -q
        translations.append(matrix[:3, 3])
        rotations.append(q)
        previous = q
    with np.errstate(over='ignore', invalid='ignore'):
        encoded_translations = np.asarray(translations, dtype=np.float32)
        encoded_rotations = np.asarray(rotations, dtype=np.float32)
    require(np.isfinite(encoded_translations).all() and np.isfinite(encoded_rotations).all(),
            'OCEAN_POSE', 'Pose values must remain finite after float32 conversion.')
    return encoded_times, encoded_translations, encoded_rotations


def export_animated_prop(geometry, poses, times, *, units, coordinate_convention, material, destination):
    """Write a rigid animated GLB and its digest-bound serializable job record.

    Poses are rigid world transforms in metres using the stated glTF Y-up
    coordinate convention. `material` contains absorption, foam_roughness,
    wet_roughness and wet_darkening scalar fields.
    """
    require(units == 'm', 'OCEAN_UNITS', "units must be 'm'.")
    require(coordinate_convention == 'gltf-right-handed-y-up', 'OCEAN_COORDINATES',
            "coordinate_convention must be 'gltf-right-handed-y-up'.")
    require(str(destination).lower().endswith('.glb'), 'OCEAN_DESTINATION',
            'Animated vessel exports require a .glb destination.')
    encoded_times, translations, rotations = _validated_samples(poses, times)
    look = _checked_material(material)
    builder = build_static_gltf(geometry)
    base_nodes = list(builder.json['scenes'][0]['nodes'])
    parent = len(builder.json['nodes'])
    builder.json['nodes'].append({'name': 'animated-prop', 'children': base_nodes})
    builder.json['scenes'][0]['nodes'] = [parent]
    samplers, channels = [], []
    for path, values, kind in (('translation', translations, 'VEC3'), ('rotation', rotations, 'VEC4')):
        sampler = len(samplers)
        samplers.append({'input': builder.accessor(encoded_times, 'SCALAR', bounds=True),
                         'output': builder.accessor(values, kind), 'interpolation': 'LINEAR'})
        channels.append({'sampler': sampler, 'target': {'node': parent, 'path': path}})
    builder.json['animations'] = [{'name': 'vessel-motion', 'samplers': samplers, 'channels': channels}]
    output = builder.write(destination)
    return {
        'schema_version': 1,
        'kind': 'offline-vessel-animation-export',
        'glb_sha256': output.sha256,
        'units': units,
        'coordinate_convention': coordinate_convention,
        'sample_count': int(len(encoded_times)),
        'duration': float(encoded_times[-1] - encoded_times[0]),
        'water': look,
    }
