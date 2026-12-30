"""Portable fixed-topology ribbon meshes from world-space spring-chain samples."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from physics_point_cache import encode_cache, decode_cache, frame_hash
from physics_spring_chain import MAX_FRAMES, MAX_SEGMENTS, solve_chain

MAX_WIDTH = 1e3


def _trajectory(value):
    if isinstance(value, np.ndarray):
        valid = (value.ndim == 3 and 2 <= value.shape[0] <= MAX_FRAMES and
                 2 <= value.shape[1] <= MAX_SEGMENTS + 1 and value.shape[2] == 3)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        valid = (2 <= len(value) <= MAX_FRAMES and all(
            isinstance(frame, Sequence) and not isinstance(frame, (str, bytes)) and
            2 <= len(frame) <= MAX_SEGMENTS + 1 and
            all(isinstance(point, Sequence) and len(point) == 3 for point in frame)
            for frame in value))
    else:
        valid = False
    if not valid:
        raise ValueError('invalid chain trajectory shape')
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid chain trajectory') from exc
    if not np.isfinite(points).all() or np.any(np.abs(points) > 1e6):
        raise ValueError('invalid chain trajectory')
    return points


def _unit(vector, fallback=None):
    length = math.hypot(*vector)
    if length <= 1e-14:
        return None if fallback is None else fallback.copy()
    return vector / length


def _frame(points):
    edges = np.diff(points, axis=0)
    tangents = []
    for i in range(len(points)):
        vector = edges[0] if i == 0 else edges[-1] if i == len(points) - 1 else edges[i - 1] + edges[i]
        if np.linalg.norm(vector) <= 1e-14:
            vector = edges[min(i, len(edges) - 1)]
        tangents.append(_unit(vector, _unit(edges[0])))
    tangent = tangents[0]
    axis = np.eye(3)[int(np.argmin(np.abs(tangent)))]
    normal = _unit(axis - np.dot(axis, tangent) * tangent)
    normals = [normal]
    for previous, current in zip(tangents, tangents[1:]):
        axis = np.cross(previous, current)
        sine = math.hypot(*axis)
        cosine = float(np.clip(np.dot(previous, current), -1.0, 1.0))
        if sine > 1e-14:
            axis /= sine
            angle = math.atan2(sine, cosine)
            normal = (normal * math.cos(angle) + np.cross(axis, normal) * math.sin(angle) +
                      axis * np.dot(axis, normal) * (1.0 - math.cos(angle)))
        normal = _unit(normal - np.dot(normal, current) * current, normal)
        normals.append(normal)
    return tangents, normals


def build_strand_cache(root_positions, rest_segments, *, fps, substeps, stiffness,
                       drag, damping, max_angle_rad, gravity, half_width,
                       time_codes_per_second=None):
    """Solve, ribbonize and encode a chain. Rest vectors remain world-space offsets."""
    if type(half_width) not in (int, float):
        raise ValueError('invalid half_width')
    try:
        width = float(half_width)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid half_width') from exc
    if not math.isfinite(width) or not 0 < width <= MAX_WIDTH:
        raise ValueError('invalid half_width')
    rate = fps if time_codes_per_second is None else time_codes_per_second
    if type(rate) not in (int, float):
        raise ValueError('invalid time-code rate')
    try:
        rate = float(rate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid time-code rate') from exc
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('invalid time-code rate')
    chain = _trajectory(solve_chain(root_positions, rest_segments, fps=fps,
                                    substeps=substeps, stiffness=stiffness, drag=drag,
                                    damping=damping, max_angle_rad=max_angle_rad,
                                    gravity=gravity))
    count = chain.shape[1]
    triangles = []
    for i in range(count - 1):
        a, b = 2 * i, 2 * i + 1
        triangles.extend(((a, a + 2, b), (b, a + 2, b + 2)))
    samples = []
    previous_normal = None
    for frame_index, points in enumerate(chain):
        tangents, normals = _frame(points)
        if previous_normal is not None and np.dot(normals[0], previous_normal) < 0:
            normals = [-normal for normal in normals]
        previous_normal = normals[0].copy()
        vertices = []
        for point, tangent, normal in zip(points, tangents, normals):
            side = _unit(np.cross(tangent, normal))
            vertices.extend((tuple(float(v) for v in point - side * width),
                             tuple(float(v) for v in point + side * width)))
        samples.append((frame_index * rate / float(fps), vertices))
    encoded = encode_cache(triangles, samples, time_codes_per_second=rate)
    identities = {time: frame_hash(vertices) for time, vertices in samples}
    solver = {'fps': fps, 'substeps': substeps, 'stiffness': stiffness,
              'drag': drag, 'damping': damping, 'max_angle_rad': max_angle_rad,
              'gravity': tuple(float(value) for value in gravity)}
    inputs = {'rest_segments': np.asarray(rest_segments, dtype=np.float64).tolist(),
              'root_positions': np.asarray(root_positions, dtype=np.float64).tolist(),
              'half_width': width}
    metadata = {'sample_rate': rate, 'source': 'physics_spring_chain.solve_chain',
                'solver': solver, 'solver_inputs': inputs, 'frame_hashes': identities}
    return {'triangles': triangles, 'samples': samples, 'centerlines': chain.tolist(),
            'data': encoded, 'identities': identities, 'metadata': metadata}


def decode_strand_cache(result):
    """Reopen a build_strand_cache result and verify all sample identities."""
    if not isinstance(result, dict) or not {'triangles', 'data', 'metadata'} <= result.keys():
        raise ValueError('invalid strand cache result')
    metadata = result['metadata']
    if not isinstance(metadata, dict) or 'sample_rate' not in metadata or 'frame_hashes' not in metadata:
        raise ValueError('invalid strand metadata')
    return decode_cache(result['data'], result['triangles'], metadata['frame_hashes'],
                        expected_time_codes_per_second=metadata['sample_rate'])
