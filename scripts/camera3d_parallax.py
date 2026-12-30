"""Numerical camera-travel and relative landmark motion measurements.

This module projects validated evaluated camera states and static world points.
It does not inspect rendered pixels, infer occlusion, or establish image quality
or film acceptance.
"""
from __future__ import annotations

import math
import re

import camera3d_contracts
import camera3d_math


MAX_SAMPLES = 256
MAX_LANDMARKS = 4096
MAX_PAIRS = 4096


def _render_identity(value):
    return value['id'], value['version'], value['kind']


def _time_key(sample):
    time = sample['time']
    return time['frame'], time['subframe_ticks']


def _name(value, what):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.:-]{0,127}', value):
        raise ValueError(f'camera3d {what} requires a portable identifier')
    return value


def _landmarks(value):
    import numpy as np
    if not isinstance(value, dict) or not 1 <= len(value) <= MAX_LANDMARKS:
        raise ValueError('camera3d requires 1..4096 named landmarks')
    result = {}
    folded = set()
    for name, point in value.items():
        name = _name(name, 'landmark name')
        if name.casefold() in folded:
            raise ValueError('camera3d landmark names must be unique ignoring case')
        folded.add(name.casefold())
        if (not isinstance(point, (list, tuple)) or len(point) != 3
                or any(isinstance(x, bool) or not isinstance(x, (int, float))
                       or abs(x) > 1e9 or not math.isfinite(x) for x in point)):
            raise ValueError('camera3d landmarks require finite world-space XYZ points')
        result[name] = np.asarray(point, dtype=float)
    return result


def _pairs(value, landmarks):
    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > MAX_PAIRS:
        raise ValueError('camera3d pair mapping exceeds its bound')
    result, folded = {}, set()
    for name, pair in value.items():
        name = _name(name, 'pair name')
        if name.casefold() in folded:
            raise ValueError('camera3d pair names must be unique ignoring case')
        folded.add(name.casefold())
        if (not isinstance(pair, dict) or set(pair) != {'near', 'far'}
                or not isinstance(pair.get('near'), str) or not isinstance(pair.get('far'), str)
                or pair['near'] not in landmarks or pair['far'] not in landmarks or pair['near'] == pair['far']):
            raise ValueError('camera3d pair must name distinct known near and far landmarks')
        result[name] = (pair['near'], pair['far'])
    return result


def _exclusion(projected, projection):
    depth = projected['depth_m']
    p = projection
    if depth < p['near_clip_m']:
        return 'near_clip'
    if depth > p['far_clip_m']:
        return 'far_clip'
    if not projected['inside']:
        return 'outside_frustum'
    return None


def analyze(samples, render, landmarks, pairs=None):
    """Measure projected tracks and near/far relative motion for static points.

    ``translation_px`` compares each projected point with the same camera
    orientation and optics placed at the first sample's camera center. Pair
    displacement is the last-minus-first change of near-minus-far screen offset.
    """
    import numpy as np

    if not isinstance(samples, (list, tuple)) or not 1 <= len(samples) <= MAX_SAMPLES:
        raise ValueError(f'camera3d requires 1..{MAX_SAMPLES} evaluated samples')
    camera3d_contracts.validate(render, 'render')
    points = _landmarks(landmarks)
    named_pairs = _pairs(pairs, points)
    first = samples[0]
    identity_fields = ('camera', 'scene', 'shot', 'fps', 'duration_frames', 'render')
    for index, sample in enumerate(samples):
        camera3d_contracts.validate(sample, 'evaluated')
        camera3d_math.validate_evaluated_matrices(sample)
        if index:
            for field in identity_fields:
                if sample[field] != first[field]:
                    raise ValueError(f'camera3d sample sequence changes {field}')
            if _time_key(sample) <= _time_key(samples[index - 1]):
                raise ValueError('camera3d sample times must be strictly increasing')
        if _render_identity(sample['render']) != _render_identity(render):
            raise ValueError('camera3d evaluated sample render reference does not match supplied render')
        expected = camera3d_math.projection_matrix(
            dict(schema_version=1, kind='camera3d-optics', id='parallax-optics', version='1.0.0',
                 projection=sample['projection'], depth_of_field=sample['depth_of_field']), render)
        if not np.allclose(np.asarray(sample['projection_matrix'], dtype=float), expected, rtol=1e-9, atol=1e-9):
            raise ValueError('camera3d evaluated projection matrix disagrees with render settings')
    initial_center = np.asarray(first['world_matrix'], dtype=float)[:3, 3]
    width, height = render['width'], render['height']
    tracks = {name: [] for name in points}
    for sample in samples:
        world = np.asarray(sample['world_matrix'], dtype=float)
        fixed = world.copy()
        fixed[:3, 3] = initial_center
        projection_matrix = np.asarray(sample['projection_matrix'], dtype=float)
        optical_projection = sample['projection']
        for name, point in points.items():
            actual = camera3d_math.project(point, world, projection_matrix, width, height)
            fixed_result = camera3d_math.project(point, fixed, projection_matrix, width, height)
            reason = _exclusion(actual, optical_projection)
            fixed_reason = _exclusion(fixed_result, optical_projection)
            visible = reason is None
            translation = None
            fixed_pixel = fixed_result['pixel'] if fixed_reason is None else None
            pixel = actual['pixel'] if visible else None
            if visible and fixed_pixel is not None:
                translation = [float(actual['pixel'][axis] - fixed_pixel[axis]) for axis in range(2)]
            tracks[name].append(dict(pixel=pixel, fixed_center_pixel=fixed_pixel,
                                     translation_px=translation, visible=visible, exclusion=reason))

    pair_results = {}
    for name, (near, far) in named_pairs.items():
        start_near, start_far = tracks[near][0], tracks[far][0]
        end_near, end_far = tracks[near][-1], tracks[far][-1]
        displacement = translation_displacement = None
        if all(entry['visible'] for entry in (start_near, start_far, end_near, end_far)):
            displacement = [float((end_near['pixel'][axis] - end_far['pixel'][axis])
                                  - (start_near['pixel'][axis] - start_far['pixel'][axis])) for axis in range(2)]
            if all(entry['translation_px'] is not None for entry in (start_near, start_far, end_near, end_far)):
                translation_displacement = [float((end_near['translation_px'][axis] - end_far['translation_px'][axis])
                                                   - (start_near['translation_px'][axis] - start_far['translation_px'][axis]))
                                            for axis in range(2)]
        pair_results[name] = dict(near=near, far=far, displacement_px=displacement,
                                  translation_displacement_px=translation_displacement)
    return dict(tracks=tracks, pairs=pair_results)
