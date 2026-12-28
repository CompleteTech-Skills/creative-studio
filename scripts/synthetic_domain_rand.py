"""Deterministic, renderer-independent tabletop scene samples.

Coordinates are right-handed Y-up meters. Tabletop min/max give an XZ
rectangle and a common Y surface; hero min/max give a world-space AABB.
Distractor sizes are XYZ extents, placed axis-aligned on that surface.
Materials map names to roughness [min,max] and albedo RGB channel ranges,
all in [0,1]. Camera radius is horizontal distance from target and height
is absolute world Y; azimuth is sampled over a full turn. Camera rotation is
an XYZW quaternion, with local -Z facing the target.

sample_frame returns the input seed and frame index alongside sampled world
transforms, AABBs and material values. Attempts are bounded per distractor;
exhaustion reports failure and does not prove that no packing exists.
"""
import hashlib
import math
import random

import camera3d_math


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return float(value)


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'{name} must have three components')
    return [_number(v, name) for v in value]


def _range(value, name, low=None, high=None):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must have two bounds')
    a, b = (_number(v, name) for v in value)
    if a > b or (low is not None and a < low) or (high is not None and b > high):
        raise ValueError(f'{name} has invalid bounds')
    return a, b


def _uniform(rng, low, high):
    if math.isfinite(high - low):
        return rng.uniform(low, high)
    # Opposite finite endpoints can have an unrepresentable span.
    t = rng.random()
    return (1 - t) * low + t * high


def _box(value, name):
    minimum = _vector(value['min'], name)
    maximum = _vector(value['max'], name)
    if any(a > b for a, b in zip(minimum, maximum)):
        raise ValueError(f'{name} bounds are inverted')
    return minimum, maximum


def _overlap(a, b):
    return all(a[0][i] < b[1][i] and b[0][i] < a[1][i] for i in range(3))


def _orbit_rotation(position, target, azimuth):
    offset = [p - t for p, t in zip(position, target)]
    if not all(map(math.isfinite, offset)):
        # A finite height and target can also be more than one float span apart.
        offset = [p / 2 - t / 2 for p, t in zip(position, target)]
    scale = max(map(abs, offset))
    if scale == 0:
        raise ValueError('sampled camera position coincides with target')
    # Aim using a direction independent of the camera's distance in meters.
    backward = [component / scale for component in offset]
    up = (0, 1, 0)
    if abs(backward[1]) > math.hypot(backward[0], backward[2]):
        # The sampled azimuth defines camera right even directly over the target.
        right = (math.sin(azimuth), 0, -math.cos(azimuth))
        up = camera3d_math.cross(backward, right)
    return camera3d_math.look_at(backward, (0, 0, 0), up).tolist()


def sample_frame(spec, *, seed, frame_index, max_attempts=1000):
    """Sample one frame independently; raise ValueError if placement fails."""
    for value, name, minimum in ((seed, 'seed', None), (frame_index, 'frame_index', 0),
                                  (max_attempts, 'max_attempts', 1)):
        if isinstance(value, bool) or not isinstance(value, int) or (minimum is not None and value < minimum):
            raise ValueError(f'{name} must be an integer' + (f' >= {minimum}' if minimum is not None else ''))
    # Hash the unambiguous decimal pair, independent of Python's hash randomization.
    digest = hashlib.sha256(f'{seed}:{frame_index}'.encode('ascii')).digest()
    rng = random.Random(int.from_bytes(digest, 'big'))
    table_min, table_max = _box(spec['tabletop'], 'tabletop')
    if table_min[1] != table_max[1] or any(table_min[i] >= table_max[i] for i in (0, 2)):
        raise ValueError('tabletop must be a nonempty horizontal rectangle')
    hero = _box(spec['hero'], 'hero')
    boxes = [hero]
    distractors = []
    for item in spec['distractors']:
        size = _vector(item['size'], 'distractor size')
        if any(x <= 0 for x in size):
            raise ValueError('distractor size must be positive')
        if any(size[i] > table_max[i] - table_min[i] for i in (0, 2)):
            raise ValueError('distractor cannot fit on tabletop')
        half = [extent / 2 for extent in size]
        for _ in range(max_attempts):
            x = _uniform(rng, table_min[0], table_max[0] - size[0])
            z = _uniform(rng, table_min[2], table_max[2] - size[2])
            origin = [x, table_min[1], z]
            translation = [a + h for a, h in zip(origin, half)]
            if not all(a < c < a + extent and math.isfinite(a + extent)
                       for a, c, extent in zip(origin, translation, size)):
                continue
            # Rounding the center can move either face. Check the actual transform.
            minimum = [c - h for c, h in zip(translation, half)]
            maximum = [c + h for c, h in zip(translation, half)]
            if not all(math.isfinite(a) and a < c < b and math.isfinite(b)
                       for a, c, b in zip(minimum, translation, maximum)):
                continue
            # Allow coordinate-scale rounding, but not a meaningful gap or
            # penetration relative to the height or greater than a picometer.
            # Keep the actual faces for collision checks.
            support_tol = min(max(math.ulp(translation[1]), math.ulp(table_min[1])),
                              size[1] * 1e-9, 1e-12)
            if abs(minimum[1] - table_min[1]) > support_tol:
                continue
            if any(minimum[i] < table_min[i] or maximum[i] > table_max[i] for i in (0, 2)):
                continue
            box = (minimum, maximum)
            if not any(_overlap(box, other) for other in boxes):
                boxes.append(box)
                distractors.append({'id': item['id'], 'translation': translation,
                                    'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1],
                                    'bounds': {'min': minimum, 'max': maximum}})
                break
        else:
            raise ValueError(f'could not place distractor {item["id"]!r} within {max_attempts} attempts')
    materials = {}
    for name, material in spec['materials'].items():
        roughness = _range(material['roughness'], 'roughness', 0, 1)
        albedo = material['albedo']
        if not isinstance(albedo, (list, tuple)) or len(albedo) != 3:
            raise ValueError('albedo must have three channel ranges')
        channels = [_range(channel, 'albedo', 0, 1) for channel in albedo]
        materials[name] = {'roughness': rng.uniform(*roughness),
                           'albedo': [rng.uniform(*channel) for channel in channels]}
    camera = spec['camera']
    target = _vector(camera['target'], 'camera target')
    radius = _range(camera['radius'], 'camera radius', 0)
    height = _range(camera['height'], 'camera height')
    if radius[0] <= 0:
        raise ValueError('camera radius must be positive')
    angle = rng.uniform(0, 2 * math.pi)
    distance = rng.uniform(*radius)
    position = [target[0] + distance * math.cos(angle), _uniform(rng, *height),
                target[2] + distance * math.sin(angle)]
    rotation = _orbit_rotation(position, target, angle)
    return {'seed': seed, 'frame_index': frame_index, 'distractors': distractors,
            'materials': materials, 'camera': {'translation': position, 'rotation': rotation,
                                                'scale': [1, 1, 1]}}
