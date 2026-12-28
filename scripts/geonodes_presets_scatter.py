"""Offline reference placements for the poisson_scatter surface preset.

Scene3D uses right-handed Y-up coordinates (X/Z ground plane). Blender uses
Z-up; vectors convert as (x, y, z) -> (x, -z, y). Spin is a right-handed
angle in radians about the preset's up axis: canonical +Y, Blender +Z. It is
not a surface-normal alignment or an executed Geometry Nodes graph.
"""
import math
import random

from scene3d_geometry import count, positive
from scene3d_graph import require
from scene3d_terrain import Heightfield, scatter

MAX_INSTANCES = 10000
MAX_ATTEMPTS = 200000
SLOPE_TOLERANCE_DEGREES = 1e-9


def _range(value, name, low=None, high=None, strictly_positive=False):
    require(isinstance(value, (tuple, list)) and len(value) == 2,
            name + ' must be a pair.')
    for number in value:
        try:
            valid = type(number) in (int, float) and math.isfinite(number)
        except OverflowError:
            valid = False
        require(valid, name + ' must contain finite numbers.')
    a, b = value
    require(a <= b and math.isfinite(float(b) - float(a)) and (low is None or a >= low) and (high is None or b <= high)
            and (not strictly_positive or a > 0), name + ' has invalid bounds.')
    return float(a), float(b)


def _blender(vector):
    return [vector[0], -vector[2], vector[1]]


def poisson_scatter(terrain, *, total=1, spacing=1, seed=0, max_instances=10000,
                    max_attempts=10000, slope_range=(0, 90),
                    altitude_range=(-10000, 10000), scale_range=(1, 1),
                    spin_range=(0, 0)):
    """Return exactly total placements, or raise on exhaustion or invalid input.

    Mask boundaries are inclusive. Both slope limits allow 1e-9 degrees for
    rounding when converting normals to angles. Spacing is horizontal in the
    canonical X/Z plane. Each attempt obtains one candidate from the existing
    Scene3D scatter sampler; a spatial grid enforces spacing across attempts.
    Candidate attempts and the output budget have independent hard limits.
    Output records contain canonical position/normal, Blender position/normal,
    uniform scale and spin in radians. No terrain or global RNG is modified.
    """
    require(isinstance(terrain, Heightfield), 'Expected a Scene3D heightfield.')
    count(max_instances, 'max_instances', 0, MAX_INSTANCES)
    count(total, 'placement count', 0, max_instances)
    count(max_attempts, 'max_attempts', 1, MAX_ATTEMPTS)
    spacing = positive(spacing, 'spacing')
    require(spacing >= 1e-9, 'spacing must be at least 1e-9.')
    require(type(seed) is int and 0 <= seed < 2**32, 'Invalid placement seed.')
    slope_min, slope_max = _range(slope_range, 'slope range', 0, 90)
    slope_min -= SLOPE_TOLERANCE_DEGREES
    slope_max += SLOPE_TOLERANCE_DEGREES
    altitude_min, altitude_max = _range(altitude_range, 'altitude range')
    scale_min, scale_max = _range(scale_range, 'scale range', strictly_positive=True)
    spin_min, spin_max = _range(spin_range, 'spin range')
    candidates = random.Random(seed)
    transforms = random.Random(seed ^ 0x9e3779b9)
    grid = {}
    placements = []
    for _ in range(max_attempts if total else 0):
        # A one-point scatter cannot fail due to spacing or slope rejection.
        point = scatter(terrain, 1, spacing=spacing, seed=candidates.getrandbits(32),
                        max_slope=90, retries=1)[0]
        x, _, z = point
        sample = terrain.sample(x, z)
        if not (slope_min <= sample['slope'] <= slope_max and
                altitude_min <= sample['height'] <= altitude_max):
            continue
        key = (math.floor(x / spacing), math.floor(z / spacing))
        if any((x - p[0])**2 + (z - p[2])**2 < spacing**2
               for dx in (-1, 0, 1) for dz in (-1, 0, 1)
               for p in grid.get((key[0] + dx, key[1] + dz), ())):
            continue
        point = [x, sample['height'], z]
        normal = sample['normal']
        placements.append(dict(position=point, normal=normal,
                               blender_position=_blender(point), blender_normal=_blender(normal),
                               scale=transforms.uniform(scale_min, scale_max),
                               spin=transforms.uniform(spin_min, spin_max)))
        grid.setdefault(key, []).append(point)
        if len(placements) == total:
            break
    require(len(placements) == total,
            f'Impossible placement: found {len(placements)} of {total} within {max_attempts} attempts.',
            'SCENE3D_LAYOUT')
    return placements
