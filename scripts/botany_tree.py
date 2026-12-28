"""Bounded seeded branching skeletons in metres (+Y up, +Z forward).

``grow_tree`` expands one bud at a time in breadth-first order. A segment's
frame contains right, forward and tangent unit vectors at its endpoint. The
returned immutable records have parent indices into the returned tuple. Ground
crossings and segments shorter than one micrometre are pruned. This module does
not decode requests or produce bark meshes or foliage.
"""

from collections import deque
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class Segment:
    parent: int | None
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    radius: float
    frame: tuple[tuple[float, float, float], ...]


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _unit(v):
    scale = max(abs(x) for x in v)
    if scale == 0.0:
        return None
    scaled = tuple(x / scale for x in v)
    size = math.hypot(*scaled)
    return tuple(x / size for x in scaled)


def _frame(tangent):
    reference = (0.0, 1.0, 0.0) if abs(tangent[1]) < 0.9 else (0.0, 0.0, 1.0)
    right = _unit(_cross(reference, tangent))
    forward = _cross(tangent, right)
    return (right, forward, tangent)


def grow_tree(*, seed, depth, branching, segment_budget, length, radius,
              length_scale=0.7, variation=0.2, branch_angle=0.6,
              radius_power=2.0, bias=(0.0, 1.0, 0.0), bias_strength=0.0):
    """Return a deterministic tuple of segments, including the upright root.

    Each bud produces up to ``branching`` lateral shoots until ``depth`` or
    ``segment_budget`` is reached. Equal child radii divide the parent's power
    among actually emitted children. Bias is a world-space direction blended
    into each shoot; zero bias has no effect. All lengths and radii are metres.
    Buds that reach ground or become too short are pruned rather than extended.
    """
    for name, value, lower, upper in (('depth', depth, 0, 1000000),
                                       ('branching', branching, 1, 64),
                                       ('segment_budget', segment_budget, 1, 100000)):
        if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
            raise ValueError(f'{name} out of range')
    for name, value, lower, upper in (('length', length, 1e-6, 1e6),
                                       ('radius', radius, 1e-12, 1e6),
                                       ('length_scale', length_scale, 1e-6, 1.0),
                                       ('variation', variation, 0.0, 1.0),
                                       ('branch_angle', branch_angle, 0.0, math.pi),
                                       ('radius_power', radius_power, 0.1, 100.0),
                                       ('bias_strength', bias_strength, 0.0, 1.0)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f'{name} out of range')
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError('seed must be an integer')
    if not isinstance(bias, (tuple, list)) or len(bias) != 3 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in bias):
        raise ValueError('bias must be a finite three-vector')
    bias_direction = _unit(bias)
    rng = random.Random(seed)
    root = Segment(None, (0.0, 0.0, 0.0), (0.0, float(length), 0.0),
                   float(radius), _frame((0.0, 1.0, 0.0)))
    nodes = [root]
    buds = deque([(0, 0, float(length))])
    while buds and len(nodes) < segment_budget:
        parent_index, level, parent_length = buds.popleft()
        if level >= depth:
            continue
        parent = nodes[parent_index]
        right, forward, tangent = parent.frame
        candidates = []
        phase = rng.random() * math.tau
        for child in range(min(branching, segment_budget - len(nodes))):
            azimuth = phase + math.tau * child / branching
            angle = branch_angle * (1.0 + variation * (2.0*rng.random()-1.0))
            radial = tuple(math.cos(azimuth)*right[i] + math.sin(azimuth)*forward[i] for i in range(3))
            direction = tuple(math.cos(angle)*tangent[i] + math.sin(angle)*radial[i] for i in range(3))
            if bias_direction is not None:
                direction = _unit(tuple((1.0-bias_strength)*direction[i] + bias_strength*bias_direction[i] for i in range(3))) or direction
            child_length = parent_length * length_scale * (1.0 + variation*(2.0*rng.random()-1.0))
            if child_length < 1e-6:
                continue
            end = tuple(parent.end[i] + direction[i]*child_length for i in range(3))
            if end[1] <= 0.0 or end == parent.end:
                continue
            candidates.append((end, direction, child_length))
        if not candidates:
            continue
        child_radius = parent.radius * len(candidates)**(-1.0/radius_power)
        if child_radius == 0.0:
            continue
        for end, direction, child_length in candidates:
            index = len(nodes)
            nodes.append(Segment(parent_index, parent.end, end, child_radius, _frame(direction)))
            buds.append((index, level+1, child_length))
    return tuple(nodes)
