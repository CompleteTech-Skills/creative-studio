"""Proportional editable quadruped assembly in canonical Model3D coordinates.

Coordinates are right handed, +Y up, +Z forward, and measured in meters.
The body is centered at the origin; legs end on Y=0. Dimensions must be finite
positive values from 0.05 to 20 meters. The head diameter must fit within the
body height and length envelopes (at most 0.9 of either). Coat and accent colors
are linear glTF RGBA factors in [0, 1]. This creates unrigged geometry only.
"""
from __future__ import annotations

import math
import numbers
import numpy as np

from model3d_geometry import sphere
from rig_geometry import vertex_normals
from rig_models import Geometry, Mesh, validate_geometry


_PARTS = (
    ('torso', 'coat'), ('head', 'coat'), ('left_ear', 'accent'),
    ('right_ear', 'accent'), ('snout', 'accent'), ('tail', 'coat'),
    ('front_left_leg', 'coat'), ('front_right_leg', 'coat'),
    ('rear_left_leg', 'coat'), ('rear_right_leg', 'coat'),
)


def _dimension(name, value):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or not .05 <= value <= 20):
        raise ValueError(f'{name} must be finite and in [0.05, 20] meters.')
    return float(value)


def _color(name, value):
    if (not isinstance(value, (tuple, list)) or len(value) != 4
            or any(isinstance(x, bool) or not isinstance(x, numbers.Real)
                   or not math.isfinite(x) or not 0 <= x <= 1 for x in value)):
        raise ValueError(f'{name} must be four finite RGBA values in [0, 1].')
    return [float(x) for x in value]


def build_animal(*, body_length=1.2, body_width=.5, body_height=.55,
                 leg_length=.42, head_size=.34, coat_color=(.3, .5, .2, 1),
                 accent_color=(.9, .4, .1, 1)):
    """Create a small stylized animal with ten independently named mesh parts.

    Attachments are computed from dimensions before any mesh allocation. The
    body center is Y=leg_length+body_height/2, so each leg bottom is on ground.
    Front is +Z, and left/right are -X/+X respectively.
    """
    # Validate all input and attachment constraints before constructing meshes.
    length = _dimension('body_length', body_length)
    width = _dimension('body_width', body_width)
    height = _dimension('body_height', body_height)
    legs = _dimension('leg_length', leg_length)
    head = _dimension('head_size', head_size)
    coat = _color('coat_color', coat_color)
    accent = _color('accent_color', accent_color)
    if head > .9 * min(length, height):
        raise ValueError('head_size is too large for the body attachment envelope.')
    body_y = legs + height / 2
    head_center = (0., body_y + height * .18, length * .48)
    ear_x = head * .30
    ear_y = head_center[1] + head * .58
    if ear_y <= body_y or abs(ear_x) + head * .12 >= width:
        raise ValueError('Head or ear attachments do not fit the requested body proportions.')
    front_z, rear_z = length * .31, -length * .31
    leg_radius = min(width * .105, length * .075, legs * .20)
    if leg_radius <= 0 or front_z + leg_radius >= length/2 or rear_z - leg_radius <= -length/2:
        raise ValueError('Leg attachments do not fit the requested body proportions.')
    specs = [
        ('torso', (0., body_y, 0.), (width*.53, height*.52, length*.52), 0),
        ('head', head_center, (head*.50, head*.50, head*.50), 0),
        ('left_ear', (-ear_x, ear_y, head_center[2]), (head*.12, head*.32, head*.105), 1),
        ('right_ear', (ear_x, ear_y, head_center[2]), (head*.12, head*.32, head*.105), 1),
        ('snout', (0., head_center[1]-head*.12, head_center[2]+head*.43), (head*.25, head*.19, head*.24), 1),
        ('tail', (0., body_y+height*.28, -length*.54), (width*.10, height*.10, length*.20), 0),
    ]
    for z, prefix in ((front_z, 'front'), (rear_z, 'rear')):
        for x, side in ((-width*.34, 'left'), (width*.34, 'right')):
            specs.append((f'{prefix}_{side}_leg', (x, legs/2, z),
                          (leg_radius, legs/2, leg_radius), 0))

    materials = [
        dict(name='coat', pbrMetallicRoughness=dict(baseColorFactor=coat,
             metallicFactor=0., roughnessFactor=.65)),
        dict(name='accent', pbrMetallicRoughness=dict(baseColorFactor=accent,
             metallicFactor=0., roughnessFactor=.65)),
    ]
    meshes = []
    for name, center, radii, material in specs:
        primitive = sphere(1., segments=16, rings=8, name=name)
        positions = primitive.positions * np.asarray(radii) + np.asarray(center)
        triangles = np.array(primitive.triangles, copy=True)
        normals = vertex_normals(positions, triangles)
        meshes.append(Mesh(name, positions, triangles, material=material,
                           attributes={'NORMAL': normals}, name=name))
    result = Geometry(meshes, materials)
    validate_geometry(result)
    return result
