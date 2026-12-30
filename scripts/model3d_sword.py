"""Deterministic editable sword assembly built from native Model3D geometry.

Example::

    from model3d_sword import build_sword
    from rig_gltf import export_geometry

    sword = build_sword(blade_length=0.9, blade_width=0.07,
                        grip_length=0.14, guard_span=0.20)
    export_geometry(sword, "sword.glb")

All dimensions are meters in the canonical right-handed, +Y-up Model3D space.
"""
from __future__ import annotations
import math
import numbers
import numpy as np
from model3d_primitives import editable_mesh, primitive
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_models import Geometry, validate_geometry

_PARTS = ('blade', 'guard', 'grip', 'pommel')


def _positive(value, label):
    require(isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)) and float(value) > 0,
            'MODEL3D_PARAMETER', f'{label} must be a finite positive number in meters.')
    return float(value)


def _outward(mesh):
    p, t = mesh.positions, mesh.triangles
    signed = float(np.einsum('ij,ij->i', p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6.)
    require(math.isfinite(signed) and abs(signed) > 1e-15,
            'MODEL3D_TOPOLOGY', 'Sword part has collapsed volume.')
    if signed < 0:
        mesh.triangles = np.ascontiguousarray(mesh.triangles[:, ::-1])
        if 'NORMAL' in mesh.attributes:
            mesh.attributes['NORMAL'] = np.ascontiguousarray(-mesh.attributes['NORMAL'])
    return mesh


def _blade(length, width, thickness, limits):
    # Two triangular broad faces and four edge faces taper to a real tip vertex.
    half_w, half_t = width / 2., thickness / 2.
    shoulder_y, shoulder_w = .78 * length, .58 * width / 2.
    points = [[-half_w, 0., -half_t], [half_w, 0., -half_t],
              [shoulder_w, shoulder_y, -half_t], [-shoulder_w, shoulder_y, -half_t],
              [0., length, 0.], [-half_w, 0., half_t], [half_w, 0., half_t],
              [shoulder_w, shoulder_y, half_t], [-shoulder_w, shoulder_y, half_t]]
    faces = [[0, 1, 2, 3], [5, 8, 7, 6], [3, 2, 4], [8, 7, 4],
             [3, 8, 4], [2, 7, 4],
             [0, 3, 8, 5], [1, 6, 7, 2], [0, 5, 6, 1]]
    return _outward(editable_mesh(points, faces, name='blade', mesh_id='blade',
                                  normal_mode='smooth', limits=limits).mesh)


def build_sword(blade_length=1.0, blade_width=0.08, blade_thickness=0.012,
                grip_length=0.16, guard_span=0.22, materials=None, limits=None):
    """Build a named four-part sword with dimension-derived touching interfaces.

    Blade length runs from the guard center plane (y=0) to the point. Grip
    length runs from the guard underside to the pommel top. ``materials`` may
    map any of blade, guard, grip or pommel to a glTF PBR material dictionary.
    """
    blade_length = _positive(blade_length, 'blade_length')
    blade_width = _positive(blade_width, 'blade_width')
    blade_thickness = _positive(blade_thickness, 'blade_thickness')
    grip_length = _positive(grip_length, 'grip_length')
    guard_span = _positive(guard_span, 'guard_span')
    require(blade_width < guard_span,
            'MODEL3D_PARAMETER', 'Guard span must leave guard beyond the blade.')
    require(grip_length > 2.5 * blade_thickness,
            'MODEL3D_PARAMETER', 'Grip is too short to retain distinct interfaces.')
    effective_limits = dict(DEFAULT_LIMITS) if limits is None else limits
    require(isinstance(effective_limits, dict), 'MODEL3D_PARAMETER', 'limits must be a mapping.')

    guard_depth = max(1.5 * blade_thickness, .28 * blade_width)
    guard_height = max(1.5 * blade_thickness, .22 * blade_width)
    grip_radius = min(.24 * blade_width, .38 * guard_height)
    pommel_radius = min(.34 * blade_width, 1.2 * grip_radius)
    require(grip_length > 2. * pommel_radius,
            'MODEL3D_PARAMETER', 'Grip is too short for a distinct pommel.')

    blade = _blade(blade_length, blade_width, blade_thickness, effective_limits)
    guard = primitive('box', {'width': guard_span, 'height': guard_height,
                              'depth': guard_depth}, name='guard', mesh_id='guard',
                      normal_mode='smooth', limits=effective_limits).mesh
    guard.positions = np.array(guard.positions, copy=True)
    guard.positions[:, 1] -= guard_height / 2.
    grip = primitive('cylinder', {'radius': grip_radius, 'height': grip_length,
                                  'segments': 24}, name='grip', mesh_id='grip',
                     normal_mode='smooth', limits=effective_limits).mesh
    grip.positions = np.array(grip.positions, copy=True)
    grip.positions[:, 1] -= guard_height + grip_length / 2.
    pommel = primitive('cylinder', {'radius': pommel_radius, 'height': 2. * pommel_radius,
                                    'segments': 16},
                       name='pommel', mesh_id='pommel', normal_mode='smooth',
                       limits=effective_limits).mesh
    pommel.positions = np.array(pommel.positions, copy=True)
    pommel.positions[:, 1] -= guard_height + grip_length + pommel_radius
    meshes = [blade, guard, grip, pommel]

    defaults = [
        dict(name='blade-steel', pbrMetallicRoughness=dict(baseColorFactor=[.72, .76, .80, 1.], metallicFactor=.85, roughnessFactor=.24)),
        dict(name='guard-steel', pbrMetallicRoughness=dict(baseColorFactor=[.48, .50, .54, 1.], metallicFactor=.78, roughnessFactor=.30)),
        dict(name='grip-leather', pbrMetallicRoughness=dict(baseColorFactor=[.20, .075, .035, 1.], metallicFactor=0., roughnessFactor=.82)),
        dict(name='pommel-brass', pbrMetallicRoughness=dict(baseColorFactor=[.68, .42, .12, 1.], metallicFactor=.72, roughnessFactor=.32)),
    ]
    overrides = {} if materials is None else materials
    require(isinstance(overrides, dict) and not set(overrides) - set(_PARTS),
            'MODEL3D_PARAMETER', 'materials must map sword part names to material records.')
    slots = []
    for part, default in zip(_PARTS, defaults):
        material = overrides.get(part, default)
        require(isinstance(material, dict), 'MODEL3D_PARAMETER', f'{part} material must be a mapping.')
        slots.append(material)
    for slot, mesh in enumerate(meshes):
        mesh.material = slot
    geometry = Geometry(meshes, slots)
    validate_geometry(geometry, effective_limits)
    return geometry
