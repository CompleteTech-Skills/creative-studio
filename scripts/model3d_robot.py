"""Strict bounded descriptions for deterministic, editable rigid robot assemblies.

Dimensions are meters in the shared right-handed, Y-up model space. A description
uses only ``kind='robot'``, the dimension names torso, head, upper_arm, forearm,
thigh, lower_leg and foot, optional named RGBA materials, per-part material
assignments, and an optional ``pose.left_elbow`` angle. Each dimension is a
width, height, depth triple in [0.02, 2] meters. The small dictionary vocabulary
is intentional: this module does not interpret prose.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from pathlib import Path

import numpy as np

from model3d_primitives import primitive
from rig_errors import require
from rig_contracts import DEFAULT_LIMITS
from rig_models import Geometry


_DEFAULTS = {
    'torso': (0.30, 0.42, 0.18), 'head': (0.20, 0.20, 0.18),
    'upper_arm': (0.09, 0.22, 0.09), 'forearm': (0.08, 0.20, 0.08),
    'thigh': (0.13, 0.25, 0.13), 'lower_leg': (0.11, 0.24, 0.11),
    'foot': (0.12, 0.07, 0.20),
}
_PART_TYPES = tuple(_DEFAULTS)
_DEFAULT_MATERIAL = 'body'


@dataclass(frozen=True)
class Part:
    name: str
    parent: str | None
    pivot: tuple[float, float, float]
    attachment: dict | None
    position: tuple[float, float, float]
    material: str


@dataclass(frozen=True)
class RobotAssembly:
    seed: int
    parts: dict[str, Part]
    geometry: Geometry

    def export_glb(self, destination):
        """Export a verified GLB into a new directory via the shared interchange owner."""
        from model3d_interchange import export_mesh
        return export_mesh(self.geometry, Path(destination), format='glb')


def _fail(condition, code, message):
    require(condition, code, message)


def _vec(value, label):
    _fail(isinstance(value, (list, tuple)) and len(value) == 3,
          'MODEL3D_ROBOT_DESCRIPTION', f'{label} must contain width, height and depth.')
    result = []
    for item in value:
        _fail(isinstance(item, numbers.Real) and not isinstance(item, (bool, np.bool_))
              and math.isfinite(float(item)) and 0.02 <= float(item) <= 2.0,
              'MODEL3D_ROBOT_DIMENSION', f'{label} dimensions must be finite meters in [0.02, 2].')
        result.append(float(item))
    return tuple(result)


def _description(description, seed):
    _fail(isinstance(description, dict) and set(description) <= {'kind', 'dimensions', 'materials', 'part_materials', 'pose'}
          and description.get('kind') == 'robot', 'MODEL3D_ROBOT_DESCRIPTION',
          'Expected a robot description with only documented fields.')
    _fail(type(seed) is int and 0 <= seed <= 2**31-1, 'MODEL3D_ROBOT_SEED', 'Seed must be a nonnegative 31-bit integer.')
    dimensions = dict(_DEFAULTS)
    supplied = description.get('dimensions', {})
    _fail(isinstance(supplied, dict) and set(supplied) <= set(_PART_TYPES),
          'MODEL3D_ROBOT_DESCRIPTION', 'Unknown robot dimension name.')
    for key, value in supplied.items():
        dimensions[key] = _vec(value, key)
    torso = dimensions['torso']
    # Reject implausible proportions before allocating any primitive arrays.
    _fail(dimensions['head'][1] <= torso[1] and dimensions['head'][0] <= torso[0]*1.5,
          'MODEL3D_ROBOT_PROPORTION', 'Head dimensions exceed torso proportions.')
    _fail(all(dimensions[key][1] <= torso[1]*1.5 for key in ('upper_arm','forearm','thigh','lower_leg')),
          'MODEL3D_ROBOT_PROPORTION', 'A limb segment exceeds the torso proportion limit.')
    _fail(dimensions['foot'][1] <= torso[1]*0.5 and dimensions['foot'][2] <= torso[2]*2,
          'MODEL3D_ROBOT_PROPORTION', 'Foot dimensions exceed torso proportions.')
    materials = description.get('materials', {_DEFAULT_MATERIAL: (0.55, 0.62, 0.70, 1.0)})
    _fail(isinstance(materials, dict) and 1 <= len(materials) <= 16,
          'MODEL3D_ROBOT_MATERIAL', 'Supply one to sixteen named materials.')
    parsed_materials = {}
    for name, color in materials.items():
        _fail(isinstance(name, str) and 1 <= len(name) <= 64 and name.replace('_','').isalnum(),
              'MODEL3D_ROBOT_MATERIAL', 'Material names must be short identifiers.')
        _fail(isinstance(color, (list, tuple)) and len(color) == 4 and all(
            isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v)) and 0 <= float(v) <= 1
            for v in color), 'MODEL3D_ROBOT_MATERIAL', 'Material colors must be RGBA values in [0, 1].')
        parsed_materials[name] = tuple(float(v) for v in color)
    part_materials = description.get('part_materials', {})
    _fail(isinstance(part_materials, dict) and set(part_materials) <= set(_PART_TYPES),
          'MODEL3D_ROBOT_MATERIAL', 'Unknown part material assignment.')
    _fail(all(value in parsed_materials for value in part_materials.values()),
          'MODEL3D_ROBOT_MATERIAL', 'Part material assignment names a missing material.')
    pose = description.get('pose', {})
    _fail(isinstance(pose, dict) and set(pose) <= {'left_elbow'},
          'MODEL3D_ROBOT_POSE', 'Only the left_elbow pose is supported.')
    elbow = pose.get('left_elbow', 0)
    _fail(isinstance(elbow, numbers.Real) and not isinstance(elbow, (bool, np.bool_)) and math.isfinite(float(elbow)) and -120 <= elbow <= 120,
          'MODEL3D_ROBOT_POSE', 'left_elbow must be an angle in [-120, 120] degrees.')
    return dimensions, parsed_materials, part_materials, float(elbow)


def build_robot(description, *, seed=0, limits=None):
    """Build torso, head and paired rigid segmented limbs from a strict mapping."""
    dimensions, material_colors, material_for, elbow = _description(description, seed)
    _fail(limits is None or isinstance(limits, dict) and not set(limits)-set(DEFAULT_LIMITS),
          'MODEL3D_ROBOT_LIMIT', 'Limits must be a mapping of recognized geometry limits.')
    effective_limits = dict(DEFAULT_LIMITS)
    if limits is not None:
        for key, value in limits.items():
            _fail(type(value) is int and 0 < value <= 2**53,
                  'MODEL3D_ROBOT_LIMIT', 'Geometry limits must be positive whole numbers.')
            effective_limits[key] = value
    # Every part is a box: validate the complete assembly budget before the first
    # primitive allocates its position and index arrays.
    part_count = 11
    _fail(part_count * 8 <= effective_limits['vertices'], 'RIG_LIMIT_VERTICES',
          'Robot assembly exceeds the vertex budget.')
    _fail(part_count * 12 <= effective_limits['triangles'], 'RIG_LIMIT_TRIANGLES',
          'Robot assembly exceeds the triangle budget.')
    _fail(part_count * (8*24 + 24*16 + 24*48 + 12*32) * 8 <= effective_limits['memory_bytes'],
          'RIG_LIMIT_MEMORY', 'Robot assembly working memory exceeds the budget.')
    tw, th, td = dimensions['torso']
    y_torso = 1.0
    positions = {
        'torso': (0., y_torso, 0.),
        'head': (0., y_torso + th/2 + dimensions['head'][1]/2, 0.),
    }
    parents = {'torso': None, 'head': 'torso'}
    pivots = {'torso': (0., 0., 0.), 'head': (0., -dimensions['head'][1]/2, 0.)}
    for side, sign in (('left', -1.), ('right', 1.)):
        uw, uh, _ = dimensions['upper_arm']; fw, fh, _ = dimensions['forearm']
        shoulder = (sign*(tw/2+uw/2), y_torso+th/2-uh/2, 0.)
        elbow_point = (shoulder[0], shoulder[1]-uh/2, 0.)
        positions[f'{side}_upper_arm'] = shoulder
        parents[f'{side}_upper_arm'] = 'torso'
        pivots[f'{side}_upper_arm'] = (0., uh/2, 0.)
        radians = math.radians(elbow if side == 'left' else 0.)
        center = np.asarray(elbow_point) + np.array([math.sin(radians)*fh/2, -math.cos(radians)*fh/2, 0.])
        positions[f'{side}_forearm'] = tuple(float(v) for v in center)
        parents[f'{side}_forearm'] = f'{side}_upper_arm'
        pivots[f'{side}_forearm'] = (0., fh/2, 0.)
        thigh_h = dimensions['thigh'][1]; leg_h = dimensions['lower_leg'][1]
        hip_y = y_torso-th/2
        positions[f'{side}_thigh'] = (sign*tw*0.22, hip_y-thigh_h/2, 0.)
        parents[f'{side}_thigh'] = 'torso'; pivots[f'{side}_thigh'] = (0., thigh_h/2, 0.)
        leg_y = positions[f'{side}_thigh'][1]-thigh_h/2-leg_h/2
        positions[f'{side}_lower_leg'] = (sign*tw*0.22, leg_y, 0.)
        parents[f'{side}_lower_leg'] = f'{side}_thigh'; pivots[f'{side}_lower_leg'] = (0., leg_h/2, 0.)
        fw_, fh_, fd_ = dimensions['foot']
        positions[f'{side}_foot'] = (sign*tw*0.22, leg_y-leg_h/2-fh_/2, fd_/4)
        parents[f'{side}_foot'] = f'{side}_lower_leg'; pivots[f'{side}_foot'] = (0., fh_/2, -fd_/4)
    part_dimensions = {'torso': dimensions['torso'], 'head': dimensions['head']}
    for side in ('left', 'right'):
        for kind in ('upper_arm','forearm','thigh','lower_leg','foot'):
            part_dimensions[f'{side}_{kind}'] = dimensions[kind]
    parts = {}
    meshes = []
    material_names = list(material_colors)
    materials = [dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=list(color), metallicFactor=0., roughnessFactor=.65))
                 for name, color in material_colors.items()]
    for name, size in part_dimensions.items():
        parent = parents[name]
        # Parent and child use the same canonical anchor; translations place both
        # anchors at the shared assembly point.
        anchor = tuple(positions[name][i] + pivots[name][i] for i in range(3))
        attachment = None if parent is None else {'parent': anchor, 'child': anchor}
        material_name = material_for.get(name.removeprefix('left_').removeprefix('right_'), material_names[0])
        parts[name] = Part(name, parent, pivots[name], attachment, positions[name], material_name)
        editable = primitive('box', dict(width=size[0], height=size[1], depth=size[2]), name=name, mesh_id=name, limits=effective_limits)
        mesh = editable.mesh
        mesh.material = material_names.index(material_name)
        angle = math.radians(elbow) if name == 'left_forearm' else 0.
        rotation = np.array([[math.cos(angle), math.sin(angle), 0.], [-math.sin(angle), math.cos(angle), 0.], [0.,0.,1.]])
        mesh.positions = mesh.positions @ rotation.T + np.asarray(positions[name])
        meshes.append(mesh)
    return RobotAssembly(seed, parts, Geometry(meshes, materials))
