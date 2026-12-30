"""Deterministic SDFormat 1.9 writer for validated robotics link trees.

Inputs use right-handed canonical Y-up meters and XYZW rotations. Joint
position and axis, and center of mass, are expressed in the owning link frame.
Output uses SDFormat model/link frames in Z-up meters and radians. This
Supported output is link and joint kinematics plus mass and principal inertia.
Collision and visual geometry (meshes and primitive shapes), sensors, and
actuator definitions (transmissions, controls, and dynamics) are outside this
subset. No simulation is run.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
from robotics_mjcf_sdf import (Joint, Link, MAX_DEPTH, MAX_LINKS, _BASIS, _name,
                               _plain_string, _text, _values, write_mjcf)
from rig_math import matrix_quaternion, qmatrix


def _rpy(matrix):
    """Convert a proper rotation matrix to SDFormat roll, pitch, yaw."""
    x, y, z, w = matrix_quaternion(matrix)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1 - 1e-12:
        return (2 * math.atan2(x, w), math.copysign(math.pi / 2, sinp), 0.)
    return (math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
            math.asin(sinp), math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))


def _pose(position, rotation):
    return _text(position) + ' ' + _text(rotation)


def write_sdf(root: Link) -> str:
    """Return a deterministic SDFormat 1.9 model XML string for one tree."""
    # Keep the established tree, joint, mass, and inertia contract authoritative.
    write_mjcf(root)
    sdf = ET.Element('sdf', version='1.9')
    model = ET.SubElement(sdf, 'model', name='robot')
    seen, link_names, joint_names, records = set(), set(), set(), []
    pending = [(root, None, 1)]
    while pending:
        link, parent_name, depth = pending.pop()
        if not isinstance(link, Link) or depth > MAX_DEPTH or len(seen) >= MAX_LINKS:
            raise ValueError('invalid or oversized link tree')
        if id(link) in seen:
            raise ValueError('cycle or repeated link')
        seen.add(id(link))
        name = _name(link.name)
        if name == 'world' or name in link_names:
            raise ValueError('duplicate link name')
        link_names.add(name)
        translation = _values(link.translation, 3, 'translation')
        rotation = _values(link.rotation, 4, 'rotation')
        length = math.hypot(*rotation)
        if length < 1e-10:
            raise ValueError('zero rotation')
        rotation /= length
        mass = _values([link.mass], 1, 'mass')[0]
        inertia = _values(link.inertia, 3, 'inertia')
        smallest, middle, largest = sorted(inertia)
        if mass <= 0 or smallest <= 0 or largest > smallest + middle:
            raise ValueError('invalid mass or principal moments')
        center = _values(link.center, 3, 'center')
        joint = link.joint
        if joint is not None:
            if not isinstance(joint, Joint):
                raise ValueError('invalid joint')
            jname = _name(joint.name)
            if jname in joint_names:
                raise ValueError('duplicate joint name')
            joint_names.add(jname)
            kind = _plain_string(joint.kind, 'unsupported joint type')
            if kind not in ('hinge', 'slide'):
                raise ValueError('unsupported joint type')
            axis = _values(joint.axis, 3, 'axis')
            axis_length = math.hypot(*axis)
            if axis_length < 1e-10:
                raise ValueError('zero joint axis')
            position = _values(joint.position, 3, 'joint position')
            limits = _values(joint.limits, 2, 'limits')
            if limits[0] >= limits[1]:
                raise ValueError('joint limits must be ordered')
        else:
            jname, kind, axis, position, limits = None, 'fixed', np.array([0., 0., 1.]), np.zeros(3), None
        records.append((name, parent_name, translation, rotation, mass, inertia, center,
                        jname, kind, axis, position, limits))
        if not isinstance(link.children, (tuple, list)) or len(link.children) > MAX_LINKS:
            raise ValueError('invalid children')
        pending.extend((child, name, depth + 1) for child in reversed(link.children))
    if link_names.intersection(joint_names):
        raise ValueError('duplicate joint name')
    for name, parent_name, translation, rotation, mass, inertia, center, *_ in records:
        frame = '__model__' if parent_name is None else parent_name
        transform = _BASIS @ qmatrix(rotation) @ _BASIS.T
        node = ET.SubElement(model, 'link', name=name)
        ET.SubElement(node, 'pose', relative_to=frame).text = _pose(_BASIS @ translation, _rpy(transform))
        inertial = ET.SubElement(node, 'inertial')
        ET.SubElement(inertial, 'pose', relative_to=name).text = _pose(_BASIS @ center, (0, 0, 0))
        ET.SubElement(inertial, 'mass').text = _text([mass])
        tensor = ET.SubElement(inertial, 'inertia')
        # The Y-up to Z-up basis swaps the canonical y and z principal axes.
        for key, value in zip(('ixx', 'iyy', 'izz'), (inertia[0], inertia[2], inertia[1])):
            ET.SubElement(tensor, key).text = _text([value])
        for key in ('ixy', 'ixz', 'iyz'):
            ET.SubElement(tensor, key).text = '0'
    for name, parent_name, _, _, _, _, _, jname, kind, axis, position, limits in records:
        # The model root is rigidly attached to world by its model pose.
        if parent_name is None:
            continue
        if jname is None:
            jname = name + '__fixed'
            if jname in joint_names or jname in link_names:
                raise ValueError('duplicate joint name')
            joint_names.add(jname)
        sdf_kind = {'hinge': 'revolute', 'slide': 'prismatic', 'fixed': 'fixed'}[kind]
        joint_node = ET.SubElement(model, 'joint', name=jname, type=sdf_kind)
        ET.SubElement(joint_node, 'parent').text = parent_name
        ET.SubElement(joint_node, 'child').text = name
        ET.SubElement(joint_node, 'pose', relative_to=name).text = _pose(_BASIS @ position, (0, 0, 0))
        if limits is not None:
            axis_node = ET.SubElement(joint_node, 'axis')
            ET.SubElement(axis_node, 'xyz', expressed_in=name).text = _text(_BASIS @ (axis / math.hypot(*axis)))
            limit = ET.SubElement(axis_node, 'limit')
            ET.SubElement(limit, 'lower').text = _text([limits[0]])
            ET.SubElement(limit, 'upper').text = _text([limits[1]])
    return ET.tostring(sdf, encoding='unicode', short_empty_elements=True)
