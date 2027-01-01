"""Offline MJCF body tree writer, with no simulator or file import.

Inputs use canonical right-handed Y-up meters and XYZW rotations. A link's
translation and rotation are relative to its parent; the joint position, axis
and center of mass are in that link's local frame. Principal inertia moments
are aligned with the canonical local axes, in kg m^2. Joint limits are radians
for hinges and meters for slides. The root is a body relative to worldbody.
MJCF uses Z-up local frames, normalized WXYZ quaternions and radians.
"""
from dataclasses import dataclass, field
from fractions import Fraction
import math
import xml.etree.ElementTree as ET

import numpy as np
from rig_math import BLENDER_FROM_CANONICAL, matrix_quaternion, qmatrix

MAX_LINKS = 1024
MAX_DEPTH = 128
_MJ_MINVAL = 1e-15
_BASIS = BLENDER_FROM_CANONICAL[:3, :3]


@dataclass
class Joint:
    name: str
    kind: str
    axis: tuple
    position: tuple
    limits: tuple


@dataclass
class Link:
    name: str
    translation: tuple
    rotation: tuple
    mass: float
    inertia: tuple
    center: tuple = (0, 0, 0)
    joint: Joint | None = None
    children: list = field(default_factory=list)


def _values(value, size, label):
    if not isinstance(value, (tuple, list)) or len(value) != size:
        raise ValueError(f'{label} must have {size} numbers')
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f'{label} must contain finite numbers')
        try:
            number = float(item)
        except OverflowError as exc:
            raise ValueError(f'{label} out of range') from exc
        if not math.isfinite(number) or abs(number) > 1e12:
            raise ValueError(f'{label} out of range')
        result.append(number)
    return np.array(result)


def _plain_string(value, error):
    if not isinstance(value, str):
        raise ValueError(error)
    # ElementTree may otherwise print an enum's label instead of its value.
    return str.__str__(value)


def _name(value):
    value = _plain_string(value, 'invalid name')
    if not value or len(value) > 128 or any(ord(c) < 32 or 0xd800 <= ord(c) <= 0xdfff or ord(c) in (0xfffe, 0xffff) for c in value):
        raise ValueError('invalid name')
    return value


def _text(values):
    return ' '.join(format(float(x), '.17g') for x in values)


def _quat(matrix):
    x, y, z, w = matrix_quaternion(matrix)
    return _text((w, x, y, z))


def write_mjcf(root: Link) -> str:
    """Return an MJCF XML string for one bounded tree; reject invalid input."""
    document = ET.Element('mujoco')
    ET.SubElement(document, 'compiler', angle='radian')
    world = ET.SubElement(document, 'worldbody')
    seen_objects, link_names, joint_names = set(), {'world'}, set()
    undersized = set()
    pending = [(root, world, 1, None)]
    while pending:
        link, parent, depth, moving_body = pending.pop()
        if not isinstance(link, Link) or depth > MAX_DEPTH or len(seen_objects) >= MAX_LINKS:
            raise ValueError('invalid or oversized link tree')
        if id(link) in seen_objects:
            raise ValueError('cycle or repeated link')
        seen_objects.add(id(link))
        name = _name(link.name)
        if name in link_names:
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
        smallest, middle, largest = sorted(map(Fraction, inertia))
        if mass <= 0 or smallest <= 0 or largest > smallest + middle:
            raise ValueError('invalid mass or principal moments')
        # MuJoCo CheckBodyMassInertia requires one qualifying body per welded
        # group. A joint starts a new group, even below another moving body.
        if link.joint is not None:
            moving_body = name
            undersized.add(moving_body)
        if moving_body is not None and mass >= _MJ_MINVAL and min(inertia) >= _MJ_MINVAL:
            undersized.discard(moving_body)
        center = _values(link.center, 3, 'center')
        body = ET.SubElement(parent, 'body', name=name, pos=_text(_BASIS @ translation),
                             quat=_quat(_BASIS @ qmatrix(rotation) @ _BASIS.T))
        ET.SubElement(body, 'inertial', pos=_text(_BASIS @ center), quat=_quat(_BASIS),
                      mass=_text([mass]), diaginertia=_text(inertia))
        if link.joint is not None:
            joint = link.joint
            if not isinstance(joint, Joint):
                raise ValueError('invalid joint')
            name = _name(joint.name)
            if name in joint_names:
                raise ValueError('duplicate joint name')
            joint_names.add(name)
            kind = _plain_string(joint.kind, 'unsupported joint type')
            if kind not in ('hinge', 'slide'):
                raise ValueError('unsupported joint type')
            axis = _values(joint.axis, 3, 'axis')
            length = math.hypot(*axis)
            if length < 1e-10:
                raise ValueError('zero joint axis')
            position = _values(joint.position, 3, 'joint position')
            limits = _values(joint.limits, 2, 'limits')
            if limits[0] >= limits[1]:
                raise ValueError('joint limits must be ordered')
            ET.SubElement(body, 'joint', name=name, type=kind, pos=_text(_BASIS @ position),
                          axis=_text(_BASIS @ (axis / length)), limited='true', range=_text(limits))
        if not isinstance(link.children, (tuple, list)) or len(link.children) > MAX_LINKS:
            raise ValueError('invalid children')
        pending.extend((child, body, depth + 1, moving_body) for child in reversed(link.children))
    if undersized:
        raise ValueError(f"moving body {min(undersized)!r} lacks mass or inertia meeting mjMINVAL")
    return ET.tostring(document, encoding='unicode')


def read_mjcf(source) -> Link:
    """Read the bounded MJCF subset emitted by :func:`write_mjcf`."""
    from defusedxml import ElementTree as SafeET

    if isinstance(source, str):
        try:
            data = source.encode('utf-8')
        except UnicodeEncodeError as exc:
            raise ValueError('invalid MJCF text') from exc
    elif isinstance(source, bytes):
        data = source
    else:
        raise ValueError('MJCF must be XML text or bytes')
    if len(data) > 1024 * 1024:
        raise ValueError('MJCF document too large')
    try:
        xml = SafeET.fromstring(data)
    except Exception as exc:
        raise ValueError('invalid or unsafe MJCF XML') from exc

    def exact(node, tag, attrs, child_tags):
        if node.tag != tag or set(node.attrib) != set(attrs) or [c.tag for c in node] != child_tags:
            raise ValueError(f'unsupported MJCF {tag} feature')

    exact(xml, 'mujoco', (), ['compiler', 'worldbody'])
    compiler, world = list(xml)
    exact(compiler, 'compiler', ('angle',), [])
    if compiler.get('angle') != 'radian':
        raise ValueError('unsupported MJCF angle unit')
    if world.tag != 'worldbody' or world.attrib or len(world) != 1:
        raise ValueError('MJCF must have one root body')

    def numbers(value, size, label):
        if value is None:
            raise ValueError(f'missing {label}')
        try:
            result = tuple(float(n) for n in value.split())
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'invalid {label}') from exc
        if len(result) != size or any(not math.isfinite(n) or abs(n) > 1e12 for n in result):
            raise ValueError(f'invalid {label}')
        return result

    links, joints = set(), set()
    count = 0

    def parse_body(body, depth):
        nonlocal count
        count += 1
        if count > MAX_LINKS or depth > MAX_DEPTH:
            raise ValueError('invalid or oversized link tree')
        if body.tag != 'body' or set(body.attrib) != {'name', 'pos', 'quat'}:
            raise ValueError('unsupported MJCF body feature')
        name = _name(body.get('name'))
        if name == 'world' or name in links:
            raise ValueError('duplicate link name')
        links.add(name)
        children = list(body)
        inertials = [n for n in children if n.tag == 'inertial']
        joint_nodes = [n for n in children if n.tag == 'joint']
        bodies = [n for n in children if n.tag == 'body']
        if (len(inertials) != 1 or len(joint_nodes) > 1 or
                len(children) != len(inertials) + len(joint_nodes) + len(bodies) or
                [n.tag for n in children] != ['inertial'] + (['joint'] if joint_nodes else []) + ['body'] * len(bodies)):
            raise ValueError('unsupported MJCF body feature')
        inertial = inertials[0]
        exact(inertial, 'inertial', ('pos', 'quat', 'mass', 'diaginertia'), [])
        pos = numbers(body.get('pos'), 3, 'body position')
        quat = numbers(body.get('quat'), 4, 'body quaternion')
        qlength = math.hypot(*quat)
        if qlength < 1e-10 or abs(qlength - 1) > 1e-6:
            raise ValueError('invalid body quaternion')
        qwxyz = np.array(quat) / qlength
        rotation_matrix = _BASIS.T @ qmatrix((qwxyz[1], qwxyz[2], qwxyz[3], qwxyz[0])) @ _BASIS
        rotation = matrix_quaternion(rotation_matrix)
        translation = _BASIS.T @ np.array(pos)
        center = _BASIS.T @ np.array(numbers(inertial.get('pos'), 3, 'inertial position'))
        iquat = numbers(inertial.get('quat'), 4, 'inertial quaternion')
        ilength = math.hypot(*iquat)
        if ilength < 1e-10 or abs(abs(np.dot(np.array(iquat) / ilength, np.array(_quat(_BASIS).split(), dtype=float))) - 1) > 1e-7:
            raise ValueError('unsupported inertial orientation')
        mass = numbers(inertial.get('mass'), 1, 'mass')[0]
        inertia = numbers(inertial.get('diaginertia'), 3, 'inertia')
        joint = None
        if joint_nodes:
            node = joint_nodes[0]
            exact(node, 'joint', ('name', 'type', 'pos', 'axis', 'limited', 'range'), [])
            jname = _name(node.get('name'))
            if jname in joints:
                raise ValueError('duplicate joint name')
            joints.add(jname)
            kind = node.get('type')
            if kind not in ('hinge', 'slide') or node.get('limited') != 'true':
                raise ValueError('unsupported MJCF joint feature')
            axis = _BASIS.T @ np.array(numbers(node.get('axis'), 3, 'joint axis'))
            position = _BASIS.T @ np.array(numbers(node.get('pos'), 3, 'joint position'))
            limits = numbers(node.get('range'), 2, 'joint range')
            joint = Joint(jname, kind, tuple(axis), tuple(position), limits)
        descendants = [parse_body(node, depth + 1) for node in bodies]
        return Link(name, tuple(translation), tuple(rotation), mass, inertia, tuple(center), joint, descendants)

    result = parse_body(list(world)[0], 1)
    # Apply all structural, joint, inertia and moving-body checks from the writer.
    write_mjcf(result)
    return result
