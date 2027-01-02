"""Export the supported CAD arm subset as deterministic URDF XML."""
import copy
import math
import re
import xml.etree.ElementTree as ET

from cad_kinematics_contracts import validate_contract
from cad_kinematics_urdf import to_urdf


def _name(value):
    result = re.sub(r'[^A-Za-z0-9_]', '_', value)
    if not result or not result[0].isalpha():
        result = 'n_' + result
    return result


def _numbers(values):
    return ' '.join(format(float(value), '.17g') for value in values)


def _finite_positive(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label} must be finite and positive') from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f'{label} must be finite and positive')
    return result


def export_urdf(assembly: dict) -> str:
    """Validate and serialize an aligned fixed/revolute CAD assembly.

    Revolute joints carry exporter extensions ``effort`` and ``velocity`` as
    positive finite numbers in URDF units. The assembly contract currently
    does not include those URDF-specific fields, so they are stripped from a
    validation copy. Joint frames have identity rest orientation; conversion
    of positions, bases, and axial signs is delegated to ``to_urdf``.
    """
    if not isinstance(assembly, dict):
        raise ValueError('assembly must be an object')
    normalized = copy.deepcopy(assembly)
    for joint in normalized.get('joints', []):
        if isinstance(joint, dict):
            joint.pop('effort', None)
            joint.pop('velocity', None)
    validate_contract(normalized, 'cad-assembly')
    if assembly['couplers']:
        raise ValueError('URDF export does not support couplers')

    links = sorted(assembly['links'], key=lambda item: item['id'])
    joints = sorted(assembly['joints'], key=lambda item: item['id'])
    ids = [item['id'] for item in links]
    names = [_name(value) for value in ids]
    joint_names = [_name(item['id']) for item in joints]
    if len(set(names)) != len(names):
        raise ValueError('link identifiers do not map to unique URDF names')
    if len(set(joint_names)) != len(joint_names):
        raise ValueError('joint identifiers do not map to unique URDF names')

    robot = ET.Element('robot', {'name': _name(assembly['id'])})
    link_name = dict(zip(ids, names))
    for name in names:
        ET.SubElement(robot, 'link', {'name': name})
    for joint, joint_name in zip(joints, joint_names):
        kind = joint['type']
        if kind not in ('fixed', 'revolute'):
            raise ValueError(f'unsupported joint type: {kind}')
        limits = joint['limits'].get('angular_rad') if kind == 'revolute' else None
        if kind == 'revolute':
            effort = _finite_positive(joint.get('effort'), 'effort')
            velocity = _finite_positive(joint.get('velocity'), 'velocity')
        converted = to_urdf(kind, joint['origin_m'], (0, 0, 0, 1),
                            joint['axis'] if kind == 'revolute' else None, limits)
        element = ET.SubElement(robot, 'joint', {'name': joint_name, 'type': kind})
        ET.SubElement(element, 'parent', {'link': link_name[joint['parent']]})
        ET.SubElement(element, 'child', {'link': link_name[joint['child']]})
        ET.SubElement(element, 'origin', {'xyz': _numbers(converted['xyz']),
                                          'rpy': _numbers(converted['rpy'])})
        if kind == 'revolute':
            ET.SubElement(element, 'axis', {'xyz': _numbers(converted['axis'])})
            ET.SubElement(element, 'limit', {'lower': format(converted['limits'][0], '.17g'),
                                             'upper': format(converted['limits'][1], '.17g'),
                                             'effort': format(effort, '.17g'),
                                             'velocity': format(velocity, '.17g')})
    ET.indent(robot, space='  ')
    return ET.tostring(robot, encoding='unicode', short_empty_elements=True) + '\n'
