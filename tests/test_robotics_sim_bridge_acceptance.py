import copy
import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import robotics_actuators
import robotics_mjcf_sdf
import robotics_sim_validate


def _profile(capacities=None):
    names = ('shoulder', 'elbow', 'wrist', 'tool')
    gears = (2.0, 3.5, 0.75, 5.0)
    capacities = capacities or (100.0, 100.0, 100.0, 100.0)
    return {'schema_version': 1, 'kind': 'actuator-dynamics-profile', 'joints': [
        dict(joint_id=name, control_mode='torque', max_torque_nm=capacity,
             max_velocity_rad_s=4, kp=0, kv=0, damping=0, armature=0,
             gear_ratio=gear, friction_loss=0)
        for name, gear, capacity in zip(names, gears, capacities)]}


def _xyz(text, default=(0.0, 0.0, 0.0)):
    return tuple(map(float, text.split())) if text else default


def _quat_matrix(q):
    w, x, y, z = q
    return ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
            (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))


def _mv(m, v):
    return tuple(sum(a*b for a, b in zip(row, v)) for row in m)


def _add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _parse_world(xml):
    root = ET.fromstring(xml)
    links, joints = [], []
    capacities = {}
    for actuator in root.findall('./actuator/motor'):
        force = float(actuator.get('forcerange').split()[1])
        gear = float(actuator.get('gear', '1'))
        capacities[actuator.get('joint')] = force * gear
    def visit(body, parent, parent_pos, parent_rot):
        local_pos = _xyz(body.get('pos'))
        pos = _add(parent_pos, _mv(parent_rot, local_pos))
        quat = tuple(map(float, body.get('quat', '1 0 0 0').split()))
        local_rot = _quat_matrix(quat)
        rot = tuple(tuple(sum(parent_rot[i][k]*local_rot[k][j] for k in range(3))
                          for j in range(3)) for i in range(3))
        inertial = body.find('inertial')
        center = _add(pos, _mv(rot, _xyz(inertial.get('pos'))))
        name = body.get('name')
        links.append(dict(link_id=name, mass_kg=float(inertial.get('mass')),
                          com_m=center,
                          principal_inertia_kg_m2=_xyz(inertial.get('diaginertia'))))
        joint = body.find('joint')
        if joint is not None:
            origin = _add(pos, _mv(rot, _xyz(joint.get('pos'))))
            axis = _mv(rot, _xyz(joint.get('axis')))
            torque = capacities[joint.get('name')]
            joints.append(dict(joint_id=joint.get('name'), parent_link=parent,
                               child_link=name, origin_m=origin, axis=axis,
                               limits_rad=tuple(map(float, joint.get('range').split())),
                               max_torque_nm=torque))
        for child in body.findall('body'):
            visit(child, name, pos, rot)
    for body in root.findall('./worldbody/body'):
        visit(body, 'world', (0, 0, 0), ((1,0,0),(0,1,0),(0,0,1)))
    # The root body's mass is outside every hinge's descendant set; use it as tree root.
    return links, joints


class RoboticsSimBridgeAcceptanceTest(unittest.TestCase):
    def test_four_hinge_export_profile_gravity_bridge(self):
        joints = [
            robotics_mjcf_sdf.Joint('shoulder', 'hinge', (1, 0, 0), (0, 0, 0), (-1.2, 1.2)),
            robotics_mjcf_sdf.Joint('elbow', 'hinge', (0, 1, 0), (0.25, 0, 0), (-1.2, 1.2)),
            robotics_mjcf_sdf.Joint('wrist', 'hinge', (0, 0, 1), (0.2, 0.1, 0), (-1.2, 1.2)),
            robotics_mjcf_sdf.Joint('tool', 'hinge', (1, 1, 0), (0.15, 0, 0.05), (-1.2, 1.2)),
        ]
        links = [robotics_mjcf_sdf.Link('base', (0,0,0), (0,0,0,1), 2, (1,1,1), center=(0.1,0,0))]
        names = ('upper', 'forearm', 'hand', 'tool_link')
        offsets = ((0.35,0.1,0.2), (0.3,0.15,0.1), (0.2,0.1,0.2), (0.15,0.05,0.1))
        centers = ((0.25,0.2,0.15), (0.18,0.15,0.2), (0.12,0.08,0.12), (0.1,0.05,0.08))
        rotations = ((0,0,0.2588190451,0.9659258263), (0.1830127019,0,0,0.9659258263),
                     (0,0.2588190451,0,0.9659258263), (0.1,0.2,0.05,0.973396))
        parent = links[0]
        for index, (name, offset, center, rotation, joint) in enumerate(zip(names, offsets, centers, rotations, joints)):
            child = robotics_mjcf_sdf.Link(name, offset, rotation, 1.1 + index * .2,
                                            (1,1,1), center=center, joint=joint)
            parent.children.append(child)
            parent = child
        source = robotics_mjcf_sdf.write_mjcf(links[0])
        original = ET.ElementTree(ET.fromstring(source))
        before = ET.tostring(original.getroot())
        output_a = robotics_actuators.attach_actuators(original, _profile())
        output_b = robotics_actuators.attach_actuators(original, _profile())
        self.assertEqual(before, ET.tostring(original.getroot()))
        self.assertEqual(ET.tostring(output_a.getroot()), ET.tostring(output_b.getroot()))
        xml = ET.tostring(output_a.getroot(), encoding='unicode')
        world_links, world_joints = _parse_world(xml)
        self.assertEqual([j['joint_id'] for j in world_joints], ['shoulder','elbow','wrist','tool'])
        self.assertEqual(len(world_links), 5)
        loads = robotics_sim_validate.gravity_loads(world_links, world_joints)
        # Independent direct lever-arm sum for each joint's descendant bodies.
        for joint in world_joints:
            axis = joint['axis']
            origin = joint['origin_m']
            i = next(i for i, link in enumerate(world_links) if link['link_id'] == joint['child_link'])
            descendants = world_links[i:]
            moment = (0.0, 0.0, 0.0)
            for link in descendants:
                lever = tuple(link['com_m'][k] - origin[k] for k in range(3))
                force = (0.0, 0.0, -9.81 * link['mass_kg'])
                moment = _add(moment, _cross(lever, force))
            expected = abs(sum(axis[k] * moment[k] for k in range(3))) / math.sqrt(sum(x*x for x in axis))
            self.assertAlmostEqual(loads[joint['joint_id']]['demand_nm'], expected, places=10)
            self.assertFalse(loads[joint['joint_id']]['underpowered'])
        low = robotics_actuators.attach_actuators(original, _profile((100, 100, .01, 100)))
        reduced_links, reduced_joints = _parse_world(ET.tostring(low.getroot(), encoding='unicode'))
        shortfall = robotics_sim_validate.gravity_loads(reduced_links, reduced_joints)
        self.assertTrue(shortfall['wrist']['underpowered'])
        self.assertFalse(any(value['underpowered'] for key, value in shortfall.items() if key != 'wrist'))
