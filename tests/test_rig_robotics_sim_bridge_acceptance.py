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


def _mm(a, b):
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _canonical_to_z_up(v):
    return (v[0], -v[2], v[1])


def _expected_world(root_link):
    """Independent Y-up forward kinematics of input Link/Joint chain mapped to Z-up."""
    links, joints = [], []
    def visit(link, parent, parent_pos, parent_rot):
        pos = _add(parent_pos, _mv(parent_rot, link.translation))
        x, y, z, w = link.rotation
        norm = math.hypot(x, y, z, w)
        local_rot = _quat_matrix((w / norm, x / norm, y / norm, z / norm))
        rot = _mm(parent_rot, local_rot)
        com = _canonical_to_z_up(_add(pos, _mv(rot, link.center)))
        links.append(dict(link_id=link.name, mass_kg=float(link.mass), com_m=com))
        if link.joint is not None:
            origin = _canonical_to_z_up(_add(pos, _mv(rot, link.joint.position)))
            axis_len = math.hypot(*link.joint.axis)
            unit_axis = tuple(c / axis_len for c in link.joint.axis)
            axis = _canonical_to_z_up(_mv(rot, unit_axis))
            joints.append(dict(joint_id=link.joint.name, parent_link=parent,
                               child_link=link.name, origin_m=origin, axis=axis))
        for child in link.children:
            visit(child, link.name, pos, rot)
    visit(root_link, 'world', (0.0, 0.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    return links, joints


def _parse_world(xml):
    root = ET.fromstring(xml)
    links, joints = [], []
    capacities = {}
    motors = {}
    for actuator in root.findall('./actuator/motor'):
        low, high = map(float, actuator.get('forcerange').split())
        gear = float(actuator.get('gear', '1'))
        name = actuator.get('joint')
        motors[name] = (low, high, gear)
        capacities[name] = high * gear
    def visit(body, parent, parent_pos, parent_rot):
        local_pos = _xyz(body.get('pos'))
        pos = _add(parent_pos, _mv(parent_rot, local_pos))
        quat = tuple(map(float, body.get('quat', '1 0 0 0').split()))
        local_rot = _quat_matrix(quat)
        rot = _mm(parent_rot, local_rot)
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
    return links, joints, motors


class RoboticsSimBridgeAcceptanceTest(unittest.TestCase):
    def _assert_motors_match_profile(self, motors, world_joints, profile):
        by_joint = {item['joint_id']: item for item in profile['joints']}
        self.assertEqual(set(motors), set(by_joint))
        for joint in world_joints:
            item = by_joint[joint['joint_id']]
            low, high, gear = motors[joint['joint_id']]
            expected_force = item['max_torque_nm'] / item['gear_ratio']
            self.assertAlmostEqual(gear, item['gear_ratio'], places=12)
            self.assertAlmostEqual(low, -expected_force, places=12)
            self.assertAlmostEqual(high, expected_force, places=12)
            self.assertAlmostEqual(joint['max_torque_nm'], item['max_torque_nm'], places=10)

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
        nominal_profile = _profile()
        output_a = robotics_actuators.attach_actuators(original, nominal_profile)
        output_b = robotics_actuators.attach_actuators(original, nominal_profile)
        self.assertEqual(before, ET.tostring(original.getroot()))
        self.assertEqual(ET.tostring(output_a.getroot()), ET.tostring(output_b.getroot()))
        xml = ET.tostring(output_a.getroot(), encoding='unicode')
        world_links, world_joints, motors = _parse_world(xml)
        expected_links, expected_joints = _expected_world(links[0])
        self.assertEqual([j['joint_id'] for j in world_joints], ['shoulder','elbow','wrist','tool'])
        self.assertEqual(len(world_links), 5)
        for actual, expected in zip(world_links, expected_links):
            self.assertEqual(actual['link_id'], expected['link_id'])
            self.assertAlmostEqual(actual['mass_kg'], expected['mass_kg'], places=12)
            for a, b in zip(actual['com_m'], expected['com_m']):
                self.assertAlmostEqual(a, b, places=10)
        for actual, expected in zip(world_joints, expected_joints):
            self.assertEqual(actual['joint_id'], expected['joint_id'])
            self.assertEqual(actual['parent_link'], expected['parent_link'])
            self.assertEqual(actual['child_link'], expected['child_link'])
            for a, b in zip(actual['origin_m'], expected['origin_m']):
                self.assertAlmostEqual(a, b, places=10)
            for a, b in zip(actual['axis'], expected['axis']):
                self.assertAlmostEqual(a, b, places=10)
        self._assert_motors_match_profile(motors, world_joints, nominal_profile)
        loads = robotics_sim_validate.gravity_loads(world_links, world_joints)
        # Independent direct lever-arm sum computed from the input arm's world geometry.
        capacities = {item['joint_id']: item['max_torque_nm'] for item in nominal_profile['joints']}
        for joint in expected_joints:
            axis = joint['axis']
            origin = joint['origin_m']
            i = next(i for i, link in enumerate(expected_links) if link['link_id'] == joint['child_link'])
            descendants = expected_links[i:]
            moment = (0.0, 0.0, 0.0)
            for link in descendants:
                lever = tuple(link['com_m'][k] - origin[k] for k in range(3))
                force = (0.0, 0.0, -9.81 * link['mass_kg'])
                moment = _add(moment, _cross(lever, force))
            expected = abs(sum(axis[k] * moment[k] for k in range(3))) / math.sqrt(sum(x*x for x in axis))
            self.assertAlmostEqual(loads[joint['joint_id']]['demand_nm'], expected, places=10)
            self.assertAlmostEqual(loads[joint['joint_id']]['margin_nm'],
                                   capacities[joint['joint_id']] - expected, places=10)
            self.assertFalse(loads[joint['joint_id']]['underpowered'])
        reduced_profile = _profile((100, 100, .01, 100))
        low = robotics_actuators.attach_actuators(original, reduced_profile)
        reduced_links, reduced_joints, reduced_motors = _parse_world(ET.tostring(low.getroot(), encoding='unicode'))
        self._assert_motors_match_profile(reduced_motors, reduced_joints, reduced_profile)
        shortfall = robotics_sim_validate.gravity_loads(reduced_links, reduced_joints)
        self.assertTrue(shortfall['wrist']['underpowered'])
        self.assertLess(shortfall['wrist']['margin_nm'], 0.0)
        self.assertFalse(any(value['underpowered'] for key, value in shortfall.items() if key != 'wrist'))
