import copy
import math
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_kinematics_arm_urdf import export_urdf
from rig_contracts import COORDINATES

EVIDENCE = {'source': 'procedural-fixture', 'reference': 'arm fixture', 'confidence': 1.0}
ANGLES = (0.31, -0.47, 0.62, -0.28)


def arm_assembly():
    names = ('base', 'upper', 'forearm', 'wrist', 'tool')
    links = [{'id': name, 'name': name, 'part_id': name,
              'source': {'format': 'STEP', 'sha256': ('%064x' % (i + 1))},
              'mass_kg': 1, 'center_of_mass_m': [0, 0, 0]}
             for i, name in enumerate(names)]
    joints = []
    for i, (parent, child) in enumerate(zip(names, names[1:])):
        joints.append({'schema_version': 1, 'kind': 'cad-joint', 'id': 'axis%d' % (i + 1),
                       'type': 'revolute', 'parent': parent, 'child': child,
                       'origin_m': [1, 0, 0], 'axis': [0, 0, 1],
                       'limits': {'angular_rad': [-1.2, 1.2]},
                       'effort': 12.5 + i, 'velocity': 2.0 + i,
                       'evidence': EVIDENCE})
    return {'schema_version': 1, 'kind': 'cad-assembly', 'id': 'arm', 'name': 'Four axis arm',
            'coordinate_system': COORDINATES, 'links': links, 'joints': joints,
            'couplers': [], 'review': {'status': 'pending', 'evidence': [],
                                       'uncertainties': ['fixture only']}}


def _xyz(text):
    return tuple(float(x) for x in text.split())


def _rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return ((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
            (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
            (-sp, cp*sr, cp*cr))


def _matvec(matrix, vector):
    return tuple(sum(matrix[i][j] * vector[j] for j in range(3)) for i in range(3))


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _axis_rotation(axis, angle):
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return ((t*x*x+c, t*x*y-s*z, t*x*z+s*y),
            (t*x*y+s*z, t*y*y+c, t*y*z-s*x),
            (t*x*z-s*y, t*y*z+s*x, t*z*z+c))


class ArmUrdfTests(unittest.TestCase):
    def test_actual_xml_has_stable_complete_four_axis_chain_and_reconstructs_socket(self):
        assembly = arm_assembly()
        xml_text = export_urdf(assembly)
        self.assertEqual(xml_text, export_urdf(copy.deepcopy(assembly)))
        root = ET.fromstring(xml_text)
        self.assertEqual(root.tag, 'robot')
        links = root.findall('link')
        joints = root.findall('joint')
        self.assertEqual([link.attrib['name'] for link in links],
                         ['base', 'forearm', 'tool', 'upper', 'wrist'])
        self.assertEqual(len(joints), 4)
        self.assertEqual([joint.attrib['name'] for joint in joints],
                         ['axis1', 'axis2', 'axis3', 'axis4'])
        self.assertEqual([(j.find('parent').attrib['link'], j.find('child').attrib['link']) for j in joints],
                         [('base', 'upper'), ('upper', 'forearm'), ('forearm', 'wrist'), ('wrist', 'tool')])

        position, orientation = (0., 0., 0.), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        for joint, angle in zip(joints, ANGLES):
            origin = joint.find('origin')
            offset = _matvec(orientation, _xyz(origin.attrib['xyz']))
            position = tuple(position[i] + offset[i] for i in range(3))
            orientation = _matmul(orientation, _rpy_matrix(_xyz(origin.attrib['rpy'])))
            axis = _xyz(joint.find('axis').attrib['xyz'])
            orientation = _matmul(orientation, _axis_rotation(axis, angle))
            limit = joint.find('limit').attrib
            self.assertAlmostEqual(float(limit['lower']), -1.2)
            self.assertAlmostEqual(float(limit['upper']), 1.2)
            i = int(joint.attrib['name'][-1]) - 1
            self.assertEqual(float(limit['effort']), 12.5 + i)
            self.assertEqual(float(limit['velocity']), 2.0 + i)

        # Independent canonical arm calculation: one meter along +X per link,
        # with each joint rotating about canonical +Z.
        accumulated = 0.
        expected = [0., 0., 0.]
        for angle in ANGLES:
            expected[0] += math.cos(accumulated)
            expected[1] += math.sin(accumulated)
            accumulated += angle
        canonical = (-position[1], position[2], position[0])
        for actual, wanted in zip(canonical, expected):
            self.assertAlmostEqual(actual, wanted, delta=1e-9)

    def test_rejects_unsupported_joint_coupler_and_missing_motion_limits(self):
        for edit in (
            lambda a: a['joints'][1].update(type='ball', axis=None, limits={}),
            lambda a: a['joints'][2].pop('effort'),
            lambda a: a['joints'][0].update(velocity=float('inf')),
            lambda a: a['couplers'].append({'schema_version': 1, 'kind': 'cad-coupler', 'id': 'gear',
                                             'type': 'gear', 'driver': 'axis1', 'driven': 'axis2',
                                             'ratio': -1, 'evidence': EVIDENCE}),
        ):
            value = arm_assembly()
            edit(value)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                export_urdf(value)


if __name__ == '__main__':
    unittest.main()
