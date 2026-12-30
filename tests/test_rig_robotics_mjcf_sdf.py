from enum import Enum
import math
import pathlib
import sys
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from robotics_mjcf_sdf import Link, Joint, write_mjcf, read_mjcf, MAX_LINKS, MAX_DEPTH


def rotate(q, v):
    # Independent wxyz quaternion-vector rotation.
    w, x, y, z = q
    a = (x, y, z)
    cross = lambda u, v: (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    t = tuple(2 * n for n in cross(a, v))
    c = cross(a, t)
    return tuple(v[i] + w*t[i] + c[i] for i in range(3))


def numbers(element, attribute):
    return tuple(map(float, element.attrib[attribute].split()))


class MjcfWriterTests(unittest.TestCase):
    def arm(self):
        s = math.sqrt(0.5)
        child = Link('arm', (1, 0, 0), (s, 0, 0, s), 2, (2, 3, 4),
                     (0, 1, 0), Joint('elbow', 'hinge', (0, 1, 0), (0, 0, 0), (-0.5, 1.2)))
        return Link('base', (1, 2, 3), (0, 0, s, s), 3, (1, 2, 2),
                    (0, 0, 0), Joint('root', 'slide', (1, 0, 0), (0, 0, 0), (-1, 2)), [child])

    def test_discovery_keeps_writer_out_of_2d_and_in_schema_math(self):
        import test_rig_gate
        import verify_public_delivery

        filename = 'test_rig_robotics_mjcf_sdf.py'
        self.assertTrue((pathlib.Path(__file__).parent / filename).is_file())
        self.assertIn(filename, test_rig_gate.GROUPS['schema-math'])
        self.assertNotIn(filename, verify_public_delivery.regression_modules('2d'))
        with mock.patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
             mock.patch.object(unittest.defaultTestLoader, 'discover', return_value=unittest.TestSuite()) as discover:
            self.assertEqual(test_rig_gate.main(), 0)
        selected = [call.kwargs['pattern'] for call in discover.call_args_list]
        self.assertNotIn(filename, selected)

    def test_enum_joint_kind_uses_string_value(self):
        class Kind(str, Enum):
            HINGE = 'hinge'

        link = self.arm()
        link.joint.kind = Kind.HINGE
        joint = ET.fromstring(write_mjcf(link)).find('./worldbody/body/joint')
        self.assertEqual(joint.get('type'), 'hinge')

    def test_enum_names_stay_distinct_from_printed_spelling(self):
        class Name(str, Enum):
            BASE = 'base'
            ROOT = 'root'

        link = self.arm()
        link.name = Name.BASE
        link.joint.name = Name.ROOT
        link.children[0].name = str(Name.BASE)
        link.children[0].joint.name = str(Name.ROOT)
        xml = ET.fromstring(write_mjcf(link))
        for tag, expected in [('body', ['base', 'Name.BASE']), ('joint', ['root', 'Name.ROOT'])]:
            with self.subTest(tag=tag):
                self.assertEqual([node.get('name') for node in xml.iter(tag)], expected)

    def test_names_reject_surrogates(self):
        for codepoint in (0xd800, 0xdbff, 0xdc00, 0xdfff):
            for target in ('link', 'joint'):
                with self.subTest(codepoint=codepoint, target=target):
                    link = self.arm()
                    named = link if target == 'link' else link.joint
                    named.name = 'bad' + chr(codepoint)
                    with self.assertRaises(ValueError):
                        write_mjcf(link)

    def test_world_is_reserved_for_body_but_not_joint(self):
        for child in (False, True):
            with self.subTest(child=child):
                link = self.arm()
                (link.children[0] if child else link).name = 'world'
                with self.assertRaises(ValueError):
                    write_mjcf(link)
        link = self.arm()
        link.joint.name = 'world'
        self.assertEqual(ET.fromstring(write_mjcf(link)).find('./worldbody/body/joint').get('name'), 'world')

    def test_rotated_arm(self):
        root = ET.fromstring(write_mjcf(self.arm()))
        self.assertEqual(root.find('compiler').get('angle'), 'radian')
        base = root.find('./worldbody/body')
        child = base.find('body')
        self.assertEqual(child.find('joint').get('type'), 'hinge')
        self.assertEqual(numbers(child.find('joint'), 'range'), (-0.5, 1.2))
        self.assertEqual(numbers(base.find('joint'), 'range'), (-1, 2))
        self.assertEqual(float(child.find('inertial').get('mass')), 2)
        self.assertEqual(numbers(child.find('inertial'), 'diaginertia'), (2, 3, 4))
        for body in (base, child):
            self.assertAlmostEqual(sum(x*x for x in numbers(body, 'quat')), 1)
        bq, cq = numbers(base, 'quat'), numbers(child, 'quat')
        bp, cp = numbers(base, 'pos'), numbers(child, 'pos')
        def world(v):
            return tuple(bp[i] + rotate(bq, tuple(cp[j] + rotate(cq, v)[j] for j in range(3)))[i] for i in range(3))
        for actual, expected in zip(world(numbers(child.find('joint'), 'pos')), (1, -3, 3)):
            self.assertAlmostEqual(actual, expected, delta=1e-5)
        for actual, expected in zip(world(numbers(child.find('inertial'), 'pos')), (1, -4, 3)):
            self.assertAlmostEqual(actual, expected, delta=1e-5)
        axis = rotate(bq, rotate(cq, numbers(child.find('joint'), 'axis')))
        for actual, expected in zip(axis, (0, -1, 0)):
            self.assertAlmostEqual(actual, expected, delta=1e-5)
        # Inertial axes must retain the principal tensor after the basis change.
        iq = numbers(child.find('inertial'), 'quat')
        for actual, expected in zip(rotate(iq, (0, 1, 0)), (0, 0, 1)):
            self.assertAlmostEqual(actual, expected, delta=1e-8)

    def test_principal_moment_triangle_at_float_boundary(self):
        link = self.arm()
        link.inertia = (1e12, 999999999999.9999, 0.00007)
        with self.assertRaisesRegex(ValueError, 'principal moments'):
            write_mjcf(link)

        link.inertia = (1e12, 999999999999.9999, 0.0001220703125)
        inertial = ET.fromstring(write_mjcf(link)).find('./worldbody/body/inertial')
        self.assertEqual(numbers(inertial, 'diaginertia'), link.inertia)

    def test_moving_body_minimum(self):
        tiny = 1e-20
        below = math.nextafter(1e-15, 0)
        cases = [(tiny, (tiny,) * 3), (below, (1, 1, 1))]
        for axis in range(3):
            moments = [1, 1, 1]
            moments[axis] = below
            cases.append((1, moments))
        for mass, inertia in cases:
            with self.subTest(mass=mass, inertia=inertia):
                root = self.arm()
                leaf = root.children[0]
                leaf.mass, leaf.inertia = mass, inertia
                with self.assertRaisesRegex(ValueError, 'mjMINVAL'):
                    write_mjcf(root)
        for value in (1e-15, 2e-15):
            root = self.arm()
            leaf = root.children[0]
            leaf.mass, leaf.inertia = value, (value,) * 3
            inertial = ET.fromstring(write_mjcf(root)).find('./worldbody/body/body/inertial')
            self.assertEqual(numbers(inertial, 'mass'), (value,))
            self.assertEqual(numbers(inertial, 'diaginertia'), (value,) * 3)

    def test_minimum_requires_one_qualifying_body_in_each_moving_group(self):
        root = self.arm()
        root.mass = 1e-20
        # The hinged arm cannot supply mass to its sliding parent.
        with self.assertRaisesRegex(ValueError, 'mjMINVAL'):
            write_mjcf(root)
        fixed = Link('fixed', (0, 0, 0), (0, 0, 0, 1), 1, (1e-20,) * 3)
        root.children.append(fixed)
        # Mass and inertia on separate welded bodies do not suffice.
        with self.assertRaisesRegex(ValueError, 'mjMINVAL'):
            write_mjcf(root)
        fixed.children.append(Link('tip', (0, 0, 0), (0, 0, 0, 1), 1, (1, 1, 1)))
        self.assertIsNotNone(ET.fromstring(write_mjcf(root)).find(".//body[@name='tip']"))
        fixed.children.clear()
        root.joint = None
        write_mjcf(root)  # World-fixed bodies have no moving-body minimum.

    def test_invalid_physics_and_geometry(self):
        for field, value in [('mass', 0), ('mass', float('nan')), ('inertia', (1, 1, 3)),
                             ('inertia', (0, 1, 1)), ('rotation', (0, 0, 0, 0)),
                             ('translation', (float('inf'), 0, 0))]:
            with self.subTest(field=field, value=value):
                link = self.arm()
                setattr(link, field, value)
                with self.assertRaises(ValueError): write_mjcf(link)
        for joint in [Joint('j', 'ball', (1, 0, 0), (0, 0, 0), (0, 1)),
                      Joint('j', 'hinge', (0, 0, 0), (0, 0, 0), (0, 1)),
                      Joint('j', 'slide', (1, 0, 0), (0, 0, 0), (2, 1))]:
            link = self.arm(); link.joint = joint
            with self.assertRaises(ValueError): write_mjcf(link)

    def test_duplicates_cycles_and_bounds(self):
        link = self.arm(); link.children.append(Link('arm', (0, 0, 0), (0, 0, 0, 1), 1, (1, 1, 1)))
        with self.assertRaises(ValueError): write_mjcf(link)
        link = self.arm(); link.children[0].children.append(link)
        with self.assertRaises(ValueError): write_mjcf(link)
        link = self.arm(); link.children = [Link(str(i), (0, 0, 0), (0, 0, 0, 1), 1, (1, 1, 1)) for i in range(MAX_LINKS)]
        with self.assertRaises(ValueError): write_mjcf(link)


class MjcfReaderTests(unittest.TestCase):
    def fixture(self):
        s = math.sqrt(0.5)
        tip = Link('tip', (-0.3, 0.6, 0.2), (0.5, 0.5, 0.5, 0.5), 1.4,
                   (1.2, 1.5, 1.8), (0.2, -0.1, 0.4),
                   Joint('slide_tip', 'slide', (1, 2, -1), (0.1, 0.2, -0.3), (-0.25, 0.75)))
        arm = Link('arm', (0.8, -0.2, 0.5), (s, 0, 0, s), 2.0,
                   (2.0, 2.5, 3.0), (-0.2, 0.3, 0.1),
                   Joint('hinge_arm', 'hinge', (0, 1, 1), (0.2, -0.1, 0.3), (-0.8, 1.1)), [tip])
        return Link('base', (0.4, 0.7, -0.2), (0.5, 0.5, -0.5, 0.5), 3.0,
                    (3.0, 3.5, 4.0), (0.1, 0.2, -0.3), None, [arm])

    def test_nested_rotated_hinge_slide_round_trip(self):
        original = self.fixture()
        restored = read_mjcf(write_mjcf(original))
        self.assertEqual([n.name for n in (restored, restored.children[0], restored.children[0].children[0])],
                         ['base', 'arm', 'tip'])
        original_nodes = [original, original.children[0], original.children[0].children[0]]
        restored_nodes = [restored, restored.children[0], restored.children[0].children[0]]
        for before, after in zip(original_nodes, restored_nodes):
            with self.subTest(link=before.name):
                for expected, actual in zip(before.translation, after.translation):
                    self.assertAlmostEqual(expected, actual, delta=1e-12)
                # Quaternion sign is immaterial; compare the absolute dot product.
                dot = abs(sum(a*b for a, b in zip(before.rotation, after.rotation)))
                self.assertAlmostEqual(dot, 1.0, delta=1e-10)
                self.assertAlmostEqual(before.mass, after.mass, delta=1e-12)
                for expected, actual in zip(before.inertia, after.inertia):
                    self.assertAlmostEqual(expected, actual, delta=1e-12)
                for expected, actual in zip(before.center, after.center):
                    self.assertAlmostEqual(expected, actual, delta=1e-12)
                if before.joint is not None:
                    self.assertEqual(before.joint.kind, after.joint.kind)
                    self.assertEqual(before.joint.name, after.joint.name)
                    # The writer serializes a unit axis, so compare direction.
                    axis_length = math.sqrt(sum(value * value for value in before.joint.axis))
                    for expected, actual in zip((value / axis_length for value in before.joint.axis), after.joint.axis):
                        self.assertAlmostEqual(expected, actual, delta=1e-12)
                    for expected, actual in zip(before.joint.position, after.joint.position):
                        self.assertAlmostEqual(expected, actual, delta=1e-12)
                    for expected, actual in zip(before.joint.limits, after.joint.limits):
                        self.assertAlmostEqual(expected, actual, delta=1e-12)

        # Independently transform each center through its complete parent chain.
        def centers(root):
            found = {}
            def walk(node, parent_pos, parent_rot):
                x1, y1, z1, w1 = parent_rot
                x2, y2, z2, w2 = node.rotation
                q_xyzw = (w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2,
                          w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2)
                q = (q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2])
                pdelta = rotate((parent_rot[3], *parent_rot[:3]), node.translation)
                p = tuple(parent_pos[i]+pdelta[i] for i in range(3))
                cdelta = rotate(q, node.center)
                found[node.name] = tuple(p[i]+cdelta[i] for i in range(3))
                if node.joint is not None:
                    jdelta = rotate(q, node.joint.position)
                    found[node.name + ':joint'] = tuple(p[i]+jdelta[i] for i in range(3))
                for child in node.children:
                    walk(child, p, q_xyzw)
            walk(root, (0, 0, 0), (0, 0, 0, 1))
            return found
        expected, actual = centers(original), centers(restored)
        for name in expected:
            for e, a in zip(expected[name], actual[name]):
                self.assertAlmostEqual(e, a, delta=1e-5)

    def test_reader_rejects_malformed_values_duplicate_names_and_features(self):
        valid = write_mjcf(self.fixture())
        root_pos = ET.fromstring(valid).find('./worldbody/body').get('pos')
        cases = [
            valid.replace(f'pos="{root_pos}"', 'pos="nan 0 0"', 1),
            valid.replace('mass="3"', 'mass="oops"'),
            valid.replace('<compiler angle="radian" />', '<compiler angle="degree" />'),
            valid.replace('</mujoco>', '<extension /></mujoco>'),
        ]
        for xml in cases:
            with self.subTest(xml=xml[:90]), self.assertRaises(ValueError):
                read_mjcf(xml)
        duplicate = valid.replace('name="tip"', 'name="arm"')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            read_mjcf(duplicate)

    def test_reader_rejects_dtd_and_resource_bounds(self):
        with self.assertRaises(ValueError):
            read_mjcf('<!DOCTYPE mujoco [<!ENTITY x "boom">]><mujoco>&x;</mujoco>')
        with self.assertRaises(ValueError):
            read_mjcf(' ' * (1024 * 1024 + 1))
        deep = '<mujoco><worldbody>' + '<body name="b" pos="0 0 0" quat="1 0 0 0">' * (MAX_DEPTH + 1) + '</body>' * (MAX_DEPTH + 1) + '</worldbody></mujoco>'
        with self.assertRaises(ValueError):
            read_mjcf(deep)
        bodies = ''.join(f'<body name="b{i}" pos="0 0 0" quat="1 0 0 0"><inertial pos="0 0 0" quat="1 0 0 0" mass="1" diaginertia="1 1 1" /></body>' for i in range(MAX_LINKS + 1))
        oversized = '<mujoco><compiler angle="radian" /><worldbody><body name="root" pos="0 0 0" quat="1 0 0 0"><inertial pos="0 0 0" quat="1 0 0 0" mass="1" diaginertia="1 1 1" />' + bodies + '</body></worldbody></mujoco>'
        with self.assertRaises(ValueError):
            read_mjcf(oversized)

    def test_reader_reuses_principal_moment_validation(self):
        xml = write_mjcf(self.fixture()).replace('diaginertia="3 3.5 4"', 'diaginertia="1 1 3"', 1)
        with self.assertRaisesRegex(ValueError, 'principal moments'):
            read_mjcf(xml)


if __name__ == '__main__': unittest.main()
