import math
import pathlib
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from robotics_sdf_export import Joint, Link, write_sdf


def rotate(q, v):
    w, x, y, z = q
    a = (x, y, z)
    cross = lambda u, v: (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    t = tuple(2 * n for n in cross(a, v))
    c = cross(a, t)
    return tuple(v[i] + w*t[i] + c[i] for i in range(3))


def multiply(a, b):
    w, x, y, z = a
    u, v, r, s = b
    return (w*u-x*v-y*r-z*s, w*v+x*u+y*s-z*r,
            w*r-x*s+y*u+z*v, w*s+x*r-y*v+z*u)


def pose(element):
    values = tuple(map(float, element.text.split()))
    x, y, z, roll, pitch, yaw = values
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (x, y, z), (cr*cp*cy + sr*sp*sy, sr*cp*cy-cr*sp*sy,
                       cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy)


def numbers(element, name):
    return tuple(map(float, element.findtext(name).split()))


class SdfExportTests(unittest.TestCase):
    def test_discovery_is_in_schema_math_and_out_of_2d_compatibility(self):
        import test_rig_gate
        import verify_public_delivery

        filename = 'test_robotics_sdf_export.py'
        self.assertIn(filename, test_rig_gate.GROUPS['schema-math'])
        self.assertNotIn(filename, verify_public_delivery.regression_modules('2d'))

    def chain(self):
        s = math.sqrt(0.5)
        slider = Link('slider', (0.4, -0.2, 0.7), (math.cos(.2), 0, math.sin(.2), 0),
                      1.7, (0.8, 1.1, 1.4), (0.1, 0.2, -0.3),
                      Joint('slide_joint', 'slide', (1, 2, -1), (0.3, -0.1, 0.2), (-0.4, 0.9)))
        hinge = Link('hinge', (-0.3, 0.6, 0.2), (s, 0, 0, s), 2.3, (1.2, 1.6, 2.1),
                     (0, 0.4, 0.1), Joint('hinge_joint', 'hinge', (0, 1, 2), (0.2, 0.3, -0.1), (-1.1, 0.7)),
                     [slider])
        fixed = Link('tool', (0.2, 0.1, -0.4), (1, 0, 0, 0), 0.9, (0.3, 0.4, 0.5))
        hinge.children.append(fixed)
        return Link('base', (1.1, -0.8, 0.5), (math.cos(.31), 0, math.sin(.31), 0),
                    4.2, (2.2, 2.7, 3.1), (0.2, -0.1, 0.3), children=[hinge])

    def test_sdformat_19_and_independent_world_reconstruction(self):
        xml = write_sdf(self.chain())
        doc = ET.fromstring(xml)
        self.assertEqual(doc.tag, 'sdf')
        self.assertEqual(doc.get('version'), '1.9')
        model = doc.find('model')
        links = {node.get('name'): node for node in model.findall('link')}
        joints = {node.get('name'): node for node in model.findall('joint')}
        self.assertEqual(set(links), {'base', 'hinge', 'slider', 'tool'})
        self.assertEqual(set(joints), {'hinge_joint', 'slide_joint', 'tool__fixed'})
        self.assertEqual(joints['tool__fixed'].get('type'), 'fixed')
        self.assertEqual(joints['tool__fixed'].findtext('parent'), 'hinge')
        self.assertEqual(joints['tool__fixed'].findtext('child'), 'tool')
        self.assertIsNone(joints['tool__fixed'].find('axis'))

        source = self.chain()
        q_wxyz = lambda q: (q[3], q[0], q[1], q[2])
        expected = {'base': (source.translation, q_wxyz(source.rotation))}
        for child in source.children:
            pp, pq = expected['base']
            expected[child.name] = (tuple(pp[i] + rotate(pq, child.translation)[i] for i in range(3)),
                                    multiply(pq, q_wxyz(child.rotation)))
            for leaf in child.children:
                pp, pq = expected[child.name]
                expected[leaf.name] = (tuple(pp[i] + rotate(pq, leaf.translation)[i] for i in range(3)),
                                       multiply(pq, q_wxyz(leaf.rotation)))

        # Independently compose explicit poses, using SDFormat's RPY convention.
        world = {}
        for name in ('base', 'hinge', 'slider', 'tool'):
            node = links[name]
            parent = node.find('pose').get('relative_to')
            p, q = pose(node.find('pose'))
            if parent == '__model__':
                world[name] = (p, q)
            else:
                pp, pq = world[parent]
                rp = rotate(pq, p)
                world[name] = (tuple(pp[i] + rp[i] for i in range(3)),
                               (pq[0]*q[0]-pq[1]*q[1]-pq[2]*q[2]-pq[3]*q[3],
                                pq[0]*q[1]+pq[1]*q[0]+pq[2]*q[3]-pq[3]*q[2],
                                pq[0]*q[2]-pq[1]*q[3]+pq[2]*q[0]+pq[3]*q[1],
                                pq[0]*q[3]+pq[1]*q[2]-pq[2]*q[1]+pq[3]*q[0]))
        # Canonical +Y-up to SDF +Z-up is (x, -z, y), a proper rotation.
        for name, (expected_position, _) in expected.items():
            converted = (expected_position[0], -expected_position[2], expected_position[1])
            for actual, coordinate in zip(world[name][0], converted):
                self.assertAlmostEqual(actual, coordinate, places=8)

        for name, link_name, point, axis, kind, limits in [
                ('hinge_joint', 'hinge', (0.2, 0.3, -0.1), (0, 1, 2), 'revolute', (-1.1, 0.7)),
                ('slide_joint', 'slider', (0.3, -0.1, 0.2), (1, 2, -1), 'prismatic', (-0.4, 0.9))]:
            joint = joints[name]
            self.assertEqual(joint.get('type'), kind)
            self.assertEqual(joint.findtext('parent'), 'base' if name == 'hinge_joint' else 'hinge')
            self.assertEqual(joint.findtext('child'), link_name)
            jp, jq = pose(joint.find('pose'))
            lp, lq = world[link_name]
            center = rotate(lq, jp)
            center = tuple(lp[i] + center[i] for i in range(3))
            # independent expected local point transformed from canonical to SDF basis
            canonical_position, canonical_rotation = expected[link_name]
            expected_local = rotate(canonical_rotation, point)
            expected_center = tuple(canonical_position[i] + expected_local[i] for i in range(3))
            expected_center = (expected_center[0], -expected_center[2], expected_center[1])
            for actual, coordinate in zip(center, expected_center): self.assertAlmostEqual(actual, coordinate, places=8)
            direction = rotate(lq, numbers(joint.find('axis'), 'xyz'))
            length = math.sqrt(sum(v*v for v in axis))
            expected_axis = rotate(canonical_rotation, tuple(v/length for v in axis))
            expected_axis = (expected_axis[0], -expected_axis[2], expected_axis[1])
            for actual, coordinate in zip(direction, expected_axis): self.assertAlmostEqual(actual, coordinate, places=8)
            self.assertEqual(numbers(joint.find('axis'), 'limit/lower')[0], limits[0])
            self.assertEqual(numbers(joint.find('axis'), 'limit/upper')[0], limits[1])

        for name, mass, moments, center in [
                ('base', 4.2, (2.2, 3.1, 2.7), (0.2, -0.1, 0.3)),
                ('hinge', 2.3, (1.2, 2.1, 1.6), (0, 0.4, 0.1)),
                ('slider', 1.7, (0.8, 1.4, 1.1), (0.1, 0.2, -0.3)),
                ('tool', 0.9, (0.3, 0.5, 0.4), (0, 0, 0))]:
            inertial = links[name].find('inertial')
            self.assertEqual(float(inertial.findtext('mass')), mass)
            self.assertEqual(numbers(inertial, 'inertia/ixx'), (moments[0],))
            self.assertEqual(numbers(inertial, 'inertia/iyy'), (moments[1],))
            self.assertEqual(numbers(inertial, 'inertia/izz'), (moments[2],))
            local_center, _ = pose(inertial.find('pose'))
            world_center = rotate(world[name][1], local_center)
            world_center = tuple(world[name][0][i] + world_center[i] for i in range(3))
            canonical_position, canonical_rotation = expected[name]
            canonical_center = rotate(canonical_rotation, center)
            canonical_center = tuple(canonical_position[i] + canonical_center[i] for i in range(3))
            canonical_center = (canonical_center[0], -canonical_center[2], canonical_center[1])
            for actual, coordinate in zip(world_center, canonical_center):
                self.assertAlmostEqual(actual, coordinate, places=8)

    def test_duplicate_names_invalid_inertia_and_deterministic_output(self):
        tree = self.chain()
        first = write_sdf(tree)
        self.assertEqual(first, write_sdf(tree))
        tree.children[0].name = 'base'
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            write_sdf(tree)
        tree = self.chain()
        tree.children[0].children[0].joint.name = tree.children[0].joint.name
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            write_sdf(tree)
        tree = self.chain()
        tree.inertia = (1, 1, 3)
        with self.assertRaisesRegex(ValueError, 'inertia|moments'):
            write_sdf(tree)
        tree = self.chain()
        tree.children[0].children[0].mass = 1e-20
        with self.assertRaisesRegex(ValueError, 'mjMINVAL'):
            write_sdf(tree)


if __name__ == '__main__':
    unittest.main()
