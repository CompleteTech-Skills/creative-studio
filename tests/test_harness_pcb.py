"""Clearance checks use board-local metres and include contact."""
import math
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from harness_pcb import check_clearances


def component(name, center=(0, 0), size=(2, 2), angle=0, z=(0, 1)):
    return dict(name=name, center=center, size=size, angle=angle, z=z)


def hole(name, center, radius):
    return dict(name=name, center=center, radius=radius)


class ClearanceTests(unittest.TestCase):
    def test_rotated_boxes_containment_and_vertical_separation(self):
        parts = [component('outer', size=(4, 4)),
                 component('inner', size=(1, 1), angle=math.pi / 4),
                 component('above', size=(1, 1), z=(2, 3))]
        self.assertEqual(check_clearances(parts, []), [
            {'kind': 'component-component', 'components': ['inner', 'outer']}])

    def test_rotated_rectangles_are_not_bounding_boxes(self):
        parts = [component('a', size=(4, .2), angle=math.pi/4),
                 component('b', center=(-.5, .5), size=(4, .2), angle=math.pi/4)]
        self.assertEqual(check_clearances(parts, []), [])
        parts[1]['center'] = (0, .1)
        self.assertEqual(len(check_clearances(parts, [])), 1)

    def test_hole_corner_and_containment(self):
        parts = [component('chip')]
        holes = [hole('outside', (1.2, 1.2), .25),
                 hole('touch', (1.3, 1.4), .5),
                 hole('inside', (0, 0), .1), hole('covers', (0, 0), 3)]
        self.assertEqual(check_clearances(parts, holes), [
            {'kind': 'component-hole', 'component': 'chip', 'hole': 'covers'},
            {'kind': 'component-hole', 'component': 'chip', 'hole': 'inside'},
            {'kind': 'component-hole', 'component': 'chip', 'hole': 'touch'}])

    def test_ordering_and_clean_board(self):
        parts = [component('z'), component('a'), component('m')]
        holes = [hole('h2', (0, 0), .1), hole('h1', (0, 0), .1)]
        self.assertEqual(check_clearances(parts, holes),
                         check_clearances(parts[::-1], holes[::-1]))
        self.assertEqual(check_clearances([component('a'), component('b', (4, 0))],
                                          [hole('h', (10, 10), .1)]), [])

    def test_invalid_inputs_and_budget(self):
        invalid = [component('a', size=(0, 1)), component('a', z=(1, 1)),
                   component('a', center=(float('nan'), 0)),
                   component('a', angle=float('inf')), component('a', size=(True, 1)),
                   component('a', center=(10**1000, 0))]
        for part in invalid:
            with self.subTest(part=part), self.assertRaises(ValueError):
                check_clearances([part], [])
        for bad in [hole('h', (0, 0), -1), hole('h', (0, float('inf')), 1)]:
            with self.assertRaises(ValueError):
                check_clearances([], [bad])
        with self.assertRaises(ValueError):
            check_clearances([component('same'), component('same')], [])
        with self.assertRaises(ValueError):
            check_clearances([component(str(i)) for i in range(500)], [])

    def test_boundary_contact_is_collision(self):
        self.assertEqual(len(check_clearances([component('a'), component('b', (2, 0), z=(1, 2))], [])), 1)

    def test_translated_hole_contact_and_gap(self):
        part = component('a', center=(.5, 0), size=(.002, .002))
        self.assertEqual(len(check_clearances([part], [hole('h', (.501025, 0), .000025)])), 1)
        self.assertEqual(check_clearances([part], [hole('h', (.501025 + 1e-12, 0), .000025)]), [])

    def test_hole_gap_after_translation_along_edge(self):
        for swap in (False, True):
            for translation in (0, 2048, -2048):
                def point(normal, tangent):
                    return (tangent, normal) if swap else (normal, tangent)

                part = component('a', center=point(0, translation), size=(.002, .002))
                with self.subTest(swap=swap, translation=translation):
                    contact = hole('h', point(.001025, translation), .000025)
                    separated = hole('h', point(.001025 + 1e-12, translation), .000025)
                    self.assertEqual(len(check_clearances([part], [contact])), 1)
                    self.assertEqual(check_clearances([part], [separated]), [])

    def test_translation_along_separation_axis(self):
        for origin in (2048, -2048):
            for axis in (0, 1):
                def point(value):
                    return (value, 0) if axis == 0 else (0, value)

                a = component('a', point(origin), size=(.002, .002))
                for kind, offset in (('hole', .001025), ('rectangle', .002)):
                    contact = origin + offset
                    for position in (contact, math.nextafter(contact, math.inf), contact + 1e-12):
                        with self.subTest(origin=origin, axis=axis, kind=kind, position=position):
                            if kind == 'hole':
                                conflicts = check_clearances([a], [hole('h', point(position), .000025)])
                            else:
                                b = component('b', point(position), size=a['size'])
                                conflicts = check_clearances([a, b], [])
                            self.assertEqual(bool(conflicts), position == contact)

    def test_decimal_center_contact_and_gap(self):
        a = component('a', (.1, 0), size=(.3, .3))
        b = component('b', (.4, 0), size=a['size'])
        self.assertEqual(len(check_clearances([a, b], [])), 1)
        b['center'] = (math.nextafter(.4, math.inf), 0)
        self.assertEqual(check_clearances([a, b], []), [])

    def test_small_gaps_at_large_dimensions(self):
        a = component('a', size=(2000, 2000))
        b = component('b', (2000 + 1e-10, 0), size=a['size'])
        h = hole('h', (2000 + 1e-10, 0), 1000)
        self.assertEqual(check_clearances([a, b], []), [])
        self.assertEqual(check_clearances([a], [h]), [])

    def test_translated_height_gap(self):
        a = component('a', z=(2047, 2048))
        b = component('b', z=(2048 + 1e-12, 2049))
        self.assertEqual(check_clearances([a, b], []), [])

    def test_computed_height_contact_and_gap(self):
        a = component('a', z=(0, .3))
        b = component('b', z=(.1 + .2, 1))
        self.assertEqual(len(check_clearances([a, b], [])), 1)
        b['z'] = (.3 + 1e-13, 1)
        self.assertEqual(check_clearances([a, b], []), [])

    def test_translated_rectangle_contact_and_gap(self):
        a = component('a', center=(.5, 0), size=(.000001, .000001))
        b = component('b', center=(.500001, 0), size=(.000001, .000001))
        self.assertEqual(len(check_clearances([a, b], [])), 1)
        b['center'] = (.500001 + 1e-12, 0)
        self.assertEqual(check_clearances([a, b], []), [])


if __name__ == '__main__':
    unittest.main()
