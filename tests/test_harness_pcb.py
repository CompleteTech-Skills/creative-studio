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

    def test_nearly_parallel_long_edges(self):
        a = component('a', size=(.2, .002), angle=.8)
        # Each center gives about 1.5e-18 m of overlap on a's short axis.
        # The last rotation also loses precision when subtracting angles.
        for angle, size, y in (
                (.801, a['size'], .0014630837296639428),
                (2.3717963267948967, (.002, .2), .0014630837296639501),
                (3.9425926535897933, a['size'], .0014630837296639415)):
            for shift in (0, 1e-17):
                center = (-.001506447420255047, y + shift)
                b = component('b', center, size, angle)
                with self.subTest(angle=angle, shift=shift):
                    self.assertEqual(bool(check_clearances([a, b], [])), shift == 0)

    def test_quarter_turn_long_edge_contact_and_gap(self):
        for turns in (1, -1, 2, 3, 4, 11):
            part = component('a', size=(.2, .002), angle=turns * (math.pi / 2))
            for tangent in (-.09, .09):
                for gap in (0, 8 * math.ulp(.002)):
                    normal = -(.002 + gap)
                    center = (normal, tangent) if turns % 2 else (tangent, normal)
                    with self.subTest(turns=turns, tangent=tangent, gap=gap, kind='hole'):
                        h = hole('h', center, .001)
                        self.assertEqual(bool(check_clearances([part], [h])), gap == 0)
                    with self.subTest(turns=turns, tangent=tangent, gap=gap, kind='rectangle'):
                        b = component('b', center, (.002, .002))
                        self.assertEqual(bool(check_clearances([part, b], [])), gap == 0)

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

    def test_independently_rounded_dimensions(self):
        # The last contact needs the rounding allowance of the larger radius.
        for width, other, distance in ((.036, .006, .021), (.006, .036, .021),
                                       (.018, .052, .035)):
            a = component('a', size=(width, width))
            for contact in (distance, -distance):
                beyond = math.nextafter(contact, math.copysign(math.inf, contact))
                for position in (contact, beyond):
                    for center in ((position, 0), (0, position)):
                        b = component('b', center, size=(other, other))
                        h = hole('h', center, other / 2)
                        with self.subTest(width=width, center=center, kind='rectangle'):
                            self.assertEqual(bool(check_clearances([a, b], [])), position == contact)
                        with self.subTest(width=width, center=center, kind='hole'):
                            self.assertEqual(bool(check_clearances([a], [h])), position == contact)

    def test_independently_rounded_centers(self):
        for axis in (0, 1):
            def point(value):
                return (value, 0) if axis == 0 else (0, value)

            a = component('a', point(.018), size=(.003, .003))
            for position in (.021, math.nextafter(.021, math.inf)):
                b = component('b', point(position), size=a['size'])
                h = hole('h', point(position), .0015)
                with self.subTest(axis=axis, position=position, kind='rectangle'):
                    self.assertEqual(bool(check_clearances([a, b], [])), position == .021)
                with self.subTest(axis=axis, position=position, kind='hole'):
                    self.assertEqual(bool(check_clearances([a], [h])), position == .021)

    def test_rotated_corner_translation(self):
        for origin in (0, 32768, -32768, 32768.25):
            part = component('a', (origin, 0), (.002, .002), math.pi / 4)
            for gap in (0, 1e-12):
                center = (math.nextafter(origin, math.inf), .0024142135623730953 + gap)
                with self.subTest(origin=origin, gap=gap, kind='hole'):
                    h = hole('h', center, .001)
                    self.assertEqual(bool(check_clearances([part], [h])), gap == 0)
                with self.subTest(origin=origin, gap=gap, kind='rectangle'):
                    b = component('b', (origin, .0015 * math.sqrt(2) + gap),
                                  (.001, .001), math.pi / 4)
                    self.assertEqual(bool(check_clearances([part, b], [])), gap == 0)

    def test_oblique_hole_near_rotated_corner(self):
        # Neither world axis separates these shapes. Only a tenth of the
        # X rounding error projects onto the direction of separation.
        for origin in (0, 32768):
            part = component('a', (origin, 0), (.002, .002), math.pi / 4)
            for gap in (0, 1e-12):
                center = (origin + .0001, .001 * (math.sqrt(2) + math.sqrt(.99)) + gap)
                with self.subTest(origin=origin, gap=gap):
                    h = hole('h', center, .001)
                    self.assertEqual(bool(check_clearances([part], [h])), gap == 0)

    def test_translated_rotated_rectangle_tips(self):
        origin = 32768
        # Offset the top vertex by one X step to align it with the lower
        # vertex of the square. No horizontal motion can close a Y gap.
        width = .002 + math.sqrt(8) * math.ulp(origin)
        a = component('a', (origin, 0), (width, .002), math.pi / 4)
        contact = (width + .006) / math.sqrt(8)
        for gap in (0, 1e-12):
            center = (math.nextafter(origin, math.inf), contact + gap)
            b = component('b', center, (.002, .002), math.pi / 4)
            with self.subTest(gap=gap):
                self.assertEqual(bool(check_clearances([a, b], [])), gap == 0)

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
