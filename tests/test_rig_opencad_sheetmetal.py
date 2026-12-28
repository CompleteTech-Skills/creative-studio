import math
import unittest
import xml.etree.ElementTree as ET

from scripts.opencad_sheetmetal import Flange, SheetMetalSpec, unfold, to_svg


class SheetMetalTests(unittest.TestCase):
    def test_single_bends_against_independent_lengths(self):
        for angle, expected in ((45, 78.8423773972), (90, 75.9690260418)):
            with self.subTest(angle=angle):
                spec = SheetMetalSpec(2, 3, 10, (Flange(40, angle, 'up'), Flange(40)))
                flat = unfold(spec)
                self.assertAlmostEqual(flat.length_mm, expected, delta=0.01)
                self.assertAlmostEqual(flat.bends[0].x_mm, expected / 2)
                self.assertEqual(flat.bends[0].direction, 'up')
                self.assertEqual(flat.outline, ((0, 0), (flat.length_mm, 0),
                                                (flat.length_mm, 10), (0, 10)))

    def test_multiple_opposing_bends_and_svg(self):
        spec = SheetMetalSpec(1, 2, 12, (Flange(30, 90, 'up'),
                  Flange(25, 45, 'down'), Flange(20)), k_factor=0.5)
        flat = unfold(spec)
        setback90 = 3
        setback45 = 3 * math.tan(math.pi / 8)
        allowance90 = math.pi * 2.5 / 2
        allowance45 = math.pi * 2.5 / 4
        expected = 75 - 2 * (setback90 + setback45) + allowance90 + allowance45
        self.assertAlmostEqual(flat.length_mm, expected, places=10)
        self.assertAlmostEqual(flat.bends[0].x_mm, 30 - setback90 + allowance90 / 2)
        self.assertAlmostEqual(flat.bends[1].x_mm, 30 - setback90 + allowance90 +
                               25 - setback90 - setback45 + allowance45 / 2)
        root = ET.fromstring(to_svg(flat))
        self.assertEqual(float(root.attrib['width'][:-2]), flat.length_mm)
        self.assertEqual(float(root.attrib['height'][:-2]), 12)
        ns = {'s': 'http://www.w3.org/2000/svg'}
        self.assertEqual(len(root.findall("s:g[@id='cut']/s:polygon", ns)), 1)
        lines = root.findall("s:g[@id='bend']/s:line", ns)
        self.assertEqual([line.attrib['data-direction'] for line in lines], ['up', 'down'])
        for line, bend in zip(lines, flat.bends):
            self.assertAlmostEqual(float(line.attrib['x1']), bend.x_mm, places=5)
            self.assertEqual(line.attrib['y1'], '0')
            self.assertEqual(float(line.attrib['y2']), 12)

    def test_svg_uses_plain_numbers_for_numeric_subclasses(self):
        class WrappedFloat(float):
            def __repr__(self):
                return f'WrappedFloat({float(self)})'

        class WrappedInt(int):
            def __repr__(self):
                return f'WrappedInt({int(self)})'

        for width, expected in ((WrappedFloat(12.5), '12.5'),
                                (WrappedInt(2**53 + 1), '9007199254740993')):
            with self.subTest(width=width):
                flanges = (Flange(20, WrappedInt(90), 'up'), Flange(20))
                flat = unfold(SheetMetalSpec(1, 0, width, flanges))
                root = ET.fromstring(to_svg(flat))
                self.assertEqual(root.get('height'), expected + 'mm')
                self.assertEqual(root.get('viewBox').split()[3], expected)
                points = root.find('.//{*}polygon').get('points').split()
                self.assertEqual([p.split(',')[1] for p in points], ['0', '0', expected, expected])
                line = root.find('.//{*}line')
                self.assertEqual(line.get('y2'), expected)
                self.assertEqual(line.get('data-angle-deg'), '90')

    def test_svg_preserves_small_dimensions_and_near_edge_bends(self):
        ns = {'s': 'http://www.w3.org/2000/svg'}
        for width in (5, 1e-7):
            with self.subTest(width=width):
                flat = unfold(SheetMetalSpec(1, 0, width,
                    (Flange(1.0000001, 90, 'up'), Flange(20)), k_factor=0))
                root = ET.fromstring(to_svg(flat))
                polygon = root.find("s:g[@id='cut']/s:polygon", ns)
                points = [tuple(map(float, point.split(',')))
                          for point in polygon.attrib['points'].split()]
                line = root.find("s:g[@id='bend']/s:line", ns)
                x = float(line.attrib['x1'])
                self.assertLess(points[0][0], x)
                self.assertLess(x, points[1][0])
                self.assertEqual(x, flat.bends[0].x_mm)
                self.assertEqual(points[2][1], width)
                self.assertEqual(float(line.attrib['y2']), width)
                self.assertEqual(float(root.attrib['height'][:-2]), width)
                self.assertEqual(float(root.attrib['viewBox'].split()[3]), width)

    def test_rejects_bends_rounded_onto_edge_or_each_other(self):
        # Each straight clears the setback tolerance but can disappear
        # when added to the accumulated length with zero bend allowance.
        for tail in ((Flange(0.10000000000015),),
                     (Flange(0.2000000000003, 90, 'down'), Flange(10))):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                unfold(SheetMetalSpec(0.1, 0, 5, (Flange(6000, 90, 'up'), *tail),
                                      k_factor=0))

    def test_invalid_inputs(self):
        valid = (Flange(20, 90, 'up'), Flange(20))
        bad = [SheetMetalSpec(0, 2, 5, valid), SheetMetalSpec(1, -1, 5, valid),
               SheetMetalSpec(1, 2, 0, valid), SheetMetalSpec(1, 2, 5, valid, -0.1),
               SheetMetalSpec(1, 2, 5, valid, 1.1),
               SheetMetalSpec(float('nan'), 2, 5, valid),
               SheetMetalSpec(1, float('inf'), 5, valid),
               SheetMetalSpec(1, 2, 5, (Flange(20, 0, 'up'), Flange(20))),
               SheetMetalSpec(1, 2, 5, (Flange(20, 180, 'up'), Flange(20))),
               SheetMetalSpec(1, 2, 5, (Flange(20, float('nan'), 'up'), Flange(20))),
               SheetMetalSpec(1, 2, 5, (Flange(20, 90, 'sideways'), Flange(20))),
               SheetMetalSpec(1, 2, 5, (Flange(2, 90, 'up'), Flange(20))),
               SheetMetalSpec(1, 2, 5, (Flange(20, 90, 'up'), Flange(5, 90, 'down'), Flange(20))),
               SheetMetalSpec(1, 2, 5, (Flange(20, 90, 'up'),)),
               SheetMetalSpec(1, 2, 5, (Flange(float('inf')),)),
               SheetMetalSpec(1, 2, 5, ())]
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                unfold(spec)

    def test_unbent_strip(self):
        flat = unfold(SheetMetalSpec(1, 0, 3, (Flange(20),)))
        self.assertEqual(flat.length_mm, 20)
        self.assertEqual(flat.bends, ())

    def test_setbacks_must_leave_straight_material(self):
        for scale in (1e-6, 1, 1e6):
            for location in ('first', 'middle', 'last'):
                for extra, valid in ((0, False), (1e-8, True)):
                    with self.subTest(scale=scale, location=location, extra=extra):
                        end = 3 * scale * (1 + extra)
                        middle = 6 * scale * (1 + extra)
                        flanges = (
                            Flange(end if location == 'first' else 20 * scale, 90, 'up'),
                            Flange(middle if location == 'middle' else 20 * scale, 90, 'down'),
                            Flange(end if location == 'last' else 20 * scale),
                        )
                        spec = SheetMetalSpec(scale, 2 * scale, 5 * scale, flanges)
                        if valid:
                            self.assertGreater(unfold(spec).length_mm, 0)
                        else:
                            with self.assertRaises(ValueError):
                                unfold(spec)


if __name__ == '__main__':
    unittest.main()
