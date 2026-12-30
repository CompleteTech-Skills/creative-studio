import math
import unittest
import xml.etree.ElementTree as ET

from scripts.opencad_sheetmetal import (
    Bend, FlatPattern, Flange, SheetMetalSpec, unfold, to_dxf, to_svg,
)


def parse_dxf(text):
    """Read ASCII group-code pairs without relying on a DXF package."""
    lines = text.splitlines()
    if len(lines) % 2:
        raise ValueError('incomplete DXF group-code pair')
    pairs = []
    for index in range(0, len(lines), 2):
        try:
            code = int(lines[index].strip())
        except ValueError as exc:
            raise ValueError('invalid DXF group code') from exc
        pairs.append((code, lines[index + 1].strip()))
    return pairs


def dxf_sections(pairs):
    sections = {}
    current = None
    for index, (code, value) in enumerate(pairs):
        if (code, value) == (0, 'SECTION'):
            if index + 1 >= len(pairs) or pairs[index + 1][0] != 2:
                raise ValueError('section has no name')
            current = pairs[index + 1][1]
            sections[current] = []
        elif (code, value) == (0, 'ENDSEC'):
            current = None
        elif current is not None:
            sections[current].append((code, value))
    return sections


def dxf_entities(pairs):
    records = []
    active = None
    for code, value in dxf_sections(pairs)['ENTITIES']:
        if code == 0:
            if active is not None:
                records.append(active)
            active = {'type': value, 'groups': []}
        elif active is not None:
            active['groups'].append((code, value))
    if active is not None:
        records.append(active)
    return records


def group_values(entity, code):
    return [value for group, value in entity['groups'] if group == code]


def dxf_outline(entity):
    return [(float(x), float(y)) for x, y in
            zip(group_values(entity, 10), group_values(entity, 20))]


class SheetMetalTests(unittest.TestCase):
    def test_dxf_matches_unfold_and_svg_for_45_and_90_degree_bends(self):
        for angle, expected in ((45, 78.8423773972), (90, 75.9690260418)):
            with self.subTest(angle=angle):
                flat = unfold(SheetMetalSpec(2, 3, 10,
                    (Flange(40, angle, 'up'), Flange(40))))
                pairs = parse_dxf(to_dxf(flat))
                sections = dxf_sections(pairs)
                self.assertIn('HEADER', sections)
                header = sections['HEADER']
                self.assertIn((9, '$ACADVER'), header)
                version_i = header.index((9, '$ACADVER'))
                self.assertEqual(header[version_i + 1], (1, 'AC1015'))
                units_i = header.index((9, '$INSUNITS'))
                self.assertEqual(header[units_i + 1], (70, '4'))
                extmin_i = header.index((9, '$EXTMIN'))
                extmax_i = header.index((9, '$EXTMAX'))
                self.assertEqual((float(header[extmin_i + 1][1]),
                                  float(header[extmin_i + 2][1])), (0, 0))
                self.assertEqual((float(header[extmax_i + 1][1]),
                                  float(header[extmax_i + 2][1])),
                                 (flat.length_mm, flat.width_mm))

                entities = dxf_entities(pairs)
                cuts = [entity for entity in entities
                        if entity['type'] == 'LWPOLYLINE' and group_values(entity, 8) == ['CUT']]
                bends = [entity for entity in entities
                         if entity['type'] == 'LINE' and group_values(entity, 8) == ['BEND']]
                self.assertEqual(len(cuts), 1)
                self.assertEqual(len(bends), 1)
                self.assertEqual(len(entities), 2)
                cut = cuts[0]
                self.assertEqual(group_values(cut, 90), ['4'])
                self.assertEqual(int(group_values(cut, 70)[0]) & 1, 1)
                ring = dxf_outline(cut)
                self.assertEqual(len(ring), 4)
                self.assertEqual(ring, [(x, y) for x, y in flat.outline])
                self.assertAlmostEqual(max(x for x, _ in ring), expected, places=9)
                self.assertEqual(max(y for _, y in ring), 10)
                bend = bends[0]
                self.assertAlmostEqual(float(group_values(bend, 10)[0]), flat.bends[0].x_mm)
                self.assertEqual(float(group_values(bend, 20)[0]), 0)
                self.assertAlmostEqual(float(group_values(bend, 11)[0]), flat.bends[0].x_mm)
                self.assertEqual(float(group_values(bend, 21)[0]), 10)
                self.assertEqual(group_values(bend, 1001), ['HATCH_SHEETMETAL'])
                self.assertEqual(group_values(bend, 1000), ['up'])
                self.assertAlmostEqual(float(group_values(bend, 1040)[0]), angle)

                table = sections['TABLES']
                appid_i = table.index((0, 'APPID'))
                self.assertEqual(table[appid_i + 1], (2, 'HATCH_SHEETMETAL'))

                svg = ET.fromstring(to_svg(flat))
                svg_line = svg.find('.//{*}line')
                self.assertEqual(group_values(bend, 1000)[0],
                                 svg_line.attrib['data-direction'])
                self.assertEqual(float(group_values(bend, 1040)[0]),
                                 float(svg_line.attrib['data-angle-deg']))

    def test_dxf_multi_bend_fractional_dimensions_and_repeatability(self):
        spec = SheetMetalSpec(1.25, 2.5, 12.75,
            (Flange(30.5, 90, 'up'), Flange(25.25, 45, 'down'), Flange(20.75)),
            k_factor=0.5)
        flat = unfold(spec)
        first = to_dxf(flat)
        self.assertEqual(first, to_dxf(flat))
        entities = dxf_entities(parse_dxf(first))
        cuts = [entity for entity in entities if entity['type'] == 'LWPOLYLINE']
        bends = [entity for entity in entities if entity['type'] == 'LINE']
        self.assertEqual(len(cuts), 1)
        self.assertEqual(len(bends), 2)
        self.assertEqual(group_values(cuts[0], 8), ['CUT'])
        self.assertEqual(dxf_outline(cuts[0]), list(flat.outline))
        self.assertEqual([group_values(line, 1000)[0] for line in bends], ['up', 'down'])
        self.assertEqual([float(group_values(line, 1040)[0]) for line in bends], [90, 45])
        for entity, bend in zip(bends, flat.bends):
            self.assertAlmostEqual(float(group_values(entity, 10)[0]), bend.x_mm)
            self.assertAlmostEqual(float(group_values(entity, 11)[0]), bend.x_mm)
            self.assertEqual(float(group_values(entity, 21)[0]), spec.width_mm)

    def test_dxf_no_bend_pattern_has_only_closed_cut_polyline(self):
        flat = unfold(SheetMetalSpec(0.8, 1.2, 7.5, (Flange(22.25),)))
        entities = dxf_entities(parse_dxf(to_dxf(flat)))
        self.assertEqual([entity['type'] for entity in entities], ['LWPOLYLINE'])
        self.assertEqual(dxf_outline(entities[0]), list(flat.outline))
        self.assertEqual(int(group_values(entities[0], 70)[0]) & 1, 1)

    def test_dxf_rejects_malformed_and_nonfinite_patterns(self):
        valid = unfold(SheetMetalSpec(1, 2, 5,
            (Flange(20, 90, 'up'), Flange(20))))
        malformed = (
            FlatPattern(float('nan'), valid.width_mm, valid.outline, valid.bends),
            FlatPattern(valid.length_mm, float('inf'), valid.outline, valid.bends),
            FlatPattern(valid.length_mm, valid.width_mm,
                        ((0, 0), (valid.length_mm, 0), (valid.length_mm, float('nan')),
                         (0, valid.width_mm)), valid.bends),
            FlatPattern(valid.length_mm, valid.width_mm, valid.outline,
                        (Bend(float('inf'), 90, 'up', 2, 1, 3),)),
            FlatPattern(valid.length_mm, valid.width_mm, valid.outline,
                        (Bend(valid.bends[0].x_mm, 90, 'sideways', 2, 1, 3),)),
        )
        for pattern in malformed:
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                to_dxf(pattern)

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
