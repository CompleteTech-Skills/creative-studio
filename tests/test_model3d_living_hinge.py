"""Acceptance checks for the independent living hinge flat pattern."""
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_living_hinge import LivingHingeSpec, living_hinge_pattern, to_dxf, to_svg


def read_svg(text):
    root = ET.fromstring(text)
    polygons = []
    for node in root.iter():
        if node.tag.rsplit('}', 1)[-1] == 'polygon':
            coords = [float(value) for value in node.attrib['points'].replace(',', ' ').split()]
            polygons.append(tuple(zip(coords[::2], coords[1::2])))
    return root, polygons


def read_dxf(text):
    lines = text.splitlines()
    if len(lines) % 2:
        raise ValueError('incomplete DXF record')
    records = [(int(lines[i]), lines[i + 1]) for i in range(0, len(lines), 2)]
    units = records[records.index((9, '$INSUNITS')) + 1]
    polygons = []
    active = None
    for code, value in records:
        if code == 0:
            if value == 'LWPOLYLINE':
                active = []
                polygons.append(active)
            else:
                active = None
        elif active is not None:
            active.append((code, value))
    parsed = []
    for entity in polygons:
        xs = [float(value) for code, value in entity if code == 10]
        ys = [float(value) for code, value in entity if code == 20]
        parsed.append(tuple(zip(xs, ys)))
    return units, polygons, parsed


class LivingHingeAcceptanceTests(unittest.TestCase):
    def spec(self, **overrides):
        values = dict(sheet_width_mm=40, sheet_height_mm=20, thickness_mm=2,
                      slot_length_mm=8, slot_width_mm=1, pitch_x_mm=10,
                      pitch_y_mm=4, web_mm=2, edge_allowance_mm=2,
                      material='polypropylene', allowable_strain=0.2)
        values.update(overrides)
        return LivingHingeSpec(**values)

    def test_svg_and_dxf_share_physical_staggered_slots_and_mm_units(self):
        pattern = living_hinge_pattern(self.spec())
        svg, svg_slots = read_svg(to_svg(pattern))
        units, entities, dxf_slots = read_dxf(to_dxf(pattern))
        self.assertEqual(units, (70, '4'))  # DXF INSUNITS: millimeters
        self.assertEqual(svg.attrib['width'], '40mm')
        self.assertEqual(svg.attrib['height'], '20mm')
        self.assertEqual(svg_slots, list(pattern.slots))
        self.assertEqual(dxf_slots, list(pattern.slots))
        self.assertEqual(len(entities), len(pattern.slots))
        self.assertTrue(all(int(next(v for c, v in e if c == 70)) & 1 for e in entities))
        rows = {}
        for slot in pattern.slots:
            xs, ys = [p[0] for p in slot], [p[1] for p in slot]
            self.assertAlmostEqual(max(xs) - min(xs), 8)
            self.assertAlmostEqual(max(ys) - min(ys), 1)
            self.assertGreaterEqual(min(xs), 2)
            self.assertLessEqual(max(xs), 38)
            self.assertGreaterEqual(min(ys), 2)
            self.assertLessEqual(max(ys), 18)
            rows.setdefault(round(min(ys), 8), []).append(min(xs))
        ordered = sorted(rows)
        self.assertGreaterEqual(len(ordered), 2)
        for low, high in zip(ordered, ordered[1:]):
            self.assertAlmostEqual(high - low, 4)
        first_x = min(rows[ordered[0]])
        second_x = min(rows[ordered[1]])
        self.assertAlmostEqual((second_x - first_x) % 10, 5)

    def test_radius_uses_documented_strain_model_and_limits(self):
        # epsilon = t / (2R + t), so R = t * (1/epsilon - 1) / 2.
        pattern = living_hinge_pattern(self.spec(thickness_mm=2, allowable_strain=0.2))
        self.assertAlmostEqual(pattern.minimum_bend_radius_mm, 4)
        self.assertEqual(living_hinge_pattern(self.spec(allowable_strain=1.0)).minimum_bend_radius_mm, 0)
        self.assertGreater(living_hinge_pattern(self.spec(allowable_strain=0.1)).minimum_bend_radius_mm,
                           pattern.minimum_bend_radius_mm)

    def test_validation_rejects_bad_material_geometry_and_path_explosion(self):
        invalid = [
            {'thickness_mm': 0}, {'slot_width_mm': 0}, {'pitch_x_mm': 0},
            {'edge_allowance_mm': -1}, {'allowable_strain': 0},
            {'allowable_strain': 1.1}, {'material': ''}, {'material': None},
            {'slot_length_mm': 40}, {'pitch_x_mm': 1, 'slot_length_mm': 8},
            {'sheet_width_mm': 1e9, 'sheet_height_mm': 1e9},
        ]
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValueError):
                living_hinge_pattern(self.spec(**change))

    def test_generation_is_reproducible(self):
        pattern_a = living_hinge_pattern(self.spec())
        pattern_b = living_hinge_pattern(self.spec())
        self.assertEqual(pattern_a, pattern_b)
        self.assertEqual(to_svg(pattern_a), to_svg(pattern_b))
        self.assertEqual(to_dxf(pattern_a), to_dxf(pattern_b))


if __name__ == '__main__':
    unittest.main()
