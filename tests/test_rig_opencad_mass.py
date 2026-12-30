"""Opt-in mass properties for the millimetre-based OpenCAD BOM."""
import csv
import io
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_bom import inventory, inventory_report, to_csv, to_json, to_markdown


def cube(name, size=10, offset=(0, 0, 0), material='steel'):
    x, y, z = offset
    vertices = [(x, y, z), (x + size, y, z), (x + size, y + size, z),
                (x, y + size, z), (x, y, z + size), (x + size, y, z + size),
                (x + size, y + size, z + size), (x, y + size, z + size)]
    triangles = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                 (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                 (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return {'name': name, 'material': material, 'vertices': vertices, 'triangles': triangles}


def part_rows(report):
    return report['parts']


class MassInventoryTests(unittest.TestCase):
    def mass_inventory(self, parts, densities=None):
        if densities is None:
            densities = {'steel': 7850, 'PLA': 1240}
        return inventory_report(parts, densities=densities)

    def test_density_free_inventory_preserves_legacy_rows(self):
        rows = inventory([cube('steel cube')])
        self.assertIsInstance(rows, list)
        self.assertEqual(set(rows[0]), {'material', 'bbox_mm', 'instance_names', 'quantity', 'part_name'})

    def test_steel_and_pla_cubes_use_explicit_density_units(self):
        report = self.mass_inventory([cube('steel', material='steel'), cube('plastic', material='PLA')])
        rows = {row['material']: row for row in part_rows(report)}
        self.assertAlmostEqual(rows['steel']['volume_cm3'], 1.0, places=10)
        self.assertAlmostEqual(rows['steel']['mass_g'], 7.85, places=10)
        self.assertAlmostEqual(rows['PLA']['volume_cm3'], 1.0, places=10)
        self.assertAlmostEqual(rows['PLA']['mass_g'], 1.24, places=10)
        self.assertAlmostEqual(report['assembly']['mass_g'], 9.09, places=12)
        self.assertEqual(report['assembly']['center_of_mass_mm'], [5.0, 5.0, 5.0])
        self.assertEqual(report['assembly']['status'], 'ok')

    def test_finely_sampled_cylinder_volume_within_point_one_percent(self):
        count, radius, height = 256, 20.0, 35.0
        ring0 = [(radius * math.cos(2 * math.pi * i / count),
                  radius * math.sin(2 * math.pi * i / count), 0.0) for i in range(count)]
        ring1 = [(x, y, height) for x, y, _ in ring0]
        vertices = ring0 + ring1 + [(0.0, 0.0, 0.0), (0.0, 0.0, height)]
        triangles = []
        for i in range(count):
            j = (i + 1) % count
            triangles.extend([(i, j, count + j), (i, count + j, count + i),
                              (2 * count, j, i),
                              (2 * count + 1, count + i, count + j)])
        solid = {'name': 'sampled cylinder', 'material': 'PLA', 'vertices': vertices,
                 'triangles': triangles}
        row, = part_rows(self.mass_inventory([solid]))
        expected_cm3 = math.pi * radius * radius * height / 1000
        self.assertLess(abs(row['volume_cm3'] - expected_cm3) / expected_cm3, 0.001)
        self.assertAlmostEqual(row['instance_properties'][0]['center_of_mass_mm'][2], height / 2, places=8)

    def test_translated_duplicate_hardware_groups_after_instance_measurements(self):
        hardware = [cube('bolt-a', size=2, offset=(1e9, -1e9, 2e9)),
                    cube('bolt-b', size=2, offset=(1e9 + 100, -1e9 + 20, 2e9 - 30))]
        report = self.mass_inventory(hardware)
        row, = part_rows(report)
        self.assertEqual(row['quantity'], 2)
        self.assertEqual(row['instance_names'], ['bolt-a', 'bolt-b'])
        self.assertAlmostEqual(row['volume_cm3'], 0.016, places=12)
        self.assertAlmostEqual(row['mass_g'], 0.1256, places=10)
        for actual, expected in zip(report['assembly']['center_of_mass_mm'],
                                    [1e9 + 51, -1e9 + 11, 2e9 - 14]):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_asymmetric_instance_centroids_are_mass_weighted(self):
        parts = [cube('light', size=10, offset=(0, 0, 0), material='PLA'),
                 cube('heavy', size=20, offset=(100, 0, 0), material='steel')]
        report = self.mass_inventory(parts)
        expected_x = (1.24 * 5 + 62.8 * 110) / (1.24 + 62.8)
        self.assertAlmostEqual(report['assembly']['center_of_mass_mm'][0], expected_x, places=10)
        expected_y = (1.24 * 5 + 62.8 * 10) / (1.24 + 62.8)
        self.assertAlmostEqual(report['assembly']['center_of_mass_mm'][1], expected_y, places=10)
        self.assertAlmostEqual(report['assembly']['center_of_mass_mm'][2], expected_y, places=10)

    def test_open_and_inconsistently_wound_shells_are_unavailable(self):
        open_part = cube('open')
        open_part['triangles'] = open_part['triangles'][:-1]
        flipped_part = cube('flipped')
        flipped_part['triangles'][0] = tuple(reversed(flipped_part['triangles'][0]))
        report = self.mass_inventory([open_part, flipped_part])
        self.assertEqual(report['assembly']['status'], 'incomplete')
        self.assertIsNone(report['assembly']['mass_g'])
        self.assertIsNone(report['assembly']['center_of_mass_mm'])
        for row in part_rows(report):
            self.assertIsNone(row['volume_cm3'])
            self.assertIsNone(row['mass_g'])
            self.assertTrue(row['status'])

    def test_missing_density_marks_incomplete_without_partial_totals(self):
        report = inventory_report([cube('known', material='steel'), cube('unknown', material='mystery')],
                                  densities={'steel': 7850})
        self.assertEqual(report['assembly']['status'], 'incomplete')
        self.assertIsNone(report['assembly']['mass_g'])
        self.assertIsNone(report['assembly']['center_of_mass_mm'])
        missing, = [row for row in part_rows(report) if row['material'] == 'mystery']
        self.assertIn('density', missing['status'].lower())
        self.assertIsNone(missing['mass_g'])

    def test_ambiguous_mesh_is_flagged_without_fabricated_measurements(self):
        ambiguous = cube('ambiguous')
        other = cube('other', offset=(30, 0, 0))
        ambiguous['vertices'].extend(other['vertices'])
        ambiguous['triangles'].extend([tuple(index + 8 for index in face)
                                       for face in other['triangles']])
        report = self.mass_inventory([ambiguous])
        self.assertEqual(report['assembly']['status'], 'incomplete')
        row, = part_rows(report)
        self.assertIsNone(row['volume_cm3'])
        self.assertTrue(row['status'])

    def test_mass_report_serializes_as_json_csv_and_markdown(self):
        report = self.mass_inventory([cube('sample')])
        self.assertEqual(json.loads(to_json(report)), report)
        parsed = list(csv.DictReader(io.StringIO(to_csv(report), newline='')))
        self.assertAlmostEqual(float(parsed[0]['volume_cm3']), 1.0, places=10)
        self.assertIn('mass_g', parsed[0])
        markdown = to_markdown(report)
        self.assertIn('Volume (cm³)', markdown)
        self.assertIn('Assembly center of mass (mm)', markdown)


if __name__ == '__main__':
    unittest.main()
