import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_bom import geometry_signature, inventory, to_csv, to_markdown


class DiscoveryTests(unittest.TestCase):
    def test_bom_runs_without_repository_on_import_path(self):
        # Exercise both the module import and the mock lookup in a fresh interpreter.
        result = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve()),
             "InventoryTests.test_ambiguous_search_is_bounded_before_permutations"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.vertices = [(0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4)]
        self.triangles = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]

    def part(self, name, vertices=None, triangles=None, material='steel'):
        return {'name': name, 'vertices': self.vertices if vertices is None else vertices,
                'triangles': self.triangles if triangles is None else triangles, 'material': material}

    def test_translated_and_reindexed_instances_group(self):
        copies = [self.part('bolt ' + str(i), [(x + i * 10, y - i, z + 2 * i)
                                               for x, y, z in self.vertices]) for i in range(4)]
        order = [2, 0, 3, 1]
        inverse = {old: new for new, old in enumerate(order)}
        copies[2]['vertices'] = [copies[2]['vertices'][i] for i in order]
        copies[2]['triangles'] = [tuple(inverse[i] for i in t[1:] + t[:1])
                                   for t in reversed(self.triangles)]
        rows = inventory(copies)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['quantity'], 4)
        self.assertEqual(rows[0]['instance_names'], ['bolt 0', 'bolt 1', 'bolt 2', 'bolt 3'])
        self.assertEqual(rows[0]['bbox_mm'], [2, 3, 4])
        json.dumps(rows, allow_nan=False)

    def test_material_scale_bounds_and_orientation(self):
        scaled = [(x * 2, y * 2, z * 2) for x, y, z in self.vertices]
        flipped = [tuple(reversed(self.triangles[0]))] + self.triangles[1:]
        changed = self.triangles[:-1]
        parts = [self.part('a'), self.part('b', material='PLA'), self.part('c', scaled),
                 self.part('d', triangles=flipped), self.part('e', triangles=changed)]
        self.assertEqual(len(inventory(parts)), 5)

    def test_duplicate_coordinates_keep_connectivity(self):
        vertices = [(0, 0, 0), (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        a = [(0, 2, 3), (0, 3, 4)]
        b = [(0, 2, 3), (1, 3, 4)]
        self.assertNotEqual(geometry_signature(vertices, a), geometry_signature(vertices, b))
        self.assertEqual(geometry_signature(vertices, a), geometry_signature(
            [vertices[i] for i in [1, 0, 2, 3, 4]], [(1, 2, 3), (1, 3, 4)]))

    def test_reindexed_split_rim_cylinder_groups(self):
        rim = [(round(10000 * math.cos(2 * math.pi * i / 32)),
                round(10000 * math.sin(2 * math.pi * i / 32))) for i in range(32)]
        vertices = [(x, y, z) for z in (0, 10) for _ in range(2) for x, y in rim]
        vertices += [(0, 0, 0), (0, 0, 10)]
        faces = []
        for i in range(32):
            j = (i + 1) % 32
            faces.extend([(i, j, 64 + j), (i, 64 + j, 64 + i),
                          (128, 32 + j, 32 + i), (129, 96 + i, 96 + j)])
        order = list(reversed(range(len(vertices))))
        inverse = {old: new for new, old in enumerate(order)}
        copy = [(vertices[i][0] + 20, vertices[i][1] - 10, vertices[i][2] + 5)
                for i in order]
        reindexed = [tuple(inverse[i] for i in face[1:] + face[:1])
                     for face in reversed(faces)]
        rows = inventory([self.part('a', vertices, faces), self.part('b', copy, reindexed)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['quantity'], 2)

    def test_ambiguous_search_is_bounded_before_permutations(self):
        with patch('opencad_bom.itertools.permutations') as permutations:
            with self.assertRaisesRegex(ValueError, 'canonicalization exceeds.*limit'):
                geometry_signature([(0, 0, 0)] * 9, [])
            permutations.assert_not_called()

    def test_large_integer_geometry_remains_distinct(self):
        a = [(0, 0, 0), (2**53, 0, 0), (0, 1, 0)]
        b = [(0, 0, 0), (2**53 + 1, 0, 0), (0, 1, 0)]
        self.assertNotEqual(geometry_signature(a, [(0, 1, 2)]),
                            geometry_signature(b, [(0, 1, 2)]))

    def test_formats_escape_labels(self):
        rows = inventory([self.part('bolt, "A" |\nline', material='steel | grade\n2')])
        parsed = list(csv.DictReader(io.StringIO(to_csv(rows), newline='')))
        self.assertEqual(json.loads(parsed[0]['instance_names']), ['bolt, "A" |\nline'])
        self.assertEqual(parsed[0]['material'], 'steel | grade\n2')
        markdown = to_markdown(rows)
        self.assertIn(r'steel \| grade<br>2', markdown)
        self.assertIn(r'bolt, "A" \|<br>line', markdown)
        self.assertIn(r'\*label\*', to_markdown(inventory([self.part('*label*')])))

    def test_markdown_escapes_tildes_in_all_labels(self):
        rows = inventory([self.part('~~bolt~~', material='~~steel~~')])
        self.assertEqual(to_markdown(rows).splitlines()[-1],
                         r'| \~\~bolt\~\~ | \~\~steel\~\~ | 1 | 2 × 3 × 4 | \~\~bolt\~\~ |')

    def test_csv_preserves_lone_carriage_returns(self):
        name = 'bolt\rA'
        material = 'steel\rgrade'
        rows = inventory([self.part(name, material=material)])
        csv_text = to_csv(rows)
        self.assertTrue(csv_text.endswith('\r\n'))
        reader = csv.DictReader(io.StringIO(csv_text, newline=''))
        self.assertEqual(list(reader), [{
            'part_name': name, 'material': material, 'quantity': '1',
            'bbox_mm': '[2, 3, 4]', 'instance_names': json.dumps([name]),
        }])

    def test_invalid_meshes_rejected(self):
        for vertices, triangles in [([], []), (self.vertices, [(0, 1, 9)]),
                                    ([(float('nan'), 0, 0)], []),
                                    (self.vertices, [(0, 1, -1)])]:
            with self.subTest(vertices=vertices, triangles=triangles), self.assertRaises(ValueError):
                geometry_signature(vertices, triangles)


if __name__ == '__main__':
    unittest.main()
