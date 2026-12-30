import json
import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from harness_drawing import make_nailboard


class HarnessNailboardTests(unittest.TestCase):
    def setUp(self):
        # The connector graph is a tree with one split at J2. Routed paths
        # include both planar and depth changes; the physical lengths are
        # intentionally different from the flat drawing distances.
        self.wires = [
            {'wire_id': 'W-A', 'from_connector': 'J1', 'to_connector': 'J2',
             'from_pin': 'A1', 'to_pin': 'B1', 'color': 'red/white',
             'bundle_diameter_mm': 8.0, 'heatshrink_label': 'Cabin <left> & aux',
             'path_m': [[0, 0, 0], [0.02, 0, 0], [0.02, 0, 0.01]]},
            {'wire_id': 'W-B', 'from_connector': 'J2', 'to_connector': 'J3',
             'from_pin': 'B2', 'to_pin': 'C1', 'color': 'blue',
             'bundle_diameter_mm': 5.5, 'heatshrink_label': 'sensor "west"',
             'path_m': [[0.02, 0, 0.01], [0.06, 0, 0.01]]},
            {'wire_id': 'W-C', 'from_connector': 'J2', 'to_connector': 'J4',
             'from_pin': 'B3', 'to_pin': 'D1', 'color': 'yellow/green',
             'bundle_diameter_mm': 3.0, 'heatshrink_label': 'branch #3',
             'path_m': [[0.02, 0, 0.01], [0.02, 0.03, 0.01], [0.02, 0.03, 0.04]]},
        ]

    def test_branch_svg_and_json_are_deterministic_and_measure_original_paths(self):
        first = make_nailboard(self.wires)
        second = make_nailboard(self.wires)
        self.assertEqual(first, second)
        self.assertIsInstance(first, dict)
        self.assertIn('svg', first)
        self.assertIn('cut_list', first)

        # The returned rows must remain ordinary strict JSON data, with the
        # same segment-summed lengths as the original XYZ samples.
        rows = json.loads(json.dumps(first['cut_list'], allow_nan=False))
        self.assertEqual([row['wire_id'] for row in rows], ['W-A', 'W-B', 'W-C'])
        expected = {
            wire['wire_id']: math.fsum(math.dist(a, b) for a, b in
                                       zip(wire['path_m'], wire['path_m'][1:])) * 1000
            for wire in self.wires
        }
        for row in rows:
            self.assertLessEqual(abs(row['cut_length_mm'] - expected[row['wire_id']]), 1.0)

        root = ET.fromstring(first['svg'])
        self.assertEqual(root.tag.rsplit('}', 1)[-1], 'svg')
        view_box = [float(value) for value in root.attrib['viewBox'].split()]
        self.assertEqual(len(view_box), 4)
        vx, vy, width, height = view_box
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)
        # Every text anchor stays inside the declared drawing bounds.
        text_nodes = []
        for node in root.iter():
            if node.tag.rsplit('}', 1)[-1] == 'text':
                x, y = float(node.attrib['x']), float(node.attrib['y'])
                self.assertGreaterEqual(x, vx)
                self.assertLessEqual(x, vx + width)
                self.assertGreaterEqual(y, vy)
                self.assertLessEqual(y, vy + height)
                text_nodes.append(''.join(node.itertext()))
        drawing_text = '\n'.join(text_nodes)
        for terminals in ('J1:A1 → J2:B1', 'J2:B2 → J3:C1', 'J2:B3 → J4:D1'):
            self.assertTrue(any(terminals in row for row in text_nodes), terminals)
        # Punctuation is preserved as text and properly escaped in XML.
        for label in ('Cabin <left> & aux', 'sensor "west"', 'branch #3'):
            self.assertIn(label, drawing_text)

    def test_cycle_is_rejected_as_unsupported_layout(self):
        cycle = [
            dict(self.wires[0]),
            dict(self.wires[1]),
            dict(self.wires[2]),
            {'wire_id': 'W-D', 'from_connector': 'J3', 'to_connector': 'J1',
             'from_pin': 'C2', 'to_pin': 'A2', 'color': 'black',
             'bundle_diameter_mm': 2.0, 'heatshrink_label': 'return',
             'path_m': [[0.06, 0, 0.01], [0, 0, 0]]},
        ]
        with self.assertRaises(ValueError):
            make_nailboard(cycle)

    def test_reused_connector_pin_is_rejected_as_ambiguous(self):
        ambiguous = [dict(wire) for wire in self.wires]
        ambiguous[2]['from_pin'] = 'B2'  # already used by W-B at J2
        with self.assertRaises(ValueError):
            make_nailboard(ambiguous)

    def test_xml_control_characters_in_ids_and_connectors_are_rejected(self):
        for key, value in (('wire_id', 'bad\x01id'),
                           ('from_connector', 'bad\x01connector')):
            with self.subTest(key=key):
                wires = [dict(wire) for wire in self.wires]
                wires[0][key] = value
                with self.assertRaises(ValueError):
                    make_nailboard(wires)

    def test_branch_layout_keeps_connectors_separate_at_each_depth(self):
        edges = [('00', '10'), ('00', '20'), ('10', '11'), ('10', '12'),
                 ('10', '13'), ('20', '21'), ('20', '22'), ('20', '23')]
        wires = [
            {'wire_id': f'W{index}', 'from_connector': start, 'to_connector': end,
             'from_pin': f'P{index}a', 'to_pin': f'P{index}b',
             'path_m': [[0, 0, 0], [0.01, 0, 0]]}
            for index, (start, end) in enumerate(edges)
        ]
        root = ET.fromstring(make_nailboard(wires)['svg'])
        positions_by_y = {}
        for node in root.iter():
            if node.tag.rsplit('}', 1)[-1] == 'circle':
                positions_by_y.setdefault(node.attrib['cy'], set()).add(node.attrib['cx'])
        self.assertEqual(sum(len(xs) for xs in positions_by_y.values()), len(edges) + 1)


if __name__ == '__main__':
    unittest.main()
