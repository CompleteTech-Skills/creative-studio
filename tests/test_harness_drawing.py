import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from harness_drawing import make_cut_list, check_tension


class HarnessDrawingTests(unittest.TestCase):
    def test_discovery_without_checkout_root_on_path(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys, unittest; "
            "sys.path.insert(0, sys.argv[1]); "
            "loader = unittest.TestLoader(); "
            "loader.discover(sys.argv[2], pattern='test_harness_drawing.py'); "
            "assert not loader.errors, loader.errors"
        )
        result = subprocess.run(
            [sys.executable, '-I', '-c', code, str(root / 'scripts'), str(root / 'tests')],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def setUp(self):
        self.wires = [
            {'wire_id': 'W1', 'from_connector': 'J1', 'to_connector': 'J2',
             'path_m': [[0, 0, 0], [0, 1, 0], [0.0004, 1, 0], [0.0004, 0, 0]]},
            {'wire_id': 'W2', 'from_connector': 'J2', 'to_connector': 'J3',
             'path_m': [[0, 0, 0], [1.02, 0, 0]]},
        ]

    def test_cut_list_uses_segment_lengths_and_preserves_identity(self):
        result = make_cut_list(self.wires)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual([(w['wire_id'], w['from_connector'], w['to_connector']) for w in result],
                         [('W1', 'J1', 'J2'), ('W2', 'J2', 'J3')])
        self.assertAlmostEqual(result[0]['cut_length_mm'], 2000.4, places=6)
        self.assertLess(abs(result[0]['cut_length_mm'] / 1000 - 2.0004), 0.001)

    def test_both_poses_and_exact_margin(self):
        poses = {
            'closed': {'W1': [[0, 0, 0], [0.1, 0, 0]], 'W2': [[0, 0, 0], [1, 0, 0]]},
            'open': {'W1': [[0, 0, 0], [2, 0, 0]], 'W2': [[0, 0, 0], [1, 0, 0]]},
        }
        result = check_tension(self.wires, poses)
        self.assertEqual([(x['wire_id'], x['pose']) for x in result], [('W1', 'open')])
        self.assertGreater(result[0]['required_length_m'], result[0]['routed_length_m'])
        json.dumps(result, allow_nan=False)

    def test_rounded_margin_accepts_equality_and_reports_short_wire(self):
        for start, cut, chord in [(0, 0.102, 0.1), (2, 2.102, 2.1), (0, 1.02, 1)]:
            with self.subTest(start=start, cut=cut):
                origin = [start, 0, 0]
                wires = [
                    dict(self.wires[0], path_m=[origin, [cut, 0, 0]]),
                    dict(self.wires[1], path_m=[origin, [math.nextafter(cut, 0.0), 0, 0]]),
                ]
                endpoints = {wire['wire_id']: [origin, [chord, 0, 0]] for wire in wires}
                failures = check_tension(wires, {'closed': endpoints, 'open': endpoints})
                json.dumps(failures, allow_nan=False)
                self.assertEqual([(row['wire_id'], row['pose']) for row in failures],
                                 [('W2', 'closed'), ('W2', 'open')])

    def test_translated_diagonal_segments_at_margin(self):
        origin = [1, 1, 0]
        path = [origin, [1.051, 1.051, 0], [1.102, 1, 0]]
        # Both legs have length 0.051 * sqrt(2).
        wire = dict(self.wires[0], path_m=path)
        endpoints = {'W1': [origin, [1.1, 1.1, 0]]}
        self.assertEqual(check_tension([wire], {'closed': endpoints, 'open': endpoints}), [])

    def test_invalid_coordinates_and_missing_pose_data(self):
        for point in ([0, 0], [0, 0, math.nan], [0, math.inf, 0], [0, '1', 0], [True, 0, 0]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                make_cut_list([dict(self.wires[0], path_m=[[0, 0, 0], point])])
            with self.subTest(endpoint=point), self.assertRaises(ValueError):
                check_tension(self.wires[:1], {'a': {'W1': [[0, 0, 0], point]}, 'b': {'W1': [[0, 0, 0], [0, 0, 0]]}})
        with self.assertRaises(ValueError):
            check_tension(self.wires, {'a': {'W1': [[0, 0, 0], [0, 0, 0]]}, 'b': {}})
        with self.assertRaises(ValueError):
            make_cut_list([self.wires[0], self.wires[0]])


if __name__ == '__main__':
    unittest.main()
