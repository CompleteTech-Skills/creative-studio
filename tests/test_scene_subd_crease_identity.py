import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_errors import RigError
import subd_retopo_contracts as contracts


def surface_request():
    return dict(
        schema_version=1,
        kind='subd-surface-spec',
        level=2,
        vertex_creases=[dict(vertex=3, weight=0.75)],
        edge_creases=[dict(vertices=[0, 1], weight=0.5)],
        uv_boundary='edge_and_corner',
        max_output_polygons=100000,
    )


class SceneSubdCreaseIdentityTests(unittest.TestCase):
    def assert_rejected_unchanged(self, request, code, asset):
        original = copy.deepcopy(request)
        failures = []
        for _ in range(2):
            with self.assertRaises(RigError) as caught:
                contracts.validate_contract(request)
            failures.append((caught.exception.report['code'], caught.exception.report['asset']))
            self.assertEqual(request, original)
        self.assertEqual(failures, [(code, asset)] * 2)

    def test_valid_distinct_creases_and_adjacent_edges_are_unchanged_and_deterministic(self):
        request = surface_request()
        request['vertex_creases'].append(dict(vertex=4, weight=0.75))
        request['edge_creases'] = [
            dict(vertices=[0, 1], weight=0.5),
            dict(vertices=[1, 2], weight=0.25),
        ]
        original = copy.deepcopy(request)
        first = contracts.validate_contract(request)
        self.assertEqual(request, original)
        self.assertEqual(first, original)
        second = contracts.validate_contract(request)
        self.assertEqual(request, original)
        self.assertEqual(second, first)

    def test_duplicate_vertex_crease_reports_second_index(self):
        request = surface_request()
        request['vertex_creases'].append(dict(vertex=3, weight=0.25))
        self.assert_rejected_unchanged(request, 'SUBD_DUPLICATE', '/vertex_creases/1')

    def test_reversed_undirected_edge_reports_second_index(self):
        request = surface_request()
        request['edge_creases'].append(dict(vertices=[1, 0], weight=0.25))
        self.assert_rejected_unchanged(request, 'SUBD_EDGE', '/edge_creases/1')

    def test_equal_edge_endpoints_report_offending_index(self):
        request = surface_request()
        request['edge_creases'].append(dict(vertices=[4, 4], weight=0.25))
        self.assert_rejected_unchanged(request, 'SUBD_EDGE', '/edge_creases/1')


if __name__ == '__main__':
    unittest.main()
