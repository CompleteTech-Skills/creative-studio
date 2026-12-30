"""Board-local harness collision and clearance checks."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import harness_clearance
from harness_clearance import check_clearance


def wire(wire_id, path, radius=0.0):
    return {'wire_id': wire_id, 'frame': 'board_local_m', 'path_m': path,
            'radius_m': radius}


def pair_report(reports, first, second):
    key = {first, second}
    return next(item for item in reports if set(item['wire_ids']) == key)


class HarnessClearanceTests(unittest.TestCase):
    def test_documentation_matches_intersection_and_warning_statuses(self):
        module_doc = ' '.join(harness_clearance.__doc__.split())
        function_doc = ' '.join(check_clearance.__doc__.split())
        self.assertIn('centerlines touch or cross', module_doc)
        self.assertIn("two circular bundles' radii overlap", module_doc)
        self.assertIn('ribbon envelope overlaps', module_doc)
        self.assertIn('warning', function_doc)
        self.assertIn('envelope overlap is reported as a warning', function_doc)

    def test_crossing_inside_segments_with_distant_endpoints(self):
        reports = check_clearance([
            wire('east-west', [(-2, 0, 0), (2, 0, 0)], .05),
            wire('north-south', [(0, -2, 0), (0, 2, 0)], .05),
        ], required_clearance_m=.1)
        crossing = pair_report(reports, 'east-west', 'north-south')
        self.assertEqual(crossing['status'], 'intersection')
        self.assertEqual(crossing['segments'], [0, 0])
        self.assertAlmostEqual(crossing['min_separation_m'], 0)
        self.assertAlmostEqual(crossing['required_clearance_m'], .1)

    def test_parallel_runs_report_separation_and_clearance(self):
        reports = check_clearance([
            wire('lower', [(0, 0, 0), (2, 0, 0)], .05),
            wire('upper', [(0, .5, 0), (2, .5, 0)], .05),
        ], required_clearance_m=.2)
        parallel = pair_report(reports, 'lower', 'upper')
        self.assertEqual(parallel['status'], 'clear')
        self.assertAlmostEqual(parallel['min_separation_m'], .5)
        self.assertAlmostEqual(parallel['required_clearance_m'], .2)

    def test_vertical_overpass_is_not_a_planar_collision(self):
        reports = check_clearance([
            wire('flat', [(-1, 0, 0), (1, 0, 0)], .05),
            wire('overpass', [(0, -1, .4), (0, 1, .4)], .05),
        ], required_clearance_m=.1)
        overpass = pair_report(reports, 'flat', 'overpass')
        self.assertEqual(overpass['status'], 'clear')
        self.assertAlmostEqual(overpass['min_separation_m'], .4)

    def test_exact_surface_contact_is_intersection(self):
        reports = check_clearance([
            wire('a', [(0, 0, 0), (1, 0, 0)], .1),
            wire('b', [(0, .2, 0), (1, .2, 0)], .1),
        ], required_clearance_m=0)
        contact = pair_report(reports, 'a', 'b')
        self.assertEqual(contact['status'], 'intersection')
        self.assertAlmostEqual(contact['min_separation_m'], .2)

    def test_repeated_points_in_both_wires_report_clearance(self):
        reports = check_clearance([
            wire('a', [(0, 0, 0), (0, 0, 0), (1, 0, 0)], .01),
            wire('b', [(0, 1, 0), (0, 1, 0), (1, 1, 0)], .01),
        ])
        repeated = next(item for item in reports
                        if item['segments'] == [0, 0])
        self.assertEqual(repeated['status'], 'clear')
        self.assertAlmostEqual(repeated['min_separation_m'], 1)

    def test_oriented_flat_ribbon_width_affects_collision_envelope(self):
        ribbon = {'wire_id': 'ribbon', 'frame': 'board_local_m',
                  'path_m': [(0, 0, 0), (2, 0, 0)],
                  # width_axis is a board-local hint projected perpendicular to each segment.
                  'ribbon': {'width_m': 1.0, 'thickness_m': .02,
                             'width_axis': (0, 1, 0)}}
        nearby = wire('nearby', [(0, .4, 0), (2, .4, 0)], .01)
        reports = check_clearance([ribbon, nearby], required_clearance_m=.05)
        contact = pair_report(reports, 'ribbon', 'nearby')
        self.assertAlmostEqual(contact['min_separation_m'], .4)
        self.assertEqual(contact['status'], 'warning')

    def test_parallel_ribbons_do_not_count_circumradius_twice(self):
        def ribbon(wire_id, z):
            return {'wire_id': wire_id, 'frame': 'board_local_m',
                    'path_m': [(0, 0, z), (2, 0, z)],
                    'ribbon': {'width_m': 1.0, 'thickness_m': .02,
                               'width_axis': (0, 1, 0)}}

        reports = check_clearance([ribbon('lower', 0), ribbon('upper', .4)],
                                  required_clearance_m=.05)
        parallel = pair_report(reports, 'lower', 'upper')
        self.assertAlmostEqual(parallel['min_separation_m'], .4)
        self.assertEqual(parallel['status'], 'clear')

    def test_result_order_is_independent_of_run_order(self):
        a = wire('a', [(-1, 0, 0), (1, 0, 0)], .1)
        b = wire('b', [(0, -.5, 0), (0, .5, 0)], .1)
        c = wire('c', [(-1, 1, 0), (1, 1, 0)], .1)
        forward = check_clearance([a, b, c], required_clearance_m=.1)
        reverse = check_clearance([c, b, a], required_clearance_m=.1)
        self.assertEqual(forward, reverse)

    def test_pair_budget_failure_is_explicit(self):
        runs = [wire(str(i), [(0, i, 0), (1, i, 0)]) for i in range(3)]
        with self.assertRaises(ValueError):
            check_clearance(runs, required_clearance_m=0, max_pairs=2)

    def test_invalid_dimensions_frames_and_nonfinite_positions(self):
        valid = wire('a', [(0, 0, 0), (1, 0, 0)])
        for bad in (float('nan'), -1):
            with self.subTest(radius=bad), self.assertRaises(ValueError):
                check_clearance([wire('a', [(0, 0, 0), (1, 0, 0)], bad),
                                 wire('b', [(0, 1, 0), (1, 1, 0)])])
        with self.assertRaises(ValueError):
            check_clearance([valid, {**wire('b', [(0, 1, 0), (1, 1, 0)]),
                                     'frame': 'world'}])
        with self.assertRaises(ValueError):
            check_clearance([valid, wire('b', [(0, float('inf'), 0), (1, 1, 0)])])
        bad_ribbon = {'wire_id': 'b', 'frame': 'board_local_m',
                      'path_m': [(0, 1, 0), (1, 1, 0)],
                      'ribbon': {'width_m': 1, 'thickness_m': 0,
                                 'width_axis': (1, 0, 0)}}
        with self.assertRaises(ValueError):
            check_clearance([valid, bad_ribbon])


if __name__ == '__main__':
    unittest.main()
