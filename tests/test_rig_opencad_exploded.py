import itertools
import math
import unittest
import sys
import subprocess
from fractions import Fraction
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import opencad_exploded
from opencad_exploded import explode


class ExplodedTests(unittest.TestCase):
    def fixture(self):
        return [
            {'id': 'bracket', 'bounds': [[-2, -2, -1], [2, 2, 1]]},
            {'id': 'pin', 'bounds': [[-0.5, -0.5, -2], [0.5, 0.5, 2]], 'axis': [0, 0, 1]},
            {'id': 'collar', 'bounds': [[-1, -1, -0.5], [1, 1, 0.5]]},
        ]

    def test_bracket_pin_collar_and_factors(self):
        parts = self.fixture()
        assembled = explode(parts, factor=0)
        full = explode(parts)
        half = explode(parts, factor=0.5)
        self.assertEqual(assembled['unresolved'], [])
        self.assertEqual(full['unresolved'], [])
        for a, b in itertools.combinations(parts, 2):
            ao, bo = full['offsets'][a['id']], full['offsets'][b['id']]
            self.assertTrue(any(a['bounds'][1][i] + ao[i] < b['bounds'][0][i] + bo[i] or
                                b['bounds'][1][i] + bo[i] < a['bounds'][0][i] + ao[i]
                                for i in range(3)))
        self.assertGreater(full['offsets']['pin'][2], 0)
        self.assertEqual(full['offsets']['pin'][:2], [0, 0])
        for part in parts:
            key = part['id']
            center = [(a + b) / 2 for a, b in zip(*part['bounds'])]
            self.assertEqual(assembled['offsets'][key], [0, 0, 0])
            self.assertEqual(assembled['leaders'][key], {'start': center, 'end': center})
            self.assertEqual(full['leaders'][key]['start'], center)
            self.assertEqual(full['leaders'][key]['end'], [a + b for a, b in zip(center, full['offsets'][key])])
            self.assertEqual(half['offsets'][key], [x * 0.5 for x in full['offsets'][key]])
        self.assertEqual(full, explode(parts))
        self.assertEqual(half, explode(parts, factor=0.5))

    def test_nested_group_carries_children(self):
        parts = [
            {'id': 'obstacle', 'bounds': [[-2, -2, -2], [2, 2, 2]]},
            {'id': 'group', 'bounds': [[-1, -1, -1], [1, 1, 1]], 'axis': [1, 0, 0]},
            {'id': 'a', 'parent': 'group', 'bounds': [[-1, -1, -1], [0, 1, 1]]},
            {'id': 'b', 'parent': 'group', 'bounds': [[0, -1, -1], [1, 1, 1]]},
        ]
        result = explode(parts)
        self.assertEqual(result['unresolved'], [])
        self.assertEqual(result['offsets']['a'], result['offsets']['group'])
        self.assertEqual(result['offsets']['b'], result['offsets']['group'])
        self.assertGreater(result['offsets']['group'][0], 0)

    def test_nested_expansion_and_limit(self):
        parts = self.fixture() + [
            {'id': 'child1', 'parent': 'collar', 'bounds': [[-1, -1, -1], [1, 1, 1]]},
            {'id': 'child2', 'parent': 'collar', 'bounds': [[-1, -1, -1], [1, 1, 1]]},
        ]
        self.assertEqual(explode(parts)['unresolved'], [])
        limited = explode(parts, max_moves=0)
        self.assertTrue(limited['unresolved'])
        self.assertTrue(all(len(pair) == 2 for pair in limited['unresolved']))

    def test_discovery_without_checkout_root_on_path(self):
        test_file = Path(__file__).resolve()
        code = ("import importlib.util, sys; "
                "sys.path[:] = [p for p in sys.path if p and p != sys.argv[2]]; "
                "sys.path[:0] = [sys.argv[2] + '/scripts', sys.argv[2] + '/tests']; "
                "spec = importlib.util.spec_from_file_location('exploded_test', sys.argv[1]); "
                "spec.loader.exec_module(importlib.util.module_from_spec(spec))")
        subprocess.run([sys.executable, '-I', '-c', code, str(test_file),
                        str(test_file.parents[1])], check=True)

    def test_bounded_bouncing_siblings(self):
        parts = [
            {'id': str(i), 'bounds': [[x, 0, 0], [x + 2, 1, 1]]}
            for i, x in enumerate([0, 2.5, 1] + [10 + 3 * i for i in range(509)])
        ]
        result = explode(parts)
        self.assertTrue(result['unresolved'])
        self.assertEqual(result, explode(parts))

    def test_pair_budget_reports_remaining_overlaps(self):
        parts = [{'id': str(i), 'bounds': [[0, 0, 0], [1, 1, 1]]}
                 for i in range(3)]
        with mock.patch.object(opencad_exploded, '_MAX_PAIR_CHECKS', 1, create=True):
            result = explode(parts)
        self.assertTrue(result['unresolved'])
        self.assertEqual(result['offsets']['2'], [0, 0, 0])

    def test_large_finite_geometry(self):
        box = [[1e308, 0, 0], [1.1e308, 1, 1]]
        one = explode([{'id': 'a', 'bounds': box}], factor=0)
        self.assertEqual(one['leaders']['a']['start'][0], 1.05e308)
        result = explode([{'id': 'a', 'bounds': box}, {'id': 'b', 'bounds': box}],
                         clearance=1e294)
        self.assertEqual(result['unresolved'], [])
        self.assertTrue(all(math.isfinite(x) for leader in result['leaders'].values()
                            for point in leader.values() for x in point))
        huge = [[-1.7e308, 0, 0], [1.7e308, 1, 1]]
        with self.assertRaisesRegex(ValueError, 'finite'):
            explode([{'id': 'a', 'bounds': huge}, {'id': 'b', 'bounds': huge}])

    def test_diagonal_travel_beyond_float_length(self):
        c = 2**1020
        box = [[-12 * c, -12 * c, 0], [0, 0, 1]]
        parts = [{"id": "fixed", "bounds": box},
                 {"id": "moving", "bounds": box, "axis": [1, 1, 0]}]
        result = explode(parts, clearance=c)
        self.assertEqual(result["offsets"]["moving"], [13 * c, 13 * c, 0])
        self.assertEqual(result["leaders"]["moving"]["end"], [7 * c, 7 * c, 0.5])
        self.assertEqual(result["unresolved"], [])

    def test_radial_retry_beyond_float_length(self):
        c = 2**1020
        parts = [
            {"id": "fixed", "bounds": [[0, 0, 0], [14 * c, 14 * c, 1]]},
            {"id": "moving", "bounds": [[0, 0, 0], [12 * c, 12 * c, 1]]},
        ]
        # The first diagonal move rounds down to one step of clearance.
        step = math.ulp(12 * c)
        result = explode(parts, clearance=1.25 * step)
        travel = 12 * c + 2 * step
        self.assertEqual(result["offsets"]["moving"], [-travel, -travel, 0])
        self.assertEqual(result["unresolved"], [])

    def test_axis_with_mixed_scale_components(self):
        width = 2**600
        clearance = 2**-502
        box = [[0, 0, 0], [width, clearance, 1]]
        parts = [
            {"id": "fixed", "bounds": box},
            {"id": "moving", "bounds": box, "axis": [width, 4 * clearance, 0]},
        ]
        result = explode(parts, clearance=clearance)
        self.assertEqual(result["offsets"]["moving"], [width / 2, 2 * clearance, 0])
        self.assertEqual(result["unresolved"], [])

    def test_radial_direction_with_mixed_scale_components(self):
        width = 2**600
        clearance = 2**-502
        parts = [
            {"id": "fixed", "bounds": [[0, 0, 0], [2 * width, 6 * clearance, 1]]},
            {"id": "moving", "bounds": [[0, 0, 0], [width, 2 * clearance, 1]]},
        ]
        result = explode(parts, clearance=clearance)
        self.assertEqual(result["offsets"]["moving"], [-3 * width / 4, -3 * clearance, 0])
        self.assertEqual(result["unresolved"], [])

    def test_mixed_scale_clearance_retry(self):
        width = 2**600
        y = 2**-449
        clearance = 2**-502
        box = [[0, y, 0], [width, y + 4 * clearance, 1]]
        parts = [
            {"id": "fixed", "bounds": box},
            {"id": "moving", "bounds": box, "axis": [width, 8 * clearance, 0]},
        ]
        # The first candidate's Y travel rounds to contact at the low face.
        self.assertEqual(y + 5 * clearance, box[1][1])
        result = explode(parts, clearance=clearance)
        dx, dy, dz = result["offsets"]["moving"]
        self.assertEqual(dx / width, dy / (8 * clearance))
        self.assertEqual(dz, 0)
        self.assertGreaterEqual(Fraction(y + dy) - Fraction(box[1][1]), clearance)
        self.assertLess(dy, 6 * clearance)
        self.assertEqual(result["unresolved"], [])

    def test_leader_midpoint_spanning_zero(self):
        x = 2**54
        box = [[-x, 0, 0], [x + 2, 1, 1]]
        result = explode([{"id": "part", "bounds": box}], factor=0)
        self.assertEqual(result["leaders"]["part"],
                         {"start": [1, 0.5, 0.5], "end": [1, 0.5, 0.5]})

    def test_leader_end_after_midpoint_cancellation(self):
        x = 2**54
        parts = [
            {"id": "wall", "bounds": [[8, 0, 0], [x + 4, 1, 1]]},
            {"id": "part", "bounds": [[x, 0, 0], [x + 4, 1, 1]], "axis": [-1, 0, 0]},
        ]
        # The start rounds down from x + 2, but both shifted centers are exact.
        for factor, end in ((1, 2), (0.5, x // 2 + 2)):
            with self.subTest(factor=factor):
                result = explode(parts, factor=factor, clearance=4)
                self.assertEqual(result["offsets"]["part"], [-x * factor, 0, 0])
                self.assertEqual(result["leaders"]["part"],
                                 {"start": [x, 0.5, 0.5], "end": [end, 0.5, 0.5]})

    def test_leader_end_overflow_for_assembly(self):
        x = 2.0**1023
        box = [[0, 0, 0], [x / 2, 1, 1]]
        # Only the assembly's leader overflows. The moving leaf stays finite.
        parts = [
            {"id": "wall", "bounds": box},
            {"id": "group", "bounds": [[x, 0, 0], [1.5 * x, 1, 1]], "axis": [1, 0, 0]},
            {"id": "part", "parent": "group", "bounds": box},
        ]
        with self.assertRaisesRegex(ValueError, "finite"):
            explode(parts, clearance=x / 2)

    def test_leader_midpoint_with_subnormal_bounds(self):
        unit = math.ulp(0.0)
        box = [[0, unit, 0], [1, 5 * unit, 1]]
        parts = [{"id": "a", "bounds": box},
                 {"id": "b", "bounds": box, "axis": [1, 0, 0]}]
        leader = explode(parts, clearance=1)["leaders"]["b"]
        self.assertEqual(leader["start"], [0.5, 3 * unit, 0.5])
        self.assertEqual(leader["end"], [2.5, 3 * unit, 0.5])

    def test_axis_at_extreme_scales(self):
        cube = [[0, 0, 0], [1, 1, 1]]
        fixed = {"id": "fixed", "bounds": cube}
        moving = {"id": "moving", "bounds": cube}
        tiny = math.ulp(0.0)
        for axis, equivalent in (([1, 1, 0], [1.7e308, 1.7e308, 0]),
                                 ([3, -2, 0], [3 * tiny, -2 * tiny, 0])):
            with self.subTest(axis=equivalent):
                expected = explode([fixed, dict(moving, axis=axis)], clearance=1)
                actual = explode([fixed, dict(moving, axis=equivalent)], clearance=1)
                self.assertEqual(actual, expected)
                self.assertEqual(actual["unresolved"], [])

    def test_radial_direction_at_translated_origin(self):
        for y in (0, 2**53):
            with self.subTest(y=y):
                parts = [
                    {"id": "a", "bounds": [[0, y, 0], [1, y + 8, 1]]},
                    {"id": "b", "bounds": [[0, y, 0], [1, y + 6, 1]]},
                ]
                result = explode(parts, clearance=2)
                self.assertEqual(result["offsets"]["b"], [0, -8, 0])
                self.assertEqual(result["unresolved"], [])

    def test_radial_direction_for_exact_tie(self):
        y = 2**54
        # Both centers are y + 6, but converting b's faces to floats
        # gives [y, y + 8] and makes its center appear lower.
        parts = [
            {"id": "a", "bounds": [[0, y, 0], [1, y + 12, 1]]},
            {"id": "b", "bounds": [[0, y + 2, 0], [1, y + 10, 1]]},
        ]
        self.assertEqual(explode(parts, clearance=2)["offsets"]["b"], [3, 0, 0])

    def test_radial_direction_after_group_translation(self):
        y = 2**53
        box = [[0, 0, 0], [1, 8, 1]]
        parts = [
            {"id": "wall", "bounds": [[0, 0, 0], [1, y - 2, 1]]},
            {"id": "group", "bounds": box, "axis": [0, 1, 0]},
            {"id": "a", "parent": "group", "bounds": box},
            {"id": "b", "parent": "group", "bounds": [[0, 1, 0], [1, 8, 1]]},
        ]
        # The inherited offset rounds both low faces to y. The exact
        # centers still differ, so b must continue along positive Y.
        result = explode(parts, clearance=2)
        self.assertEqual(result["offsets"]["a"], [0, y, 0])
        self.assertEqual(result["offsets"]["b"], [0, y + 10, 0])
        self.assertEqual(result["unresolved"], [])

    def test_radial_direction_at_extreme_scales(self):
        # Twice the center difference can exceed the float range, or the
        # center difference itself can be smaller than the least subnormal.
        for size, lo, hi in ((2.0**1020, -12, 12), (math.ulp(0.0), -1, 2)):
            with self.subTest(size=size):
                parts = [
                    {"id": "a", "bounds": [[0, lo * size, 0], [1, size, 1]]},
                    {"id": "b", "bounds": [[0, -size, 0], [1, hi * size, 1]]},
                ]
                result = explode(parts, clearance=size)
                self.assertEqual(result["offsets"]["b"], [0, 3 * size, 0])

    def test_clearance_at_translated_origin(self):
        box = [[1000, 0, 0], [1001, 1, 1]]
        for axis in (None, [-1, 0, 0], [2, 1, 0]):
            with self.subTest(axis=axis):
                parts = [{'id': 'a', 'bounds': box}, {'id': 'b', 'bounds': box}]
                if axis:
                    parts[1]['axis'] = axis
                dx, dy, dz = explode(parts)['offsets']['b']
                gap = 1000 + dx - 1001 if dx > 0 else 1000 - (1001 + dx)
                self.assertGreaterEqual(gap, 0.01)
                self.assertAlmostEqual(abs(dx), 1.01, places=12)
                self.assertEqual(dy, dx / 2 if axis == [2, 1, 0] else 0)
                self.assertEqual(dz, 0)

    def test_retry_credits_partial_face_step(self):
        x = 2**26
        clearance = 2**-27
        for sign, slope in ((1, 0), (-1, 0), (1, 0.5)):
            with self.subTest(sign=sign, slope=slope):
                lo, hi = sorted((sign * x, sign * (x + 1)))
                box = [[lo, 0, 0], [hi, 1, 1]]
                parts = [{"id": "a", "bounds": box},
                         {"id": "b", "bounds": box, "axis": [sign, slope, 0]}]
                result = explode(parts, clearance=clearance)
                dx, dy, _ = result["offsets"]["b"]
                self.assertEqual(result["unresolved"], [])
                self.assertEqual(dy, slope * sign * dx)
                self.assertGreaterEqual(sign * dx - 1, clearance)
                self.assertLessEqual(sign * dx - 1, 2 * clearance)
                self.assertEqual(x + sign * dx - (x + 1), 2 * clearance)
                self.assertEqual((hi + dx) - (lo + dx), 1)

    def test_retry_credits_inherited_partial_face_step(self):
        x = 2**26
        clearance = 2**-27
        box = [[x - 1, 0, 0], [x, 1, 1]]
        parts = [
            {"id": "wall", "bounds": [[x - 1, 0, 0], [x - 0.5, 1, 1]]},
            {"id": "group", "bounds": box, "axis": [1, 0, 0]},
            {"id": "a", "parent": "group", "bounds": box},
            {"id": "b", "parent": "group", "bounds": box},
        ]
        # The inherited offset is exact below x, but its clearance rounds
        # away at the upper face, where the spacing doubles.
        result = explode(parts, clearance=clearance)
        self.assertEqual(result["offsets"]["a"][0], 0.5 + clearance)
        self.assertEqual(result["offsets"]["b"][0], 1.5 + 2 * clearance)
        self.assertEqual(result["unresolved"], [])

    def test_retry_targets_next_face_within_travel_limit(self):
        x = 2**26
        step = math.ulp(float(x))
        box = [[x, 0, 0], [x + 1, 1, 1]]
        parts = [{"id": "a", "bounds": box}, {"id": "b", "bounds": box}]
        # A midpoint retry can clear the wall before reaching the next face.
        for clearance in (3 * step / 8, step / 2, 5 * step / 4):
            with self.subTest(clearance=clearance):
                dx = explode(parts, clearance=clearance)["offsets"]["b"][0]
                self.assertGreaterEqual(dx - 1, clearance)
                self.assertLessEqual(dx - 1, 2 * clearance)
                self.assertGreaterEqual(x + dx - (x + 1), clearance)

    def test_cycle_detection_tracks_descendant_offsets(self):
        d = 2.0**56 + 16.0
        def box(x1, y1, x2, y2):
            return [[x1, y1, 0], [x2, y2, 1]]
        parts = [
            {"id": "root_wall", "bounds": box(100, 100, d + 96, d + 96)},
            {"id": "outer", "bounds": box(0, 0, d + 96, d + 96), "axis": [-1, -1, 0]},
            {"id": "obs2", "parent": "outer", "bounds": box(d, d + 64, d + 64, d + 96)},
            {"id": "obs1", "parent": "outer", "bounds": box(d + 64, d, d + 96, d + 64)},
            {"id": "group", "parent": "outer", "bounds": box(0, 0, d - 32, d - 32), "axis": [-1, 1, 0]},
            {"id": "stopper", "parent": "group", "bounds": box(0, 0, d - 32, d - 32)},
            {"id": "leaf", "parent": "group", "bounds": box(0, 0, 89, 84), "axis": [1, 1, 0]},
        ]
        result = explode(parts, clearance=4)
        self.assertEqual(result["unresolved"], [])
        self.assertLess(result["offsets"]["leaf"][0], -29)

    def test_retry_crosses_rounding_midpoint_before_overflow_or_collapse(self):
        largest = sys.float_info.max
        unit = math.ulp(largest)
        x = 2.0**55
        cases = [
            (2.0**1023, 0.5 * unit,
             (2.0**1023 - 2 * unit, 2.0**1023),
             [(2.0**1023 - 1.5 * unit, largest - 2 * unit)]),
            (x, 4, (x - 16, x), [(x - 12, x - 4), (x - 8, x - 4)]),
        ]
        for _, clearance, wall, leaves in cases:
            for sign in (1, -1):
                with self.subTest(clearance=clearance, sign=sign):
                    def box(pair):
                        lo, hi = sorted(sign * value for value in pair)
                        return [[lo, 0, 0], [hi, 1, 1]]
                    wall_box = box(wall)
                    wall_box[1][1] = 4
                    parts = [{"id": "wall", "bounds": wall_box},
                             {"id": "group", "bounds": box(leaves[0]), "axis": [sign, 0, 0]}]
                    for i, pair in enumerate(leaves):
                        leaf_box = box(pair)
                        leaf_box[0][1], leaf_box[1][1] = 2 * i, 2 * i + 1
                        parts.append({"id": str(i), "parent": "group", "bounds": leaf_box})
                    result = explode(parts, clearance=clearance)
                    travel = sign * result["offsets"]["group"][0]
                    self.assertEqual(travel, math.nextafter(2 * unit if clearance == 0.5 * unit else 16.0, math.inf))
                    for i, pair in enumerate(leaves):
                        off = result["offsets"][str(i)][0]
                        lo, hi = (v[0] for v in box(pair))
                        self.assertTrue(math.isfinite(hi + off))
                        self.assertLess(lo + off, hi + off)
                    self.assertEqual(result["unresolved"], [])

    def test_retry_when_only_exact_gap_is_short(self):
        x = 2.0**55
        largest = sys.float_info.max
        unit = math.ulp(largest)
        cases = (
            ((x - 16, x - 8), (x - 12, x - 8), 3 + 2**-51, 7.0),
            ((largest - 4 * unit, largest - 2 * unit),
             (largest - 3 * unit, largest - 2 * unit),
             0.75 * unit + math.ulp(1.75 * unit) / 2, 1.75 * unit),
        )
        for wall, part, clearance, first in cases:
            for sign, axis in itertools.product((1, -1), (False, True)):
                with self.subTest(wall=wall, sign=sign, explicit_axis=axis):
                    def box(bounds):
                        lo, hi = sorted(sign * face for face in bounds)
                        return [[lo, 0, 0], [hi, 1, 1]]

                    parts = [{"id": "wall", "bounds": box(wall)},
                             {"id": "part", "bounds": box(part)}]
                    if axis:
                        parts[1]["axis"] = [sign, 0, 0]
                    result = explode(parts, clearance=clearance)
                    travel = sign * result["offsets"]["part"][0]
                    self.assertEqual(travel, math.nextafter(first, math.inf))
                    low, high = (face + travel for face in part)
                    self.assertTrue(math.isfinite(high))
                    self.assertLess(low, high)
                    self.assertGreaterEqual(Fraction(low) - Fraction(wall[1]), clearance)
                    self.assertGreaterEqual(Fraction(part[0]) + Fraction(travel) - Fraction(wall[1]),
                                            clearance)
                    self.assertEqual(result["unresolved"], [])

    def test_retry_uses_exact_limiting_leaf_with_inherited_offset(self):
        x = 2**55

        def box(lo, hi, bottom, top):
            return [[-x + lo, bottom, 0], [-x + hi, top, 1]]

        parts = [
            {"id": "anchor", "bounds": [[-x - 104, 0, 0], [-96, 12, 1]]},
            {"id": "outer", "bounds": box(-96, 16, 0, 12), "axis": [1, 0, 0]},
            {"id": "wall", "parent": "outer", "bounds": box(-96, -79, 10, 12)},
            {"id": "group", "parent": "outer", "bounds": box(-87, 16, 0, 5), "axis": [1, 0, 0]},
            {"id": "fixed", "parent": "group", "bounds": box(-72, 8, 0, 2)},
            {"id": "exact", "parent": "group", "bounds": box(-52, 16, 0, 2), "axis": [-36, 10, 0]},
            {"id": "rounded", "parent": "group", "bounds": box(-87, 4, 4, 5)},
        ]
        # Moving "exact" up brings the group into the wall. At travel 17,
        # "exact" gives an exact gap of 7 and "rounded" gives a rounded gap
        # of 8. Advancing the exact leaf's offset needs travel 20 instead of 24.
        result = explode(parts, clearance=8)
        offsets = result["offsets"]
        self.assertEqual(offsets["wall"][0], x + 8)
        self.assertEqual(offsets["group"][0], x + 32)
        self.assertEqual(offsets["exact"], [x - 8, 10, 0])
        self.assertEqual(result["unresolved"], [])

    def test_rounded_faces_after_group_translation(self):
        parts = [
            {"id": "wall", "bounds": [[0, 0, 0], [1e8, 1, 1]]},
            {"id": "group", "bounds": [[0, 0, 0], [2, 1, 1]], "axis": [1, 0, 0]},
            {"id": "a", "parent": "group", "bounds": [[0, 0, 0], [1.000000001, 1, 1]]},
            {"id": "b", "parent": "group", "bounds": [[1, 0, 0], [2, 1, 1]]},
        ]
        with self.subTest(budget="one move"):
            limited = explode(parts, max_moves=1)
            self.assertEqual(limited["offsets"]["a"], limited["offsets"]["b"])
            self.assertEqual(limited["unresolved"], [["a", "b"]])
        # The larger overlap also consumes the rounding margin on the first move.
        for end in (1.000000001, 1.000000007):
            with self.subTest(budget="default", end=end):
                parts[2]["bounds"][1][0] = end
                full = explode(parts)
                self.assertEqual(full["unresolved"], [])
                travel = full["offsets"]["b"][0] - full["offsets"]["a"][0]
                self.assertGreaterEqual(travel - (end - 1), 0.01)
        # True contact and a tiny gap also round to the same world coordinate.
        for end in (1, 0.999999999):
            parts[2]["bounds"][1][0] = end
            result = explode(parts)
            self.assertEqual(result["offsets"]["a"], result["offsets"]["b"])
            self.assertEqual(result["unresolved"], [])

    def test_rounded_integer_faces(self):
        x = 2**54
        parts = [
            {"id": "a", "bounds": [[x - 4, 0, 0], [x + 1, 1, 1]]},
            {"id": "b", "bounds": [[x, 0, 0], [x + 4, 1, 1]]},
        ]
        self.assertEqual(explode(parts, max_moves=0)["unresolved"], [["a", "b"]])
        with self.assertRaisesRegex(ValueError, "minimum"):
            explode([{"id": "reversed", "bounds": [[x + 1, 0, 0], [x, 1, 1]]}])

    def test_integer_translation_cannot_collapse_leaf(self):
        x = 2**54
        parts = [
            {"id": "wall", "bounds": [[x, 0, 0], [x + 4, 1, 1]]},
            {"id": "part", "bounds": [[x, 0, 0], [x + 5, 1, 1]], "axis": [1, 0, 0]},
        ]
        dx = explode(parts, clearance=4)["offsets"]["part"][0]
        self.assertLess(x + dx, (x + 5) + dx)
        # Converting x+5 to float before adding 6 maps both ends to x+8.
        self.assertEqual(x + dx * 0.75, (x + 5) + dx * 0.75)
        for clearance, factor in ((2, 1), (4, 0.75)):
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "collapse"):
                explode(parts, clearance=clearance, factor=factor)

    def test_integer_translation_preserves_clearance(self):
        x = 2**54
        for sign in (1, -1):
            with self.subTest(sign=sign):
                def box(lo, hi):
                    a, b = sorted((sign * (x + lo), sign * (x + hi)))
                    return [[a, 0, 0], [b, 1, 1]]

                parts = [{"id": "wall", "bounds": box(0, 8)},
                         {"id": "part", "bounds": box(1, 9), "axis": [sign, 0, 0]}]
                dx = explode(parts, clearance=2)["offsets"]["part"][0]
                self.assertGreaterEqual((x + 1) + sign * dx - (x + 8), 2)
                self.assertGreaterEqual(sign * dx - 7, 2)
                self.assertLessEqual(sign * dx, 12)

    def test_integer_translation_group_extrema(self):
        x = 2**55
        # After a moves by 12, its high face is 25 exactly but rounds to
        # 32 relative to x, or 39 exactly but rounds to 32. The stationary
        # leaf b sets the other maximum. Mirror to exercise minima too.
        for end, fixed, start in ((13, 26, 27), (27, 37, 38)):
            for sign in (1, -1):
                with self.subTest(end=end, sign=sign):
                    def box(lo, hi, y=0):
                        a, b = sorted((sign * (x + lo), sign * (x + hi)))
                        return [[a, y, 0], [b, y + 1, 1]]

                    parts = [
                        {"id": "group", "bounds": box(0, fixed)},
                        {"id": "wall", "parent": "group", "bounds": box(0, 8)},
                        {"id": "a", "parent": "group", "bounds": box(0, end),
                         "axis": [sign, 0, 0]},
                        {"id": "b", "parent": "group", "bounds": box(0, fixed, 1)},
                        {"id": "other", "bounds": box(start, start + 16),
                         "axis": [sign, 0, 0]},
                    ]
                    limited = explode(parts, clearance=4, max_moves=1)
                    self.assertEqual(limited["unresolved"], [["a", "other"]])
                    full = explode(parts, clearance=4)
                    self.assertEqual(full["unresolved"], [])
                    da = sign * full["offsets"]["a"][0]
                    dx = sign * full["offsets"]["other"][0]
                    self.assertEqual(da, 12)
                    self.assertGreaterEqual((x + start) + dx - max((x + end) + da, float(x + fixed)), 4)
                    self.assertGreaterEqual(start + dx - max(end + da, fixed), 4)

    def test_inherited_translation_cannot_collapse_coincident_leaves(self):
        cube = [[0, 0, 0], [1, 1, 1]]
        parts = [
            {"id": "wall", "bounds": [[0, 0, 0], [1e16, 1, 1]]},
            {"id": "group", "bounds": cube, "axis": [1, 0, 0]},
            {"id": "a", "parent": "group", "bounds": cube},
            {"id": "b", "parent": "group", "bounds": cube},
        ]
        for limit in (1, 10000):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "collapse"):
                explode(parts, clearance=4, max_moves=limit)

    def test_float_conversion_cannot_collapse_leaf(self):
        box = [[0, 0, 2**54], [1, 1, 2**54 + 1]]
        with self.assertRaisesRegex(ValueError, "collapse"):
            explode([{"id": "part", "bounds": box}])

    def test_scaled_translation_cannot_collapse_leaf(self):
        parts = [
            {"id": "wall", "bounds": [[0, 0, 0], [1, 1e16, 1]]},
            {"id": "part", "bounds": [[0, 0, 0], [1, 1, 1]], "axis": [0, 1, 0]},
        ]
        # At full travel the upper face rounds up. One step back it rounds down.
        travel = explode(parts, clearance=6)["offsets"]["part"][1]
        with self.assertRaisesRegex(ValueError, "collapse"):
            explode(parts, clearance=6, factor=(1e16 + 4) / travel)

    def test_nested_retry_advances_inherited_offset(self):
        for sign, slope in ((1, 0), (-1, 0), (1, 0.5)):
            with self.subTest(sign=sign, slope=slope):
                def bounds(lo, hi):
                    left, right = sorted((sign * lo, sign * hi))
                    return [[left, 0, 0], [right, 1, 1]]

                box = bounds(-1001, -1000)
                parts = [
                    {"id": "wall", "bounds": bounds(-1002, -0.01)},
                    {"id": "group", "bounds": box, "axis": [sign, 0, 0]},
                    {"id": "a", "parent": "group", "bounds": box},
                    {"id": "b", "parent": "group", "bounds": box,
                     "axis": [sign, slope, 0]},
                ]
                result = explode(parts)
                self.assertEqual(result["unresolved"], [])
                self.assertEqual(result["offsets"]["a"][0], sign * 1001)
                dx, dy, _ = result["offsets"]["b"]
                self.assertEqual(sign * dx, math.nextafter(1002.01, math.inf))
                self.assertGreaterEqual(sign * dx - 1002, 0.01)
                self.assertAlmostEqual(dy, slope * (sign * dx - 1001))

    def test_one_distance_step_is_enough_at_large_scale(self):
        width = 2**45
        box = [[0, 0, 0], [width, 1, 1]]
        result = explode([{'id': 'a', 'bounds': box}, {'id': 'b', 'bounds': box}])
        gap = result['offsets']['b'][0] - width
        self.assertGreaterEqual(gap, 0.01)
        self.assertLess(gap, 0.02)

    def test_radial_move_cannot_silently_shorten_sibling_gap(self):
        box = [[0, -5, 0], [1, 5, 1]]
        parts = [
            {'id': 'a', 'bounds': box},
            {'id': 'b', 'bounds': [[2.5, 3, 0], [3.5, 5, 1]]},
            {'id': 'c', 'bounds': box},
        ]
        for limit in (2, 10000):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'clearance'):
                explode(parts, clearance=1, max_moves=limit)

    def test_child_expansion_cannot_silently_shorten_parent_gap(self):
        box = [[0, 0, 0], [1, 1, 1]]
        parts = [
            {'id': 'group', 'bounds': box},
            {'id': 'a', 'parent': 'group', 'bounds': box},
            {'id': 'b', 'parent': 'group', 'bounds': [[0, 0, 0], [0.5, 1, 1]],
             'axis': [1, 2, 0]},
            {'id': 'wall', 'bounds': box},
        ]
        with self.assertRaisesRegex(ValueError, 'clearance'):
            explode(parts, clearance=1, max_moves=2)

    def test_clearance_when_gap_subtraction_rounds_up(self):
        clearance = 2**54
        for sign in (1, -1):
            with self.subTest(sign=sign):
                def box(lo, hi):
                    a, b = sorted((sign * lo, sign * hi))
                    return [[a, 0, 0], [b, 1, 1]]

                parts = [{"id": "wall", "bounds": box(0, 1)},
                         {"id": "part", "bounds": box(-3, 5), "axis": [sign, 0, 0]}]
                offsets = explode(parts, clearance=clearance)["offsets"]
                wall = sign + offsets["wall"][0]
                part = -3 * sign + offsets["part"][0]
                # At the first candidate, float subtraction rounds a gap
                # of 2**54 - 1 up to the requested clearance.
                gap = sign * (Fraction(part) - Fraction(wall))
                self.assertGreaterEqual(gap, clearance)

    def test_clearance_survives_rounded_translated_faces(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                box = [[1e16, 0, 0], [1e16 + 4, 1, 1]]
                parts = [{'id': 'a', 'bounds': box},
                         {'id': 'b', 'bounds': box, 'axis': [sign, 0, 0]}]
                with self.assertRaisesRegex(ValueError, 'clearance'):
                    explode(parts)
                result = explode(parts, clearance=4)
                offset = result['offsets']['b'][0]
                gap = ((box[0][0] + offset) - box[1][0] if sign > 0 else
                       box[0][0] - (box[1][0] + offset))
                self.assertGreaterEqual(gap, 4)
                self.assertEqual(result['unresolved'], [])

    def test_ancestor_move_preserves_nested_clearance(self):
        box = [[0, 0, 0], [2, 1, 1]]
        # Expansion inside the inner assembly triggers a bottom-up outer move.
        # Rounding can leave either touching faces or a positive but short gap.
        for end in (1e16, 2**45):
            parts = [
                {"id": "wall", "bounds": [[2, 0, 0], [end, 1, 1]]},
                {"id": "outer", "bounds": box, "axis": [1, 0, 0]},
                {"id": "inner", "parent": "outer", "bounds": box},
                {"id": "a", "parent": "inner", "bounds": box},
                {"id": "b", "parent": "inner", "bounds": box},
            ]
            with self.subTest(end=end), self.assertRaisesRegex(ValueError, "clearance"):
                explode(parts)
            result = explode(parts, clearance=4)
            offsets = result["offsets"]
            self.assertGreaterEqual(offsets["b"][0] - (2 + offsets["a"][0]), 4)
            # Four comparisons locate the outer collision. Without a fifth
            # for validation, leave the move pending and report the overlap.
            with mock.patch.object(opencad_exploded, "_MAX_PAIR_CHECKS", 4):
                limited = explode(parts)
            self.assertEqual(limited["offsets"]["outer"], [0, 0, 0])
            self.assertEqual(limited["unresolved"], [["wall", "b"]])

    def test_invalid_inputs(self):
        for axis in ([0, 0, 0], [math.nan, 0, 1], [1, 2]):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'axis'):
                explode([{'id': 'x', 'bounds': [[0, 0, 0], [1, 1, 1]], 'axis': axis}])
        with self.assertRaisesRegex(ValueError, 'cycle'):
            explode([{'id': 'x', 'parent': 'y', 'bounds': [[0]*3, [1]*3]},
                     {'id': 'y', 'parent': 'x', 'bounds': [[0]*3, [1]*3]}])
        with self.assertRaisesRegex(ValueError, 'factor'):
            explode(self.fixture(), factor=1.1)
        with self.assertRaisesRegex(ValueError, 'parent'):
            explode([{'id': 'x', 'parent': 'missing', 'bounds': [[0]*3, [1]*3]}])


if __name__ == '__main__':
    unittest.main()
