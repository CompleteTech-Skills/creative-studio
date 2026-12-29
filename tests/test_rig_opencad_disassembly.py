import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from opencad_mates_disassembly import Part, plan_disassembly


def part(name, category, lo, hi, move, after=()):
    return Part(name, category, lo, hi, move, after)


class DisassemblyTests(unittest.TestCase):
    def test_discovery_without_checkout_on_sys_path(self):
        # Mirror delivery discovery without inheriting PYTHONPATH or running
        # the discovered suite recursively.
        result = subprocess.run(
            [sys.executable, '-I', '-S', '-c',
             'import sys, unittest\n'
             'sys.path.insert(0, "scripts")\n'
             'loader = unittest.TestLoader()\n'
             'suite = loader.discover("tests", pattern=sys.argv[1])\n'
             'if loader.errors: sys.exit(loader.errors[0])\n'
             'if not suite.countTestCases(): sys.exit("No tests discovered")',
             Path(__file__).name],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def fixture(self):
        return [
            part('bolt-b', 'fastener', (3, 0, 1), (4, 1, 2), (0, 0, 4)),
            part('cover', 'cover', (0, 0, 0), (5, 2, 1), (0, 0, 3), ('bolt-a', 'bolt-b')),
            part('shaft', 'shaft', (0, 0, -2), (1, 1, 0), (0, 0, -3), ('cover',)),
            part('bolt-a', 'fastener', (1, 0, 1), (2, 1, 2), (0, 0, 4)),
        ]

    def test_order_and_reordered_input(self):
        parts = self.fixture()
        plan = plan_disassembly(parts)
        self.assertIsNone(plan.diagnostic)
        self.assertEqual([s.part for s in plan.stages], ['bolt-a', 'bolt-b', 'cover', 'shaft'])
        self.assertEqual(plan.stages[0].start_offset, (0, 0, 0))
        self.assertEqual(plan.stages[0].end_offset, (0, 0, 4))
        self.assertEqual(plan, plan_disassembly(list(reversed(parts))))

    def test_midway_obstacle_and_updated_bounds(self):
        moving = part('a', 'fastener', (0, 0, 0), (1, 1, 1), (4, 0, 0))
        obstacle = part('b', 'cover', (2, 0, 0), (3, 1, 1), (0, 3, 0))
        result = plan_disassembly([moving, obstacle])
        self.assertEqual(result.diagnostic.kind, 'blocked')
        self.assertEqual(result.diagnostic.pair, ('a', 'b'))
        # A moved part remains an obstacle at its final position.
        first = part('a', 'fastener', (0, 0, 0), (1, 1, 1), (2, 0, 0))
        second = part('b', 'cover', (4, 0, 0), (5, 1, 1), (-2, 0, 0))
        result = plan_disassembly([first, second])
        self.assertEqual(result.diagnostic.pair, ('b', 'a'))
        self.assertEqual(len(result.stages), 1)

    def test_moved_bounds_keep_narrow_overlap(self):
        first = part('bolt', 'fastener', (0, 0, 0), (1, 1, 1), (2**-54, 0, 0))
        second = part('cover', 'cover', (2, 0, 0), (3, 1, 1), (-1, 0, 0))
        result = plan_disassembly([first, second])
        self.assertEqual([stage.part for stage in result.stages], ['bolt'])
        self.assertEqual(result.diagnostic.kind, 'blocked')
        self.assertEqual(result.diagnostic.pair, ('cover', 'bolt'))

    def test_part_limit_stops_consuming_iterator(self):
        def excessive_parts():
            for _ in range(257):
                yield None
            self.fail('read past the part limit')

        with self.assertRaisesRegex(ValueError, 'too many parts'):
            plan_disassembly(excessive_parts(), max_pair_checks=0)

    def test_inexact_integer_vectors_are_rejected(self):
        n = 2**53
        bolt = part('bolt', 'fastener', (n-2, 0, 0), (n+1, 1, 1), (0, 2, 0))
        cover = part('cover', 'cover', (n, 0, 0), (n+4, 1, 1), (0, -2, 0))
        with self.assertRaisesRegex(ValueError, 'exactly representable'):
            plan_disassembly([bolt, cover])
        for p in (
            part('x', 'shaft', (n+1, 0, 0), (n+4, 1, 1), (0, 2, 0)),
            part('x', 'shaft', (0, 0, 0), (1, 1, 1), (n+1, 0, 0)),
        ):
            with self.subTest(p=p), self.assertRaisesRegex(ValueError, 'exactly representable'):
                plan_disassembly([p])

    def test_dependency_list_limit_precedes_iteration(self):
        class UnscannableList(list):
            def __iter__(self):
                self.fail_if_scanned()

            def fail_if_scanned(self):
                raise AssertionError('oversized dependencies were scanned')

        bolt = part('bolt', 'fastener', (0, 0, 0), (1, 1, 1), (0, 2, 0))
        cover = part('cover', 'cover', (2, 0, 0), (3, 1, 1), (0, 2, 0),
                     UnscannableList(['bolt'] * 3))
        with self.assertRaisesRegex(ValueError, 'too many dependencies'):
            plan_disassembly([bolt, cover], max_pair_checks=0)

    def test_contact_and_interior_overlap(self):
        wall = part('wall', 'cover', (1, 0, 0), (2, 1, 1), (0, 2, 0))
        for move, blocked in [((-1, 0, 0), False), ((1, 0, 0), True), ((0, 1, 0), False)]:
            moving = part('moving', 'fastener', (0, 0, 0), (1, 1, 1), move)
            self.assertEqual(plan_disassembly([moving, wall]).diagnostic is not None, blocked)
        overlap = part('moving', 'fastener', (0.5, 0, 0), (1.5, 1, 1), (-2, 0, 0))
        self.assertEqual(plan_disassembly([overlap, wall]).diagnostic.pair, ('moving', 'wall'))

    def test_extreme_coordinates_do_not_overflow_interval_math(self):
        moving = part('moving', 'fastener', (-1e308, 0, 0), (-9e307, 1, 1), (1.7e308, 0, 0))
        wall = part('wall', 'cover', (7e307, 0, 0), (8e307, 1, 1), (0, 2, 0))
        self.assertEqual(plan_disassembly([moving, wall]).diagnostic.pair, ('moving', 'wall'))

    def test_cycle_including_priority_edges(self):
        a = part('a', 'fastener', (0, 0, 0), (1, 1, 1), (0, 1, 0), ('b',))
        b = part('b', 'cover', (4, 0, 0), (5, 1, 1), (0, 1, 0))
        result = plan_disassembly([a, b])
        self.assertEqual(result.diagnostic.kind, 'cycle')
        self.assertEqual(result.diagnostic.cycle, ('a', 'b', 'a'))
        self.assertEqual(result.stages, ())

    def test_input_validation_and_pair_budget(self):
        p = self.fixture()[0]
        with self.assertRaises(ValueError):
            plan_disassembly([p, p])
        with self.assertRaises(ValueError):
            plan_disassembly([part('x', 'shaft', (0, 0, 0), (1, 1, 1), (0, 0, 1), ('missing',))])
        with self.assertRaises(ValueError):
            plan_disassembly([part('x', 'shaft', (0, 0, 0), (1, 1, 1), (float('nan'), 0, 0))])
        result = plan_disassembly(self.fixture(), max_pair_checks=1)
        self.assertEqual(result.diagnostic.kind, 'budget')
        self.assertLessEqual(result.pair_checks, 1)


if __name__ == '__main__':
    unittest.main()
