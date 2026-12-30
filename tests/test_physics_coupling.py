"""Offline acceptance tests for deterministic one-way physics bake planning."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_backend_example import build_inputs
from physics_contracts import document_hash, validate_contract
from physics_coupling import plan_dependencies


def make_world(identifier, fps=(24, 1), step=(1, 24), frames=(0, 25)):
    value, _ = build_inputs(backend='pybullet')
    value['id'] = identifier
    value['fps'] = dict(numerator=fps[0], denominator=fps[1])
    value['solver']['fixed_step'] = dict(numerator=step[0], denominator=step[1])
    value['solver']['substeps'] = 1
    value['frame_range'] = dict(start=frames[0], end=frames[1])
    validate_contract(value)
    return {'world': value, 'world_digest': document_hash(value)}


def timestamp(numerator, denominator=1):
    return dict(numerator=numerator, denominator=denominator)


class PhysicsCouplingPlanTests(unittest.TestCase):
    def setUp(self):
        self.worlds = {name: make_world(name) for name in ('root', 'left', 'right', 'join', 'spare')}

    def edge(self, source, target, component='ball', destination='ball', start=0, end=1):
        return dict(producer=source, consumer=target, source_component=component,
                    destination=destination,
                    expected_world_digest=self.worlds[source]['world_digest'],
                    sample_range=dict(start=timestamp(start), end=timestamp(end)))

    def test_fanout_shared_join_and_unaffected_branch(self):
        links = [self.edge('root', 'right'), self.edge('right', 'join'),
                 self.edge('root', 'left'), self.edge('left', 'join', destination='floor')]
        plan = plan_dependencies(self.worlds, links, changed_producers=('left',))
        self.assertEqual(plan['batches'], [['root', 'spare'], ['left', 'right'], ['join']])
        self.assertEqual(plan['recompute'], ['join', 'left'])
        self.assertEqual([entry['consumer'] for entry in plan['links']],
                         ['join', 'join', 'left', 'right'])

    def test_distinct_rates_preserve_fractional_brackets(self):
        worlds = {'slow': make_world('slow', fps=(7, 3), step=(2, 5), frames=(2, 9)),
                  'fast': make_world('fast', fps=(30, 1), step=(1, 20), frames=(2, 9))}
        edge = dict(producer='slow', consumer='fast', source_component='ball', destination='ball',
                    expected_world_digest=worlds['slow']['world_digest'],
                    sample_range=dict(start=timestamp(6, 7), end=timestamp(12, 7)))
        result = plan_dependencies(worlds, [edge])
        coverage = result['links'][0]['coverage']
        self.assertEqual(coverage['effective_solver_step'], timestamp(2, 5))
        self.assertEqual(coverage['sample_brackets'][0]['time'], timestamp(6, 7))
        self.assertTrue(any(row['lower'] != row['upper'] for row in coverage['sample_brackets']))
        self.assertLess(Fraction(coverage['sample_brackets'][-1]['time']['numerator'], coverage['sample_brackets'][-1]['time']['denominator']), Fraction(12, 7))
        self.assertEqual(coverage['endpoint_brackets']['end']['lower'], 4)
        self.assertEqual(coverage['endpoint_brackets']['end']['upper'], 5)

    def test_stale_digest_is_rejected(self):
        edge = self.edge('root', 'left')
        edge['expected_world_digest'] = '0' * 64
        with self.assertRaises(ValueError):
            plan_dependencies(self.worlds, [edge])

    def test_missing_components_and_out_of_range_reads_are_rejected(self):
        with self.assertRaises(ValueError):
            plan_dependencies(self.worlds, [self.edge('root', 'left', component='missing')])
        with self.assertRaises(ValueError):
            plan_dependencies(self.worlds, [self.edge('root', 'left', start=-1)])

    def test_duplicate_authority_cycles_and_two_way_feedback_are_rejected(self):
        with self.assertRaises(ValueError):
            plan_dependencies(self.worlds, [self.edge('root', 'left'), self.edge('right', 'left')])
        with self.assertRaises(ValueError):
            plan_dependencies(self.worlds, [self.edge('root', 'left'), self.edge('left', 'root')])
        feedback = self.edge('root', 'left')
        feedback['mode'] = 'two-way'
        with self.assertRaises(ValueError):
            plan_dependencies(self.worlds, [feedback])


if __name__ == '__main__':
    unittest.main()
