"""Bounded in-memory execution of the supported Cinematics3D graph subset."""
from copy import deepcopy
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import Registry, canonical_bytes, default_effect
from cinematics3d_graph import plan_graph
from cinematics3d_bloom import apply_effect as apply_bloom
from cinematics3d_grade import apply_grade
from cinematics3d_execute import execute_graph
from rig_errors import RigError
from test_rig_cinematics3d_contracts import doc, ref, COLOR


def port(name, kind='rgba'):
    return dict(name=name, type=kind)


def edge(source, source_port, target, target_port):
    return dict(source=source, source_port=source_port, target=target, target_port=target_port)


class ExecuteGraphTests(unittest.TestCase):
    def setUp(self):
        self.grade = default_effect('color-grade', 'grade')
        self.grade['operation']['parameters'].update(lift=0.1, gain=1.2)
        self.glow = default_effect('glow', 'glow')
        self.glow['operation']['parameters'].update(threshold=0.2, radius_pixels=1)
        self.disabled = default_effect('color-grade', 'disabled')
        self.disabled['enabled'] = False
        self.graph = doc('graph', 'graph', color={**COLOR, 'alpha': 'straight'}, nodes=[
            dict(id='src', operation='input', effect=None, inputs=[], outputs=[port('image')]),
            dict(id='grade', operation='effect', effect=ref(self.grade), inputs=[port('in')], outputs=[port('out')]),
            dict(id='shared', operation='effect', effect=ref(self.glow), inputs=[port('in')], outputs=[port('out')]),
            dict(id='off', operation='effect', effect=ref(self.disabled), inputs=[port('in')], outputs=[port('out')]),
            dict(id='out-a', operation='output', effect=None, inputs=[port('image')], outputs=[]),
            dict(id='out-b', operation='output', effect=None, inputs=[port('image')], outputs=[]),
            dict(id='out-off', operation='output', effect=None, inputs=[port('image')], outputs=[]),
            dict(id='unused-src', operation='input', effect=None, inputs=[], outputs=[port('image')]),
            dict(id='unused-effect', operation='effect', effect=ref(self.grade), inputs=[port('in')], outputs=[port('out')]),
        ], edges=[edge('src','image','shared','in'), edge('shared','out','grade','in'),
                  edge('grade','out','out-a','image'), edge('grade','out','out-b','image'),
                  edge('src','image','off','in'), edge('off','out','out-off','image'),
                  edge('unused-src','image','unused-effect','in')])
        self.registry = Registry([(x['id'] + '.json', canonical_bytes(x))
                                  for x in (self.grade, self.glow, self.disabled, self.graph)])
        self.pixels = np.array([[[0.1, 0.25, 0.8, 0.5], [1.0, 0.4, 0.2, 1.0]]], dtype=np.float64)

    def plan(self, outputs=('out-a', 'out-b', 'out-off')):
        return plan_graph(self.registry, ref(self.graph), list(outputs))

    def test_branched_graph_matches_direct_effect_calls_and_returns_independent_outputs(self):
        plan = self.plan()
        with patch('cinematics3d_bloom.apply_effect', wraps=apply_bloom) as bloom_call:
            result = execute_graph(self.registry, plan, {'src': self.pixels})
        self.assertEqual(bloom_call.call_count, 1)
        expected = apply_grade(apply_bloom(self.pixels, self.glow, alpha='straight'), self.grade)
        np.testing.assert_allclose(result['outputs']['out-a'], expected)
        np.testing.assert_allclose(result['outputs']['out-b'], expected)
        self.assertFalse(np.shares_memory(result['outputs']['out-a'], result['outputs']['out-b']))
        self.assertFalse(np.shares_memory(result['outputs']['out-a'], self.pixels))
        self.assertEqual(result['executed'], [node['id'] for node in plan['nodes']])
        self.assertEqual(result['bypassed'], ['off'])
        self.assertEqual(plan['executed'], False)

    def test_unselected_branch_is_not_evaluated(self):
        result = execute_graph(self.registry, self.plan(('out-a',)), {'src': self.pixels})
        self.assertEqual(set(result['outputs']), {'out-a'})
        self.assertNotIn('unused-effect', result['executed'])
        self.assertNotIn('off', result['executed'])

    def test_rejects_mismatched_input_socket_before_evaluation(self):
        graph = deepcopy(self.graph)
        graph['nodes'][1]['inputs'] = [port('wrong', 'depth')]
        graph['edges'][0]['target_port'] = 'wrong'
        with self.assertRaises(RigError):
            registry = Registry([(x['id'] + '.json', canonical_bytes(x)) for x in
                                 (self.grade, self.glow, self.disabled, graph)])
            execute_graph(registry, plan_graph(registry, ref(graph), ['out-a']), {'src': self.pixels})

    def test_rejects_reversed_enabled_color_stage_before_evaluation(self):
        grade_after_glow = default_effect('color-grade', 'late-grade')
        graph = doc('graph', 'reversed', color={**COLOR, 'alpha': 'straight'}, nodes=[
            dict(id='src', operation='input', effect=None, inputs=[], outputs=[port('image')]),
            dict(id='grade', operation='effect', effect=ref(grade_after_glow), inputs=[port('in')], outputs=[port('out')]),
            dict(id='glow', operation='effect', effect=ref(self.glow), inputs=[port('in')], outputs=[port('out')]),
            dict(id='out', operation='output', effect=None, inputs=[port('image')], outputs=[]),
        ], edges=[edge('src','image','grade','in'), edge('grade','out','glow','in'), edge('glow','out','out','image')])
        registry = Registry([(x['id'] + '.json', canonical_bytes(x)) for x in (self.glow, grade_after_glow, graph)])
        with self.assertRaises(RigError):
            execute_graph(registry, plan_graph(registry, ref(graph), ['out']), {'src': self.pixels})

    def test_rejects_premultiplied_graph_color_contract(self):
        graph = deepcopy(self.graph)
        graph['color']['alpha'] = 'premultiplied'
        registry = Registry([(x['id'] + '.json', canonical_bytes(x)) for x in
                             (self.grade, self.glow, self.disabled, graph)])
        with self.assertRaises(RigError):
            execute_graph(registry, plan_graph(registry, ref(graph), ['out-a']), {'src': self.pixels})

    def test_unsupported_enabled_effect_is_rejected_before_effect_evaluation(self):
        unsupported = default_effect('exposure', 'unsupported')
        graph = doc('graph', 'unsupported-graph', color={**COLOR, 'alpha': 'straight'}, nodes=[
            dict(id='src', operation='input', effect=None, inputs=[], outputs=[port('image')]),
            dict(id='effect', operation='effect', effect=ref(unsupported), inputs=[port('in')], outputs=[port('out')]),
            dict(id='out', operation='output', effect=None, inputs=[port('image')], outputs=[]),
        ], edges=[edge('src','image','effect','in'), edge('effect','out','out','image')])
        registry = Registry([(x['id'] + '.json', canonical_bytes(x))
                             for x in (unsupported, graph)])
        plan = plan_graph(registry, ref(graph), ['out'])
        with patch('cinematics3d_grade.apply_grade') as grade:
            with self.assertRaises(RigError):
                execute_graph(registry, plan, {'src': self.pixels})
            grade.assert_not_called()

    def test_rejects_total_live_pixel_bound(self):
        pixels = np.zeros((1, 2, 4), dtype=np.float64)
        with self.assertRaises(RigError):
            execute_graph(self.registry, self.plan(('out-a', 'out-b')), {'src': np.tile(pixels, (1, 600_001, 1))})


if __name__ == '__main__':
    unittest.main()
