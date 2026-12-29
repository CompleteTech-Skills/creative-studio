"""In-memory graph planning; these tests do not execute pixels."""
from copy import deepcopy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import Registry, canonical_bytes, default_effect
from rig_errors import RigError
from cinematics3d_graph import plan_graph
from test_rig_cinematics3d_contracts import doc, ref, COLOR


def port(name, kind='rgba'):
    return dict(name=name, type=kind)


def edge(source, source_port, target, target_port):
    return dict(source=source, source_port=source_port, target=target, target_port=target_port)


class GraphPlanTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('exposure', 'grade')
        self.graph = doc('graph', 'graph', color=COLOR, nodes=[
            dict(id='source', operation='input', effect=None, inputs=[], outputs=[port('image')]),
            dict(id='a', operation='effect', effect=ref(self.effect), inputs=[port('in')], outputs=[port('out')]),
            dict(id='b', operation='effect', effect=ref(self.effect), inputs=[port('in')], outputs=[port('out')]),
            dict(id='sink-a', operation='output', effect=None, inputs=[port('image')], outputs=[]),
            dict(id='sink-b', operation='output', effect=None, inputs=[port('image')], outputs=[]),
            dict(id='unused', operation='input', effect=None, inputs=[], outputs=[port('image')]),
        ], edges=[edge('source','image','a','in'), edge('source','image','b','in'),
                  edge('a','out','sink-a','image'), edge('b','out','sink-b','image')])

    def registry(self):
        return Registry([(v['id']+'.json', canonical_bytes(v)) for v in (self.effect, self.graph)])

    def test_stable_branches_and_exact_data(self):
        registry = self.registry()
        result = plan_graph(registry, ref(self.graph), ['sink-b', 'sink-a'])
        self.assertEqual([n['id'] for n in result['nodes']], ['source', 'a', 'b', 'sink-a', 'sink-b'])
        self.assertEqual(result['graph'], ref(self.graph))
        self.assertEqual(result['nodes'][1]['effect'], ref(self.effect))
        self.assertEqual(result['nodes'][1]['inputs'], [port('in')])
        self.assertEqual(result['nodes'][1]['document'], self.effect)
        self.assertEqual(result['edges'], sorted(self.graph['edges'], key=lambda e: (e['target'], e['target_port'], e['source'], e['source_port'])))
        self.assertFalse(result['executed'])
        self.graph['nodes'].reverse(); self.graph['edges'].reverse()
        shuffled = plan_graph(self.registry(), ref(self.graph), ['sink-a', 'sink-b'])
        self.assertEqual(result['nodes'], shuffled['nodes'])
        self.assertEqual(result['edges'], shuffled['edges'])
        self.assertEqual([n['id'] for n in plan_graph(registry, result['graph'], ['sink-a'])['nodes']], ['source', 'a', 'sink-a'])

    def test_disabled_bypass_and_impossible_cases(self):
        self.effect['enabled'] = False
        self.graph['nodes'][1]['effect'] = ref(self.effect)
        self.graph['nodes'][2]['effect'] = ref(self.effect)
        plan = plan_graph(self.registry(), ref(self.graph), ['sink-a'])
        self.assertEqual(plan['nodes'][1]['bypass'], dict(input='in', output='out', type='rgba'))
        for inputs, outputs in [([port('in')], [port('out', 'depth')]),
                                ([port('in')], [port('out'), port('other')]),
                                ([], [port('out')])]:
            graph = deepcopy(self.graph)
            graph['nodes'][1]['inputs'] = inputs; graph['nodes'][1]['outputs'] = outputs
            if not inputs:
                graph['edges'] = [e for e in graph['edges'] if e['target'] != 'a']
            elif outputs[0]['type'] != 'rgba':
                graph['nodes'][3]['inputs'][0]['type'] = 'depth'
            registry = Registry([(v['id']+'.json', canonical_bytes(v)) for v in (self.effect, graph)])
            with self.subTest(inputs=inputs, outputs=outputs), self.assertRaises(RigError) as error:
                plan_graph(registry, ref(graph), ['sink-a'])
            self.assertEqual(error.exception.report['code'], 'CINEMATICS_BYPASS')

    def test_unknown_outputs_stale_references_and_incompatible_ports(self):
        registry = self.registry()
        for requested in (['missing'], ['source'], []):
            with self.subTest(requested=requested), self.assertRaises(RigError) as error:
                plan_graph(registry, ref(self.graph), requested)
            self.assertEqual(error.exception.report['code'], 'CINEMATICS_GRAPH_OUTPUT')
        stale = ref(self.graph); stale['sha256'] = '0'*64
        with self.assertRaises(RigError): plan_graph(registry, stale, ['sink-a'])
        graph = deepcopy(self.graph); graph['nodes'][1]['effect']['sha256'] = '0'*64
        with self.assertRaises(RigError):
            Registry([(v['id']+'.json', canonical_bytes(v)) for v in (self.effect, graph)])
        graph = deepcopy(self.graph); graph['nodes'][1]['inputs'][0]['type'] = 'depth'
        with self.assertRaises(RigError) as error:
            Registry([(v['id']+'.json', canonical_bytes(v)) for v in (self.effect, graph)])
        self.assertEqual(error.exception.report['code'], 'CINEMATICS_GRAPH_TYPE')


if __name__ == '__main__': unittest.main()
