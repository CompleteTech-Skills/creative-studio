"""File-backed Director graph impact after predecessor edits."""
from copy import deepcopy
import os
import unittest

import director_graph as dg
import test_director_graph as graph_fixture


class DirectorGraphImpactRewireTests(unittest.TestCase):
    # Reuse the fixture methods without collecting the original TestCase.
    write = graph_fixture.DirectorGraphTests.write
    node = graph_fixture.DirectorGraphTests.node
    refresh = graph_fixture.DirectorGraphTests.refresh
    # On Windows, exercise the fail-closed boundary if secure reads are unavailable.
    compile = graph_fixture.DirectorGraphTests.compile
    require_secure_reads = graph_fixture.DirectorGraphTests.require_secure_reads

    def setUp(self):
        graph_fixture.DirectorGraphTests.setUp(self)
        self.plan['nodes'].extend([self.node('d', 2), self.node('e', 3)])
        self.plan['edges'].append(dict(source='d', target='e', artifact=self.input))

    def compile_plan(self, plan, name):
        # Both requests pin the same capability and resolution evidence.
        request = deepcopy(self.request)
        request['input']['plan'] = self.write(name, plan, kind='execution-plan')
        result = dg.GraphCompiler().compile(request, self.root, now=self.now)
        self.assertEqual(result['status'], 'succeeded', result['diagnostics'])
        return result['value']

    def assert_impact_and_keys(self, before, after, expected):
        self.assertEqual(dg.impact(before, after), expected)
        before_keys = {node['id']: node['cache_key'] for node in before['nodes']}
        after_keys = {node['id']: node['cache_key'] for node in after['nodes']}
        for node_id in expected['preserved']:
            with self.subTest(stable_node=node_id):
                self.assertEqual(after_keys[node_id], before_keys[node_id])
        for node_id in ('b', 'c'):
            with self.subTest(changed_node=node_id):
                self.assertNotEqual(after_keys[node_id], before_keys[node_id])

    def test_rewire_predecessor_invalidates_only_its_consumers(self):
        if os.name == 'nt' and not self.require_secure_reads():
            return
        before = self.compile_plan(self.plan, 'before-plan')
        rewired = deepcopy(self.plan)
        rewired['edges'][0]['source'] = 'd'
        after = self.compile_plan(rewired, 'rewired-plan')
        self.assert_impact_and_keys(before, after, dict(
            changed=['b', 'c'], stale=['b', 'c'], preserved=['a', 'd', 'e'], removed=[]))

    def test_remove_predecessor_invalidates_retained_downstream_chain(self):
        if os.name == 'nt' and not self.require_secure_reads():
            return
        before = self.compile_plan(self.plan, 'before-plan')
        reduced = deepcopy(self.plan)
        reduced['nodes'] = [node for node in reduced['nodes'] if node['id'] != 'a']
        reduced['edges'] = [edge for edge in reduced['edges'] if edge['source'] != 'a']
        after = self.compile_plan(reduced, 'reduced-plan')
        self.assert_impact_and_keys(before, after, dict(
            changed=['a', 'b', 'c'], stale=['a', 'b', 'c'], preserved=['d', 'e'], removed=['a']))


if __name__ == '__main__':
    unittest.main()
