"""Local, read-only review of two genuinely compiled Director bundles."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import director_graph_review as review
from director_graph import GraphCompiler
from demonstrate_director_graph import demonstrate


class DirectorGraphReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / 'base'
        self.assertTrue(demonstrate(self.base)['compiled'])

    def bundle(self, name):
        target = Path(self.tmp.name) / name
        shutil.copytree(self.base, target)
        return target

    def revise(self, target, mutate):
        request = json.loads((target / 'request.json').read_text())
        plan_ref = request['input']['plan']
        plan = json.loads((target / plan_ref['path']).read_text())
        mutate(plan)
        payload = (json.dumps(plan, indent=2, sort_keys=True) + '\n').encode()
        (target / plan_ref['path']).write_bytes(payload)
        plan_ref['sha256'] = hashlib.sha256(payload).hexdigest()
        plan_ref['byte_size'] = len(payload)
        (target / 'request.json').write_text(json.dumps(request, indent=2, sort_keys=True) + '\n')
        result = GraphCompiler().compile(request, target)
        self.assertEqual(result['status'], 'succeeded', result)
        (target / 'graph.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')

    def test_unchanged_local_compilation_reports_unaffected_work(self):
        current = self.bundle('unchanged')
        report = review.review_bundles(self.base, current)
        self.assertEqual(report['kind'], 'director-graph-review')
        self.assertTrue(all(item['classification'] == 'unaffected' for item in report['requirements']))
        self.assertEqual(report['nodes']['stale'], [])

    def test_rewired_edge_explains_downstream_path(self):
        current = self.bundle('rewired')
        self.revise(current, lambda p: p['edges'].__setitem__(0,
            dict(source='resolve', target='inspect', artifact=p['edges'][0]['artifact'])))
        report = review.review_bundles(self.base, current)
        self.assertIn('reuse', report['nodes']['stale'])
        self.assertTrue(any(item['classification'] == 'downstream_invalidated'
                            for item in report['requirements']))
        self.assertTrue(report['paths'])

    def test_removed_node_is_reported(self):
        current = self.bundle('deleted')
        self.revise(current, lambda p: (p['nodes'].__delitem__(2), p['edges'].__delitem__(1)))
        report = review.review_bundles(self.base, current)
        self.assertIn('reuse', report['nodes']['removed'])

    def test_evidence_only_revision_changes_binding(self):
        current = self.bundle('evidence')
        self.revise(current, lambda p: p['requirements'][0]['evidence'].__setitem__(0,
            deepcopy(p['nodes'][0]['inputs'][0])))
        report = review.review_bundles(self.base, current)
        self.assertEqual(report['requirements'][0]['classification'], 'changed_binding')

    def test_mismatched_compiled_graph_is_rejected(self):
        current = self.bundle('mismatch')
        graph = json.loads((current / 'graph.json').read_text())
        graph['value']['nodes'][0]['id'] = 'forged-node'
        (current / 'graph.json').write_text(json.dumps(graph))
        with self.assertRaises(Exception):
            review.review_bundles(self.base, current)

    def test_changed_source_bytes_are_rejected(self):
        current = self.bundle('source-change')
        source = next((current / 'payloads').iterdir())
        source.write_bytes(source.read_bytes() + b'changed')
        with self.assertRaises(Exception):
            review.review_bundles(self.base, current)


if __name__ == '__main__':
    unittest.main()
