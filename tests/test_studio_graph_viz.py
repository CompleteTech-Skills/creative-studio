"""Dependency graph drawing: statuses, edge direction, escaping and hostile manifests."""
import errno
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from asset_library_contracts import seal
from rig_errors import RigError
import studio_graph_viz as viz

LOOKDEV = ROOT / 'examples/lookdev-contracts'
LOOK_SNAPSHOTS = ('pip 1.0.0', 'clay 1.0.0')


def lookdev(name):
    return json.loads((LOOKDEV / name).read_text(encoding='utf-8'))


def mermaid_labels(text):
    """Read labels back the way Mermaid does: split lines, then decode #N; codes."""
    found = {}
    for name, label in re.findall(r'(?m)^  (n\d+)\["([^"]*)"\]:::[a-z]+$', text):
        found[name] = [re.sub(r'#(\d+);', lambda code: chr(int(code[1])), line).replace('\u2060', '')
                       for line in label.split('<br/>')]
    return found


def dot_labels(text):
    """Read labels back the way Graphviz does: string escapes, then HTML entities."""
    found = {}
    for name, label in re.findall(r'(?m)^  (n\d+) \[label="((?:[^"\\\n]|\\.)*)", fillcolor="#\w{6}", '
                                  r'color="#\w{6}"\];$', text):
        lines = re.sub(r'\\(.)', lambda code: '\n' if code[1] == 'n' else code[1], label).split('\n')
        found[name] = [html.unescape(line) for line in lines]
    return found


class StudioGraphTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def write(self, path, value):
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def graph(self, *paths, **options):
        return viz.build_graph([self.root / path for path in paths], self.root, **options)

    def summary(self, graph):
        """Statuses by path or title, and edges between those names."""
        names = {node['id']: node['path'] or node['title'] for node in graph['nodes']}
        return ({names[node['id']]: node['status'] for node in graph['nodes']},
                {(names[edge['source']], names[edge['target']]): edge['stale'] for edge in graph['edges']})

    def code(self, *paths, **options):
        with self.assertRaises(RigError) as caught:
            self.graph(*paths, **options)
        return caught.exception.report['code']

    def cli(self, *arguments):
        output = io.TextIOWrapper(io.BytesIO(), encoding='ascii')
        with patch('sys.stdout', output), patch('sys.stderr', new_callable=io.StringIO) as errors:
            status = viz.main([str(item) for item in arguments])
            output.flush()
        return status, output.buffer.getvalue().decode('utf-8'), errors.getvalue()

    def rig(self, name, light_digest):
        """Write a lighting rig that pins one light."""
        rig = lookdev('studio.json')
        rig['dependencies'][0]['sha256'] = light_digest
        rig['lights'] = rig['dependencies']
        return self.write(name, rig)

    def look(self):
        """Write ceramic-look.json, which needs a material, a quality and a rig with one light."""
        digests = {name: self.write(name, lookdev(name)) for name in ('ceramic.json', 'draft.json', 'key.json')}
        digests['studio.json'] = self.rig('studio.json', digests['key.json'])
        look = lookdev('ceramic-look.json')
        for item in [*look['dependencies'], *look['materials'].values(), look['lighting'], look['quality']]:
            item['sha256'] = digests[item['path']]
        self.write('ceramic-look.json', look)

    def artifact(self, path, digest, **changes):
        return dict(dict(artifact_id=path.split('.')[0], kind='test', schema_version=1, semantic_version='1.0.0',
                         path=path, sha256=digest, byte_size=4, media_type='text/plain', provenance_ref=None,
                         fixture=True, dependencies=[]), **changes)

    def library(self, name, dependencies=(), **changes):
        value = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text(encoding='utf-8'))
        value['identity']['id'] = name
        value.update(changes)
        value['dependencies'] = [dict(target=target, purpose='geometry', required=True, origin='authored',
                                      relationship='direct', capabilities=[]) for target in dependencies]
        for item in value['files']:
            source = ROOT / 'examples/asset-library-foundation' / item['path']
            self.write(name + '/' + item['path'], source.read_bytes().replace(b'\r\n', b'\n'))
        value = seal(value)
        self.write(name + '/manifest.json', value)
        return dict(id=name, version=value['version'], sha256=value['manifest_sha256'])

    # Statuses and closure

    def test_a_manifest_closure_is_followed_and_verified(self):
        self.look()
        graph = self.graph('ceramic-look.json')
        self.assertEqual(graph['edges'], sorted(graph['edges'], key=lambda edge: (edge['source'], edge['target'])))
        statuses, edges = self.summary(graph)
        self.assertEqual(statuses, dict.fromkeys(('ceramic-look.json', 'ceramic.json', 'draft.json', 'key.json',
                                                  'studio.json'), 'verified') |
                         dict.fromkeys(LOOK_SNAPSHOTS, 'unchecked'))
        self.assertEqual(edges, {('ceramic.json', 'ceramic-look.json'): False,
                                 ('draft.json', 'ceramic-look.json'): False,
                                 ('studio.json', 'ceramic-look.json'): False, ('key.json', 'studio.json'): False,
                                 **{(name, 'ceramic-look.json'): False for name in LOOK_SNAPSHOTS}})
        look = lookdev('ceramic-look.json')
        for field in ('identity', 'style'):
            pin = look[field]
            snapshot = next(node for node in graph['nodes'] if node['kind'] == field + ' snapshot')
            self.assertEqual((snapshot['path'], snapshot['sha256']), (None, pin['sha256']))

    def test_a_changed_dependency_marks_everything_built_on_it(self):
        self.look()
        self.write('key.json', dict(lookdev('key.json'), name='Changed'))
        graph = self.graph('ceramic-look.json')
        statuses, edges = self.summary(graph)
        self.assertEqual(statuses, {'key.json': 'stale', 'studio.json': 'affected', 'ceramic-look.json': 'affected',
                                    'ceramic.json': 'verified', 'draft.json': 'verified'} |
                         dict.fromkeys(LOOK_SNAPSHOTS, 'unchecked'))
        self.assertEqual([edge for edge, stale in edges.items() if stale], [('key.json', 'studio.json')])
        self.assertEqual(viz.to_mermaid(graph).count('-.->|hash differs|'), 1)
        self.assertEqual(viz.to_dot(graph).count('style=dashed'), 1)
        shown = next(node for node in graph['nodes'] if node['path'] == 'key.json')
        self.assertEqual(shown['sha256'], hashlib.sha256((self.root / 'key.json').read_bytes()).hexdigest())

    def test_missing_and_invalid_dependencies(self):
        self.look()
        (self.root / 'draft.json').unlink()
        self.write('ceramic.json', dict(lookdev('ceramic.json'), version='one'))
        statuses, _ = self.summary(self.graph('ceramic-look.json'))
        self.assertEqual(statuses, {'draft.json': 'missing', 'ceramic.json': 'invalid', 'key.json': 'verified',
                                    'studio.json': 'verified', 'ceramic-look.json': 'affected'} |
                         dict.fromkeys(LOOK_SNAPSHOTS, 'unchecked'))
        # Matching bytes do not make up for a broken contract.
        self.rig('rig.json', self.write('key.json', dict(lookdev('key.json'), version='one')))
        self.assertEqual(self.summary(self.graph('rig.json'))[0], {'key.json': 'invalid', 'rig.json': 'affected'})

    def test_only_records_that_pin_the_old_bytes_are_affected(self):
        self.rig('before.json', self.write('key.json', lookdev('key.json')))
        self.rig('after.json', self.write('key.json', dict(lookdev('key.json'), name='Changed')))
        statuses, edges = self.summary(self.graph('before.json', 'after.json'))
        self.assertEqual(statuses, {'key.json': 'stale', 'before.json': 'affected', 'after.json': 'verified'})
        self.assertEqual(edges, {('key.json', 'before.json'): True, ('key.json', 'after.json'): False})

    def test_no_check_reads_only_the_named_manifests(self):
        self.look()
        for name in ('ceramic.json', 'draft.json', 'key.json'):
            (self.root / name).unlink()
        statuses, _ = self.summary(self.graph('ceramic-look.json', check_files=False))
        self.assertEqual(statuses, {'ceramic-look.json': 'verified', 'ceramic.json': 'unchecked',
                                    'draft.json': 'unchecked', 'studio.json': 'unchecked'} |
                         dict.fromkeys(LOOK_SNAPSHOTS, 'unchecked'))
        self.rig('other.json', 'f' * 64)
        graph = self.graph('studio.json', 'other.json', check_files=False)
        light = next(node for node in graph['nodes'] if node['path'] == 'key.json')
        self.assertEqual((light['status'], light['sha256']), ('stale', None))

    def test_a_cycle_of_changed_files_ends(self):
        for name, other in (('one', 'two'), ('two', 'one')):
            value = dict(lookdev('ceramic.json'), id=name)
            value['dependencies'] = [dict(id=other, version='1.0.0', path=other + '.json', sha256='0' * 64,
                                          kind='material3d')]
            self.write(name + '.json', value)
        statuses, edges = self.summary(self.graph('one.json'))
        self.assertEqual(statuses, {'one.json': 'stale', 'two.json': 'stale'})
        self.assertEqual(edges, {('one.json', 'two.json'): True, ('two.json', 'one.json'): True})

    def test_lookdev_graph_accepts_floats_that_round_to_integers(self):
        raw = (LOOKDEV / 'graph.json').read_bytes()
        for value in (b'1e-400', b'0.99999999999999999'):
            payload = raw.replace(b'"metallic","inputs":{},"type":"constant-float","value":0',
                                  b'"metallic","inputs":{},"type":"constant-float","value":' + value)
            self.assertNotEqual(payload, raw)
            digest = self.write('graph.json', payload)
            with self.subTest(value=value.decode(), mode='supplied'):
                statuses, edges = self.summary(self.graph('graph.json'))
                self.assertEqual((statuses, edges), ({'graph.json': 'verified'}, {}))
            with self.subTest(value=value.decode(), mode='followed'):
                self.look()
                ref = dict(id='graph', version='1.0.0', kind='material-graph3d', path='graph.json', sha256=digest)
                ceramic = dict(lookdev('ceramic.json'), graph=ref, dependencies=[ref])
                ceramic_digest = self.write('ceramic.json', ceramic)
                look = json.loads((self.root / 'ceramic-look.json').read_text(encoding='utf-8'))
                for item in (*look['dependencies'], *look['materials'].values()):
                    if item['path'] == 'ceramic.json':
                        item['sha256'] = ceramic_digest
                self.write('ceramic-look.json', look)
                statuses, edges = self.summary(self.graph('ceramic-look.json'))
                self.assertEqual(statuses['graph.json'], 'verified')
                self.assertEqual(statuses['ceramic.json'], 'verified')
                self.assertEqual(statuses['ceramic-look.json'], 'verified')
                self.assertFalse(edges['graph.json', 'ceramic.json'])

    # One test for each kind of owner

    def test_scene3d_project(self):
        source = ROOT / 'examples/scene3d-contracts'
        project = json.loads((source / 'project.json').read_text(encoding='utf-8'))
        project['dependency_lock'].append(dict(id='extra', version='1.0.0', path='extra.png', sha256='0' * 64,
                                               kind='texture'))
        self.assertIn('triangle.json', [item['path'] for item in project['dependency_lock']])
        project['assets'] = []
        self.write('project.json', project)
        for path in source.iterdir():
            if path.name not in ('project.json', 'README.md'):
                self.write(path.name, path.read_bytes().replace(b'\r\n', b'\n'))
        statuses, edges = self.summary(self.graph('project.json'))
        self.assertEqual(statuses.pop('extra.png'), 'missing')
        self.assertEqual(statuses.pop('project.json'), 'affected')
        self.assertEqual(set(statuses.values()), {'verified'})
        for edge in (('example-scene.json', 'example-shot.json'), ('example-shot.json', 'example-render.json'),
                     ('triangle.obj', 'triangle.json'), ('extra.png', 'project.json')):
            self.assertIn(edge, edges)
        # The lock repeats the whole closure; an asset that only scenes use is drawn from them.
        self.assertIn(('triangle.json', 'example-scene.json'), edges)
        self.assertNotIn(('triangle.json', 'project.json'), edges)
        locked_asset = next(pin for pin in project['dependency_lock'] if pin['path'] == 'triangle.json')
        locked_asset['sha256'] = '0' * 64
        self.write('project.json', project)
        _, edges = self.summary(self.graph('project.json'))
        self.assertTrue(edges['triangle.json', 'project.json'])
        self.assertFalse(edges['triangle.json', 'example-scene.json'])

    def test_scene3d_shot_rejects_rounded_integer_fps(self):
        source = ROOT / 'examples/scene3d-contracts'
        for path in source.iterdir():
            if path.name != 'README.md':
                self.write(path.name, path.read_bytes().replace(b'\r\n', b'\n'))
        raw = (self.root / 'example-shot.json').read_bytes()
        payload = raw.replace(b'"numerator":24', b'"numerator":24.0000000000000001')
        self.assertNotEqual(payload, raw)
        digest = self.write('example-shot.json', payload)
        self.assertEqual(self.code('example-shot.json'), 'SCENE3D_CONTRACT')
        project = json.loads((self.root / 'project.json').read_text(encoding='utf-8'))
        for item in (*project['shots'], *project['dependency_lock']):
            if item['path'] == 'example-shot.json':
                item['sha256'] = digest
        self.write('project.json', project)
        statuses, _ = self.summary(self.graph('project.json'))
        self.assertEqual(statuses['example-shot.json'], 'invalid')
        self.assertEqual(statuses['project.json'], 'affected')

    def test_scene3d_path_profile_for_mesh_and_lock(self):
        source = ROOT / 'examples/scene3d-contracts'
        mesh, locked = 'triangle\x7f.obj', 'extra\x7f.png'
        triangle = json.loads((source / 'triangle.json').read_text(encoding='utf-8'))
        digest = self.write(mesh, (source / 'triangle.obj').read_bytes())
        for ref in [triangle['content'], triangle['source'], *triangle['meshes']]:
            ref.update(path=mesh, sha256=digest)
        self.write('triangle.json', triangle)
        project = json.loads((source / 'project.json').read_text(encoding='utf-8'))
        project['dependency_lock'].append(dict(id='extra', version='1.0.0', kind='texture',
                                               path=locked, sha256=self.write(locked, b'rgba')))
        self.write('project.json', project)
        statuses, edges = self.summary(self.graph('triangle.json'))
        self.assertEqual(statuses, {mesh: 'verified', 'triangle.json': 'verified'})
        self.assertFalse(edges[mesh, 'triangle.json'])
        statuses, edges = self.summary(self.graph('project.json'))
        self.assertEqual(statuses[locked], 'verified')
        self.assertFalse(edges[locked, 'project.json'])

    def test_each_project_keeps_its_own_lock_only_dependencies(self):
        source = ROOT / 'examples/scene3d-contracts'
        project = json.loads((source / 'project.json').read_text(encoding='utf-8'))
        for path in source.iterdir():
            if path.name not in ('project.json', 'example-render.json', 'README.md'):
                self.write(path.name, path.read_bytes().replace(b'\r\n', b'\n'))
        self.write('project.json', project)
        self.write('second.json', dict(project, id='second'))
        for check_files, file_status, project_status in ((True, 'missing', 'affected'),
                                                        (False, 'unchecked', 'verified')):
            with self.subTest(check_files=check_files):
                options = dict(check_files=check_files)
                graph = self.graph('project.json', 'second.json', **options)
                self.assertEqual(graph, self.graph('second.json', 'project.json', **options))
                statuses, edges = self.summary(graph)
                self.assertEqual(statuses['example-render.json'], file_status)
                for user in ('project.json', 'second.json'):
                    alone, alone_edges = self.summary(self.graph(user, **options))
                    self.assertEqual(statuses[user], project_status)
                    self.assertEqual(statuses[user], alone[user])
                    self.assertEqual({edge for edge in edges if edge[1] == user},
                                     {edge for edge in alone_edges if edge[1] == user})
                    self.assertIn(('example-render.json', user), edges)

    def model3d_job(self):
        def file(path, payload, media):
            return dict(path=path, sha256=self.write(path, payload), bytes=len(payload), media_type=media)

        limits = json.loads((ROOT / 'examples/model3d-contracts/robotic.json').read_text(encoding='utf-8'))['limits']
        job = dict(schema_version=1, kind='model3d-job', id='job', version='1.0.0',
                   request=file('request.txt', b'request', 'text/plain'), asset_id='robot', status='completed',
                   attempts=1, maximum_attempts=1, outputs=[file('robot.glb', b'mesh', 'model/gltf-binary')],
                   error=None, dependencies=[], limits=limits)
        self.write('job.json', job)
        return job

    def test_project_lock_only_follows_confirmed_outputs(self):
        job = self.model3d_job()
        project = json.loads((ROOT / 'examples/scene3d-contracts/project.json').read_text(encoding='utf-8'))
        request = dict(id='request', kind='texture', version='1.0.0', path='request.txt',
                       sha256=job['request']['sha256'])
        for payload, check_files, direct in ((b'mesh', True, False), (b'edit', True, True), (b'mesh', False, True)):
            with self.subTest(payload=payload, check_files=check_files):
                robot = dict(project['assets'][0], path='robot.glb', sha256=self.write('robot.glb', payload))
                self.write('project.json', dict(project, assets=[robot], dependency_lock=[robot, request]))
                _, edges = self.summary(self.graph('project.json', 'job.json', check_files=check_files))
                self.assertEqual(('request.txt', 'project.json') in edges, direct)

    def test_model3d_outputs_point_away_from_the_record(self):
        job = self.model3d_job()
        statuses, edges = self.summary(self.graph('job.json'))
        self.assertEqual(set(statuses.values()), {'verified'})
        self.assertEqual(set(edges), {('request.txt', 'job.json'), ('job.json', 'robot.glb')})
        # An edited output is stale itself; the record that made it is not.
        edited = dict(job['outputs'][0], sha256=self.write('robot.glb', b'edit'))
        output = dict(edited, path='n.glb', sha256=self.write('n.glb', b'next'))
        self.write('next.json', dict(job, id='next', request=edited, outputs=[output]))
        statuses, edges = self.summary(self.graph('job.json', 'next.json'))
        self.assertEqual(statuses, {'request.txt': 'verified', 'job.json': 'verified', 'robot.glb': 'stale',
                                    'next.json': 'verified', 'n.glb': 'verified'})
        self.assertTrue(edges['job.json', 'robot.glb'])
        # A lost input reaches only the revision that the job made.
        (self.root / 'request.txt').unlink()
        statuses, edges = self.summary(self.graph('job.json', 'next.json'))
        self.assertEqual(statuses, {'request.txt': 'missing', 'job.json': 'affected', 'robot.glb': 'stale',
                                    'next.json': 'verified', 'n.glb': 'verified'})
        self.assertTrue(edges['job.json', 'robot.glb'])
        self.write('robot.glb', b'mesh')
        statuses, _ = self.summary(self.graph('job.json'))
        self.assertEqual(statuses, {'request.txt': 'missing', 'job.json': 'affected', 'robot.glb': 'affected'})

    def test_director_plan_steps_and_nested_evidence(self):
        proof = self.artifact('proof.txt', self.write('proof.txt', b'okay'))
        source = self.artifact('source.txt', self.write('source.txt', b'data'), provenance_ref=proof)

        def step(name):
            return dict(id=name, operation='FrameEvaluator.evaluate', inputs=[source], output_schema='evaluated-frame',
                        resource_class='cpu', native_owner='FrameEvaluator', required_capabilities=['native-cpu'],
                        estimated_seconds=1, requirement_ids=['produce'])

        plan = dict(schema_version=1, kind='execution-plan', state='planned',
                    requirements=[dict(id='produce', test='test', evidence=[])],
                    nodes=[step('b'), step('a')], edges=[dict(source='a', target='b', artifact=source)])
        self.write('plan.json', plan)
        statuses, edges = self.summary(self.graph('plan.json'))
        self.assertEqual(statuses, {'plan.json': 'verified', 'proof.txt': 'verified', 'source.txt': 'verified',
                                    'a': 'step', 'b': 'step'})
        self.assertEqual(set(edges), {('plan.json', 'a'), ('a', 'b'), ('source.txt', 'a'), ('source.txt', 'b'),
                                      ('proof.txt', 'source.txt')})
        (self.root / 'proof.txt').unlink()
        statuses, _ = self.summary(self.graph('plan.json'))
        self.assertEqual(statuses, {'plan.json': 'verified', 'proof.txt': 'missing', 'source.txt': 'affected',
                                    'a': 'affected', 'b': 'affected'})
        plan['edges'].append(dict(source='b', target='a', artifact=source))
        self.write('plan.json', plan)
        self.assertEqual(self.code('plan.json'), 'DIRECTOR_GRAPH_CYCLE')

    def test_director_evidence_follows_the_pinned_revision(self):
        def plan(name, source):
            step = dict(id=name, operation='FrameEvaluator.evaluate', inputs=[source], output_schema='evaluated-frame',
                        resource_class='cpu', native_owner='FrameEvaluator', required_capabilities=['native-cpu'],
                        estimated_seconds=1, requirement_ids=['produce'])
            self.write(name + '.json', dict(schema_version=1, kind='execution-plan', state='planned',
                                             requirements=[dict(id='produce', test='test', evidence=[])],
                                             nodes=[step], edges=[]))

        proof = self.artifact('proof.txt', '0' * 64)
        old = self.artifact('source.txt', '1' * 64, provenance_ref=proof)
        current = self.artifact('source.txt', self.write('source.txt', b'data'))
        plan('old', old)
        plan('current', current)
        alone, _ = self.summary(self.graph('current.json'))
        self.assertEqual(alone['current'], 'step')
        for payload in (None, b'edit'):
            with self.subTest(payload=payload):
                if payload:
                    self.write('proof.txt', payload)
                statuses, edges = self.summary(self.graph('old.json', 'current.json'))
                self.assertEqual(statuses['old'], 'affected')
                self.assertTrue(edges['source.txt', 'old'])
                self.assertEqual(statuses['current'], alone['current'])
                self.assertFalse(edges['source.txt', 'current'])
        # The same arrow can pin different proof bytes for each revision.
        matching = self.artifact('proof.txt', self.write('proof.txt', b'good'))
        plan('current', dict(current, dependencies=[matching]))
        statuses, edges = self.summary(self.graph('old.json', 'current.json'))
        self.assertTrue(edges['proof.txt', 'source.txt'])
        self.assertEqual(statuses['current'], 'step')
        (self.root / 'proof.txt').unlink()
        statuses, _ = self.summary(self.graph('old.json', 'current.json'))
        self.assertEqual(statuses['current'], 'affected')

    def compiled_result(self):
        documents = json.loads((ROOT / 'examples/director-contracts/contracts.json').read_text(encoding='utf-8'))
        return next(item for item in documents if item['kind'] == 'director-result' and
                    item['method'] == 'GraphCompiler.compile')

    def test_director_reports_are_step_payloads(self):
        for kind in ('director-procedural-assets', 'director-budget-ledger', 'director-project-v2'):
            with self.subTest(kind=kind):
                digest = self.write('assets.json', dict(schema_version=1, kind=kind))
                result = self.compiled_result()
                result['value']['nodes'][0]['inputs'] = [self.artifact('assets.json', digest)]
                self.write('result.json', result)
                statuses, edges = self.summary(self.graph('result.json'))
                self.assertEqual((statuses['assets.json'], statuses['fixture']), ('verified', 'step'))
                self.assertFalse(edges['assets.json', 'fixture'])
                self.assertEqual(self.code('assets.json'), 'STUDIO_GRAPH_KIND')
                self.write('assets.json', {})
                statuses, _ = self.summary(self.graph('result.json'))
                self.assertEqual((statuses['assets.json'], statuses['fixture']), ('stale', 'affected'))

    def test_compiled_director_graph(self):
        self.write('result.json', self.compiled_result())
        graph = self.graph('result.json')
        self.assertEqual(self.summary(graph), ({'result.json': 'verified', 'fixture': 'step'},
                                               {('result.json', 'fixture'): False}))
        self.assertEqual(next(node['title'] for node in graph['nodes'] if node['path']), 'GraphCompiler.compile')

    def test_planned_step_provenance_affects_both_graph_forms(self):
        result = self.compiled_result()
        proof = self.artifact('proof.txt', self.write('proof.txt', b'proof'))
        provenance = self.artifact('provenance.txt', self.write('provenance.txt', b'data'), dependencies=[proof])
        shared = self.artifact('shared.txt', self.write('shared.txt', b'data'))
        plan_nodes, compiled_nodes = [], []
        for name, refs in (('first', [provenance]), ('downstream', [])):
            metadata = dict(schema_version=2, estimated_usage=result['usage'], actual_usage=result['usage'],
                            retry_classification='unclassified', idempotency_key=name, execution_status='planned',
                            checkpoint_refs=[], output_artifacts=[], validation_results=[], provenance=refs,
                            failure_reason=None, native_job_ref=None)
            node = dict(id=name, operation='FrameEvaluator.evaluate', inputs=[shared], output_schema='evaluated-frame',
                        resource_class='cpu', native_owner='FrameEvaluator', execution_metadata=metadata)
            plan_nodes.append(dict(node, required_capabilities=['native-cpu'], estimated_seconds=1,
                                   requirement_ids=['produce']))
            compiled_nodes.append(dict(node, cache_key='0' * 64, gates=[]))
        edges = [dict(source='first', target='downstream', artifact=shared)]
        plan = dict(schema_version=2, kind='execution-plan', state='planned', nodes=plan_nodes, edges=edges,
                    requirements=[dict(id='produce', test='test', evidence=[])])
        result['value'].update(schema_version=2, nodes=compiled_nodes, edges=edges)
        self.write('plan.json', plan)
        self.write('result.json', result)
        for path in ('plan.json', 'result.json'):
            with self.subTest(path=path):
                self.write('provenance.txt', b'data')
                statuses, edges = self.summary(self.graph(path))
                self.assertEqual(statuses['provenance.txt'], 'verified')
                self.assertEqual(statuses['first'], 'step')
                self.assertFalse(edges['provenance.txt', 'first'])
                self.assertFalse(edges['proof.txt', 'provenance.txt'])
                self.write('provenance.txt', b'edit')
                statuses, edges = self.summary(self.graph(path))
                self.assertEqual((statuses['provenance.txt'], statuses['first'], statuses['downstream']),
                                 ('stale', 'affected', 'affected'))
                self.assertTrue(edges['provenance.txt', 'first'])

    def test_asset_library_versions_link_by_manifest_hash(self):
        base = self.library('base')
        self.library('user', [base])
        statuses, edges = self.summary(self.graph('user/manifest.json'))
        self.assertEqual(statuses['base 1.0.0'], 'unchecked')
        self.assertIn(('base 1.0.0', 'user/manifest.json'), edges)
        self.assertEqual(statuses['user/mesh/triangle.obj'], 'verified')
        statuses, edges = self.summary(self.graph('user/manifest.json', 'base/manifest.json'))
        self.assertNotIn('base 1.0.0', statuses)
        self.assertEqual(set(statuses.values()), {'verified'})
        self.assertFalse(edges['base/manifest.json', 'user/manifest.json'])
        metadata = json.loads((self.root / 'base/manifest.json').read_text())['metadata']
        provenance = json.loads((self.root / 'user/manifest.json').read_text())['provenance']
        self.library('child', provenance=dict(provenance, method='derived', parents=[base]))
        self.assertIn(('base 1.0.0', 'child/manifest.json'), self.summary(self.graph('child/manifest.json'))[1])
        self.library('base', metadata=dict(metadata, description='Changed'))
        statuses, edges = self.summary(self.graph('user/manifest.json', 'base/manifest.json'))
        self.assertEqual((statuses['base/manifest.json'], statuses['user/manifest.json']), ('stale', 'affected'))
        self.assertTrue(edges['base/manifest.json', 'user/manifest.json'])

    def test_asset_library_style_refs_link_and_check_manifest_hashes(self):
        style = self.library('style')
        metadata = json.loads((self.root / 'style/manifest.json').read_text())['metadata']
        self.library('user', metadata=dict(metadata, style_refs=[style]))
        statuses, edges = self.summary(self.graph('user/manifest.json'))
        self.assertEqual(statuses['style 1.0.0'], 'unchecked')
        self.assertFalse(edges['style 1.0.0', 'user/manifest.json'])
        paths = ('user/manifest.json', 'style/manifest.json')
        statuses, edges = self.summary(self.graph(*paths))
        self.assertEqual(statuses['user/manifest.json'], 'verified')
        self.assertFalse(edges['style/manifest.json', 'user/manifest.json'])
        self.library('style', metadata=dict(metadata, description='Changed style'))
        statuses, edges = self.summary(self.graph(*paths))
        self.assertEqual((statuses['style/manifest.json'], statuses['user/manifest.json']), ('stale', 'affected'))
        self.assertTrue(edges['style/manifest.json', 'user/manifest.json'])

    def test_asset_library_identical_copies_keep_their_own_payload_paths(self):
        self.library('base')
        manifest = self.root / 'base/manifest.json'
        payload = manifest.read_bytes()
        texture = lookdev('albedo.json')
        texture['file'] = dict(path='copy/manifest.json', bytes=len(payload),
                               sha256=self.write('copy/manifest.json', payload))
        self.write('texture.json', texture)
        statuses, edges = self.summary(self.graph('base/manifest.json', 'texture.json'))
        self.assertEqual((statuses['base/manifest.json'], statuses['copy/manifest.json']), ('verified', 'affected'))
        self.assertIn(('copy/mesh/triangle.obj', 'copy/manifest.json'), edges)
        self.assertIn(('copy/manifest.json', 'texture.json'), edges)
        changed = json.loads(payload)
        changed['metadata']['description'] = 'A distinct manifest'
        self.write('copy/manifest.json', seal(changed))
        self.assertEqual(self.code('base/manifest.json', 'copy/manifest.json'), 'STUDIO_GRAPH_DUPLICATE')

    def opencad_build(self):
        def file(path, payload):
            return dict(path=path, sha256=self.write(path, payload), bytes=len(payload))

        limits = dict(file_bytes=256 * 1024**2, total_bytes=1024**3, files=4096, vertices=1_000_000,
                      triangles=2_000_000, parts=4096, memory_bytes=2 * 1024**3, parameters=256, timeout_seconds=60)
        coordinates = json.loads((ROOT / 'examples/model3d-contracts/robotic.json').read_text(encoding='utf-8'))
        box = dict(minimum=[0, 0, 0], maximum=[1, 1, 1])
        return dict(schema_version=1, kind='opencad-build', id='bracket', version='1.0.0', spec=None,
                    source=dict(format='scad', file=file('bracket.scad', b'cube();')),
                    dependencies=[file('lib/screws.scad', b'// screws')],
                    coordinates=dict(source_basis='right-handed-z-up', unit='mm',
                                     target=coordinates['coordinate_system']),
                    parameters={}, tessellation=None, tools=[dict(name='openscad', version=None)],
                    artifacts=[dict(format='glb', file=file('bracket.glb', b'mesh'))],
                    parts=[dict(id='body', name='Body', vertices=8, triangles=12, bounds_m=box)], limits=limits)

    def check_opencad(self):
        statuses, edges = self.summary(self.graph('build.json'))
        self.assertEqual(set(statuses.values()), {'verified'})
        self.assertEqual(set(edges), {('bracket.scad', 'build.json'), ('lib/screws.scad', 'build.json'),
                                      ('build.json', 'bracket.glb')})

    def test_opencad_build_with_a_stand_in_validator(self):
        self.write('build.json', self.opencad_build())
        module = ModuleType('opencad_contracts')
        seen = []
        module.validate_contract = seen.append
        with patch.dict(sys.modules, opencad_contracts=module):
            self.check_opencad()
        self.assertEqual([item['id'] for item in seen], ['bracket'])

    def test_opencad_build_with_optional_contracts(self):
        build = self.opencad_build()
        self.write('build.json', build)
        if viz._opencad() is None:
            self.assertEqual(self.code('build.json'), 'STUDIO_GRAPH_KIND')
            return
        self.check_opencad()
        self.write('build.json', dict(build, parts=[]))
        self.assertEqual(self.code('build.json'), 'OPENCAD_PARTS')

    def test_opencad_records_need_the_opencad_contracts(self):
        self.write('build.json', self.opencad_build())
        with patch.object(viz, '_opencad', return_value=None):
            self.assertEqual(self.code('build.json'), 'STUDIO_GRAPH_KIND')

    # Text output

    def test_exact_text_is_independent_of_order_and_location(self):
        digest = self.write('key.json', lookdev('key.json'))
        own = self.rig('studio.json', digest)
        graph = self.graph('studio.json')
        self.assertEqual(viz.to_mermaid(graph), '\n'.join([
            'flowchart LR',
            '  n1["key 1.0.0<br/>light3d<br/>key.json<br/>sha256 %s<br/>status verified"]:::verified' % digest[:12],
            '  n2["studio 1.0.0<br/>lighting-rig3d<br/>studio.json<br/>sha256 %s<br/>status verified"]:::verified'
            % own[:12],
            '  n1 --> n2',
            '  classDef verified fill:#d5f5e3,stroke:#1e8449,color:#000000', '']))
        self.assertEqual(viz.to_dot(graph), '\n'.join([
            'digraph studio {', '  graph [rankdir=LR, charset="UTF-8"];',
            '  node [shape=box, style=filled, fontcolor="#000000"];',
            '  n1 [label="key 1.0.0\\nlight3d\\nkey.json\\nsha256 %s\\nstatus verified", fillcolor="#d5f5e3", '
            'color="#1e8449"];' % digest[:12],
            '  n2 [label="studio 1.0.0\\nlighting-rig3d\\nstudio.json\\nsha256 %s\\nstatus verified", '
            'fillcolor="#d5f5e3", color="#1e8449"];' % own[:12],
            '  n1 -> n2;', '}', '']))
        self.assertEqual(self.graph('studio.json', 'key.json'), self.graph('key.json', 'studio.json'))
        outputs = {subprocess.run(
            [sys.executable, str(ROOT / 'scripts/studio_graph_viz.py'), '--file', 'studio.json'], cwd=self.root,
            env=dict(os.environ, PYTHONHASHSEED=seed), capture_output=True, check=True).stdout for seed in '12'}
        self.assertEqual(outputs, {viz.to_mermaid(graph).encode()})

    def test_labels_survive_both_languages(self):
        titles = ['a"b', 'x"] --> evil["y', '%%{init: {"theme":"dark"}}%%', 'click n1 "javascript:alert(1)"',
                  '<img src=x onerror=alert(1)>', 'a&lt;b & c;', '#35; #quot;', 'style x:#"y";', 'classDef z:"q";',
                  '`**bold** _it_`', 'end', '\\N \\G', 'trail\\', '", shape="star', '{{x}} | y', '$$$$x$$$$', 'fa:fa-car',
                  'naïve 日本', '1. intro.png', '2) next.png', '- notes', '* notes', '+ notes', '  # Heading']
        graph = dict(edges=[], nodes=[dict(id='n%d' % index, title=title, kind=None, path=None, sha256=None,
                                           status='verified') for index, title in enumerate(titles, 1)])
        expected = {'n%d' % index: [title, 'status verified'] for index, title in enumerate(titles, 1)}
        text = viz.to_mermaid(graph)
        self.assertEqual(mermaid_labels(text), expected)
        self.assertEqual(dot_labels(viz.to_dot(graph)), expected)
        # Nothing but codes, plain text and line breaks is left for Mermaid to interpret.
        for label in re.findall(r'\["(.*)"\]:::', text):
            self.assertRegex(re.sub(r'#\d+;|<br/>', '', label), r'^[A-Za-z0-9 ./\x80-\U0010ffff-]*$')
        # Mermaid decodes first and then looks for formulas and icons.
        decoded = re.sub(r'#(\d+);', lambda code: chr(int(code[1])), text)
        self.assertNotIn('$$', decoded)
        self.assertNotIn(':fa-', decoded)
        for marker in titles[-6:]:
            self.assertNotIn('["' + marker + '<br/>', decoded)

    def test_characters_that_hide_or_reorder_text_are_spelled_out(self):
        node = dict(id='n1', title='a\u202eb\nc\u2028d\x00', kind=None, path=None, sha256=None, status='verified')
        for render, read in ((viz.to_mermaid, mermaid_labels), (viz.to_dot, dot_labels)):
            text = render(dict(nodes=[node], edges=[]))
            self.assertEqual(read(text)['n1'][0], 'aU+202EbU+000AcU+2028dU+0000')

    def test_a_hostile_file_name_from_a_real_manifest(self):
        name = "tex/a#b;&c'[d]{e}%%(f)$$`g`\u202e--.png"
        texture = lookdev('albedo.json')
        texture['file'] = dict(path=name, sha256='0' * 64, bytes=1)
        self.write('texture.json', texture)
        graph = self.graph('texture.json')
        self.assertEqual(self.summary(graph)[0], {name: 'missing', 'texture.json': 'affected'})
        shown = name.replace('\u202e', 'U+202E')
        self.assertIn([shown, 'sha256 ' + '0' * 12, 'status missing'], mermaid_labels(viz.to_mermaid(graph)).values())
        self.assertIn([shown, 'sha256 ' + '0' * 12, 'status missing'], dot_labels(viz.to_dot(graph)).values())

    # Hostile input

    def test_rejected_manifests(self):
        for payload, code in [(b'{"kind": 1', 'RIG_JSON'), (b'{"kind":"look3d","kind":"look3d"}', 'RIG_JSON_DUPLICATE'),
                              (b'{"kind":"look3d","x":NaN}', 'RIG_NONFINITE'), (b'[' * 100_000, 'RIG_JSON'),
                              (b'[]', 'STUDIO_GRAPH_KIND'), (b'{"kind":["look3d"]}', 'STUDIO_GRAPH_KIND'),
                              (b'{"kind":"hatch-3d-rig"}', 'STUDIO_GRAPH_KIND'), (b'\xff\xfe', 'RIG_JSON'),
                              (b'{"kind":"look3d"}', 'LOOKDEV_SCHEMA'), (b'{"kind":"director-x"}', 'STUDIO_GRAPH_KIND'),
                              (b'{"kind":"director-project"}', 'DIRECTOR_SCHEMA'),
                              (b'{"kind":"execution-plan"}', 'DIRECTOR_GRAPH_SCHEMA'),
                              (b'{"kind":"asset-library-version"}', 'LIBRARY_SCHEMA'),
                              (b'{"kind":"model3d-job"}', 'MODEL3D_SCHEMA'),
                              (b'{"kind":"scene3d-scene"}', 'SCENE3D_CONTRACT')]:
            with self.subTest(payload=payload[:40]):
                self.write('bad.json', payload)
                self.assertEqual(self.code('bad.json'), code)
        self.write('bad.txt', b'{}')
        self.assertEqual(self.code('bad.txt'), 'STUDIO_GRAPH_INPUT')
        self.assertEqual(self.code('absent.json'), 'RIG_MISSING_ASSET')

    def test_unreadable_json_that_a_manifest_pins_is_invalid(self):
        texture = lookdev('albedo.json')
        for payload, status in ((b'{"a":1,"a":2}', 'invalid'), (b'[' * 100_000, 'invalid'), (b'[1]', 'verified'),
                                (b'{"kind":"unknown"}', 'verified'), (b'[' * 65 + b'0' + b']' * 65, 'invalid')):
            with self.subTest(payload=payload[:20]):
                texture['file'] = dict(path='x.json', sha256=self.write('x.json', payload), bytes=len(payload))
                self.write('texture.json', texture)
                self.assertEqual(self.summary(self.graph('texture.json'))[0]['x.json'], status)

    def test_portable_paths_can_start_with_a_space(self):
        name = ' textures/ albedo.png'
        texture = lookdev('albedo.json')
        texture['file'] = dict(path=name, sha256=self.write(name, b'rgba'), bytes=4)
        self.write('texture.json', texture)
        statuses, edges = self.summary(self.graph('texture.json'))
        self.assertEqual(statuses, {name: 'verified', 'texture.json': 'verified'})
        self.assertFalse(edges[name, 'texture.json'])

    def test_paths_cannot_leave_the_root(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        (Path(outside.name) / 'key.json').write_text(json.dumps(lookdev('key.json')))
        self.assertEqual(self.code(Path(outside.name) / 'key.json'), 'STUDIO_GRAPH_PATH')
        texture = lookdev('albedo.json')
        for path in ('../secret.png', '/etc/passwd', 'a/../../b.png', 'C:/x.png'):
            with self.subTest(path=path):
                texture['file'] = dict(path=path, sha256='0' * 64, bytes=1)
                self.write('texture.json', texture)
                self.assertEqual(self.code('texture.json'), 'LOOKDEV_SCHEMA')
        texture['file'] = dict(path='link.png', sha256='0' * 64, bytes=1)
        self.write('texture.json', texture)
        try:
            (self.root / 'link.png').symlink_to(Path(outside.name) / 'key.json')
        except OSError as exc:
            if os.name == 'nt' and exc.winerror == 1314:
                return  # This Windows account cannot create symlinks.
            raise
        graph = self.graph('texture.json')
        self.assertEqual(self.summary(graph)[0]['link.png'], 'invalid')
        self.assertEqual(next(node['sha256'] for node in graph['nodes'] if node['path'] == 'link.png'), '0' * 64)

    def test_symlink_loop_is_invalid_or_a_named_input_error(self):
        link = self.root / 'key.json'
        try:
            link.symlink_to(link.name)
        except OSError as exc:
            if os.name == 'nt' and exc.winerror == 1314:
                return
            raise
        self.rig('studio.json', '0' * 64)
        with self.subTest(case='followed'):
            self.assertEqual(self.summary(self.graph('studio.json'))[0],
                             {'key.json': 'invalid', 'studio.json': 'affected'})
        for args in (('--file', link), ('--file', link / 'child.json'),
                     ('--file', self.root / 'studio.json', '--root', link)):
            with self.subTest(args=args):
                status, output, errors = self.cli(*args)
                self.assertEqual((status, output, json.loads(errors)['ok']), (2, '', False))
                self.assertNotIn(self.root.name, errors)

    def test_file_limit_counts_each_named_or_followed_path_once(self):
        self.rig('studio.json', self.write('key.json', lookdev('key.json')))
        for paths in (('studio.json',), ('studio.json', 'key.json')):
            for check in (False, True):
                with self.subTest(paths=paths, check=check), patch.dict(viz.LIMITS, files=1):
                    self.assertEqual(self.code(*paths, check_files=check), 'STUDIO_GRAPH_LIMIT')
        with patch.dict(viz.LIMITS, files=2):
            self.assertEqual(self.graph('studio.json', 'key.json', 'studio.json'), self.graph('studio.json'))
            self.rig('a.json', '0' * 64)
            self.assertEqual(len(self.graph('a.json', 'key.json')['nodes']), 2)
        with patch.dict(viz.LIMITS, files=0):
            self.assertEqual(self.code('absent.json'), 'STUDIO_GRAPH_LIMIT')

    def test_limits(self):
        self.look()
        for name, value in (('files', 3), ('nodes', 4), ('edges', 3), ('total_bytes', 1000)):
            with self.subTest(limit=name), patch.dict(viz.LIMITS, {name: value}):
                self.assertEqual(self.code('ceramic-look.json'), 'STUDIO_GRAPH_LIMIT')

    def test_owner_manifest_source_byte_limits(self):
        def pad(raw, size):
            return raw + b' ' * (size - len(raw))

        # Lookdev: 2 MiB source limit (named and hash-matched followed).
        key_raw = (LOOKDEV / 'key.json').read_bytes()
        lookdev_limit = viz.lookdev_contracts.MAX_RESOURCE_BYTES
        for size, ok in ((lookdev_limit, True), (lookdev_limit + 1, False)):
            with self.subTest(family='lookdev', size=size):
                digest = self.write('key.json', pad(key_raw, size))
                self.rig('studio.json', digest)
                if ok:
                    statuses, edges = self.summary(self.graph('key.json'))
                    self.assertEqual(statuses, {'key.json': 'verified'})
                    statuses, edges = self.summary(self.graph('studio.json'))
                    self.assertEqual(statuses, {'key.json': 'verified', 'studio.json': 'verified'})
                    self.assertFalse(edges['key.json', 'studio.json'])
                else:
                    with self.subTest(mode='named'):
                        self.assertEqual(self.code('key.json'), 'LOOKDEV_LIMIT')
                        status, output, errors = self.cli('--file', self.root / 'key.json')
                        self.assertEqual((status, output, json.loads(errors)['error']['code']),
                                         (2, '', 'LOOKDEV_LIMIT'))
                        self.assertNotIn(self.root.name, errors)
                    with self.subTest(mode='followed'):
                        statuses, edges = self.summary(self.graph('studio.json'))
                        self.assertEqual(statuses, {'key.json': 'invalid', 'studio.json': 'affected'})
                        self.assertFalse(edges['key.json', 'studio.json'])

        # Asset-library: 1 MiB source limit (named and hash-matched followed).
        self.library('base')
        lib_raw = (self.root / 'base/manifest.json').read_bytes()
        lib_limit = viz.asset_library_contracts.MAX_MANIFEST_BYTES
        texture = lookdev('albedo.json')
        for size, ok in ((lib_limit, True), (lib_limit + 1, False)):
            with self.subTest(family='asset-library', size=size):
                padded = pad(lib_raw, size)
                digest = self.write('base/manifest.json', padded)
                texture['file'] = dict(path='base/manifest.json', sha256=digest, bytes=len(padded))
                self.write('texture.json', texture)
                if ok:
                    statuses, _ = self.summary(self.graph('base/manifest.json'))
                    self.assertEqual(statuses['base/manifest.json'], 'verified')
                    statuses, edges = self.summary(self.graph('texture.json'))
                    self.assertEqual((statuses['base/manifest.json'], statuses['texture.json']),
                                     ('verified', 'verified'))
                    self.assertFalse(edges['base/manifest.json', 'texture.json'])
                else:
                    with self.subTest(mode='named'):
                        self.assertEqual(self.code('base/manifest.json'), 'LIBRARY_LIMIT')
                    with self.subTest(mode='followed'):
                        statuses, edges = self.summary(self.graph('texture.json'))
                        self.assertEqual(statuses['base/manifest.json'], 'invalid')
                        self.assertEqual(statuses['texture.json'], 'affected')
                        self.assertFalse(edges['base/manifest.json', 'texture.json'])

        # Scene3D: 16 MiB source limit (named and hash-matched followed).
        source = ROOT / 'examples/scene3d-contracts'
        for path in source.iterdir():
            if path.name != 'README.md':
                self.write(path.name, path.read_bytes().replace(b'\r\n', b'\n'))
        shot_raw = (self.root / 'example-shot.json').read_bytes()
        scene_limit = viz.scene3d_contracts.MAX_DOCUMENT_BYTES
        for size, ok in ((scene_limit, True), (scene_limit + 1, False)):
            with self.subTest(family='scene3d', size=size):
                digest = self.write('example-shot.json', pad(shot_raw, size))
                render = json.loads((source / 'example-render.json').read_text(encoding='utf-8'))
                render['shot']['sha256'] = digest
                render_digest = self.write('example-render.json', render)
                project = json.loads((source / 'project.json').read_text(encoding='utf-8'))
                for item in (*project['shots'], *project['dependency_lock']):
                    if item['path'] == 'example-shot.json':
                        item['sha256'] = digest
                    elif item['path'] == 'example-render.json':
                        item['sha256'] = render_digest
                self.write('project.json', project)
                if ok:
                    self.assertEqual(self.summary(self.graph('example-shot.json'))[0]['example-shot.json'], 'verified')
                    statuses, edges = self.summary(self.graph('project.json'))
                    self.assertEqual(statuses['example-shot.json'], 'verified')
                    self.assertEqual(statuses['example-render.json'], 'verified')
                    self.assertEqual(statuses['project.json'], 'verified')
                    self.assertFalse(edges['example-shot.json', 'project.json'])
                else:
                    with self.subTest(mode='named'):
                        self.assertEqual(self.code('example-shot.json'), 'SCENE3D_CONTRACT')
                    with self.subTest(mode='followed'):
                        statuses, edges = self.summary(self.graph('project.json'))
                        self.assertEqual(statuses['example-shot.json'], 'invalid')
                        self.assertEqual(statuses['example-render.json'], 'affected')
                        self.assertEqual(statuses['project.json'], 'affected')
                        self.assertFalse(edges['example-shot.json', 'project.json'])
                        self.assertFalse(edges['example-shot.json', 'example-render.json'])

        # Director: respects director_contracts.MAX_BYTES.
        self.write('result.json', self.compiled_result())
        result_size = (self.root / 'result.json').stat().st_size
        with self.subTest(family='director'), patch.object(viz.director_contracts, 'MAX_BYTES', result_size - 1):
            with self.subTest(mode='named'):
                self.assertEqual(self.code('result.json'), 'DIRECTOR_LIMIT')
            with self.subTest(mode='followed'):
                digest = hashlib.sha256((self.root / 'result.json').read_bytes()).hexdigest()
                texture['file'] = dict(path='result.json', sha256=digest, bytes=result_size)
                self.write('texture.json', texture)
                statuses, edges = self.summary(self.graph('texture.json'))
                self.assertEqual(statuses, {'result.json': 'invalid', 'texture.json': 'affected'})
                self.assertFalse(edges['result.json', 'texture.json'])

        # Plain non-manifest JSON files larger than owner manifest limits remain verified.
        with self.subTest(family='plain-json'):
            plain = pad(b'{"kind":"unknown"}', lookdev_limit + 1)
            texture['file'] = dict(path='plain.json', sha256=self.write('plain.json', plain), bytes=len(plain))
            self.write('texture.json', texture)
            statuses, edges = self.summary(self.graph('texture.json'))
            self.assertEqual(statuses, {'plain.json': 'verified', 'texture.json': 'verified'})
            self.assertFalse(edges['plain.json', 'texture.json'])

    # Command line

    def test_io_errors_omit_local_paths(self):
        manifest = self.root / 'key.json'
        self.write('key.json', lookdev('key.json'))
        status, output, errors = self.cli('--file', manifest, '--output', self.root / 'absent' / 'graph.dot')
        self.assertEqual((status, output), (2, ''))
        self.assertNotIn(self.root.name, errors)
        error = json.loads(errors)['error']
        self.assertEqual((error['code'], error['errno']), ('STUDIO_GRAPH_IO', errno.ENOENT))

    def test_payload_io_errors_omit_local_paths(self):
        manifest = self.root / 'key.json'
        self.write('key.json', lookdev('key.json'))
        with patch('rig_errors.os.open', side_effect=PermissionError(errno.EACCES, 'denied', str(manifest))):
            status, output, errors = self.cli('--file', manifest)
        self.assertEqual((status, output), (2, ''))
        self.assertNotIn(self.root.name, errors)
        self.assertEqual(json.loads(errors)['error']['errno'], errno.EACCES)

    def test_command_line(self):
        self.look()
        manifest = self.root / 'ceramic-look.json'
        status, output, errors = self.cli('--file', manifest)
        self.assertEqual((status, errors), (0, ''))
        self.assertEqual(output, viz.to_mermaid(self.graph('ceramic-look.json')))
        self.assertNotIn(str(self.root), output)
        target = self.root / 'graph.dot'
        status, output, _ = self.cli('--file', manifest, '--format', 'dot', '--output', target)
        report = json.loads(output)
        self.assertEqual(target.read_bytes(), viz.to_dot(self.graph('ceramic-look.json')).encode())
        self.assertEqual((status, report['ok'], report['nodes'], report['edges'], report['statuses']['verified'],
                          report['statuses']['unchecked']), (0, True, 7, 6, 5, 2))
        self.assertEqual(report['sha256'], hashlib.sha256(target.read_bytes()).hexdigest())
        before = manifest.read_bytes()
        status, output, errors = self.cli('--file', manifest, '--output', manifest)
        self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', 'STUDIO_GRAPH_OUTPUT'))
        self.assertEqual(json.loads(errors)['error']['message'], 'The output file already exists.')
        self.assertEqual(manifest.read_bytes(), before)
        status, output, errors = self.cli('--file', self.root / 'absent.json')
        self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', 'RIG_MISSING_ASSET'))


if __name__ == '__main__':
    unittest.main()
