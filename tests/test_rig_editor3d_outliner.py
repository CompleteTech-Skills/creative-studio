"""Read-only Editor3D outliner contracts over a verified Scene3D snapshot."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from editor3d_contracts import contract_hash
from editor3d_outliner import build_outliner, format_tree
from rig_errors import RigError


def example(name):
    import json
    return json.loads((ROOT / 'examples/editor3d-contracts' / (name + '.json')).read_text())


def fixture():
    project, scene, session = (example('project'), example('scene'), example('session'))
    root = example('node')
    root.update(id='editor-root', native_node_id='root', node_type='group', parent=None,
                sibling_order=0, collections=['locked'])
    first = deepcopy(root)
    first.update(id='editor-first', native_node_id='first', parent='editor-root',
                 node_type='mesh', sibling_order=1, editor_metadata={'label':'Same', 'notes':''})
    second = deepcopy(first)
    second.update(id='editor-second', native_node_id='second', sibling_order=0)
    nodes = [root, first, second]
    for item in nodes:
        item['native'] = deepcopy(scene['native'])
    scene['nodes'] = [dict(id=n['id'], sha256=contract_hash(n)) for n in nodes]
    scene['collections'] = ['locked']
    project['scenes'] = [dict(id=scene['id'], sha256=contract_hash(scene))]
    session['base_project_sha256'] = contract_hash(project)
    native = dict(schema_version=1, kind='scene3d-scene', id='native-scene', version='1.0.0',
        name='Native scene', description='fixture', revision=0,
        coordinate_system=dict(handedness='right', right='+X', up='+Y', forward='+Z', unit='meter',
            angles='radian', quaternion='XYZW', matrices='column-vectors', time='second'),
        roots=['root'], nodes=[], world=dict(coordinate_system=dict(handedness='right', right='+X', up='+Y', forward='+Z', unit='meter',
            angles='radian', quaternion='XYZW', matrices='column-vectors', time='second'), background=[0,0,0], exposure=0, environment=None, metadata={}),
        collections=[dict(id='locked', name='Locked', visible=True, editor_visible=True, render_visible=True, locked=True)],
        layers=[], cameras=[], lights=[], recipes=[], dependencies=[], bounds=None, shots=[], continuity=[], metadata={},
        provenance=dict(origin='procedural-fixture', fixture=True, tool='test', inputs=[], attribution='Test', license='CC0-1.0'))
    from scene3d_example import node as native_node
    nr, na, nb = native_node('root'), native_node('first', parent='root'), native_node('second', parent='root')
    nr['name'] = 'Parent'; nr['visible'] = False; nr['render']['visible'] = False; nr['collections'] = ['locked']
    na['name'] = nb['name'] = 'Duplicate'
    na['collections'] = nb['collections'] = ['locked']
    native['nodes'] = [nr, na, nb]
    session['selection'] = ['editor-first']
    return project, [scene], nodes, session, native


class Editor3DOutlinerTests(unittest.TestCase):
    def test_tree_uses_editor_identity_and_sibling_order_and_native_evaluation(self):
        project, scenes, nodes, session, native = fixture()
        result = build_outliner(project, scenes, nodes, session, native)
        self.assertEqual([n['id'] for n in result['nodes']], ['editor-root', 'editor-second', 'editor-first'])
        self.assertEqual([n['native_id'] for n in result['nodes']], ['root', 'second', 'first'])
        self.assertEqual([n['name'] for n in result['nodes']].count('Duplicate'), 2)
        self.assertTrue(all(not n['editor_visible'] and not n['render_visible'] for n in result['nodes']))
        self.assertTrue(result['nodes'][2]['selected'])
        self.assertIn('locked', result['nodes'][2]['collections'])
        self.assertTrue(result['nodes'][2]['editing_disabled_reason'])
        self.assertIn('Duplicate', format_tree(result))

    def test_rejects_stale_session_or_mismatched_native_snapshot(self):
        project, scenes, nodes, session, native = fixture()
        stale = deepcopy(session); stale['base_revision'] += 1
        with self.assertRaises(RigError):
            build_outliner(project, scenes, nodes, stale, native)
        mismatched = deepcopy(native); mismatched['id'] = 'another-scene'
        with self.assertRaises(RigError):
            build_outliner(project, scenes, nodes, session, mismatched)

    def test_duplicate_editor_native_bindings_are_rejected(self):
        project, scenes, nodes, session, native = fixture()
        nodes[2]['native_node_id'] = 'first'
        scenes[0]['nodes'] = [dict(id=n['id'], sha256=contract_hash(n)) for n in nodes]
        project['scenes'][0]['sha256'] = contract_hash(scenes[0])
        session['base_project_sha256'] = contract_hash(project)
        with self.assertRaises(RigError):
            build_outliner(project, scenes, nodes, session, native)

    def test_reports_editor_only_lock_and_native_or_editor_nonselectable(self):
        project, scenes, nodes, session, native = fixture()
        native['collections'][0]['locked'] = False
        for native_node in native['nodes']:
            native_node['visible'] = True
            native_node['render']['visible'] = True
            native_node['locked'] = False
            native_node['selectable'] = True
        for item in nodes:
            item['locked'] = False
            item['selectable'] = True

        def resign():
            scenes[0]['nodes'] = [dict(id=n['id'], sha256=contract_hash(n)) for n in nodes]
            project['scenes'][0]['sha256'] = contract_hash(scenes[0])
            session['base_project_sha256'] = contract_hash(project)

        resign()
        baseline = {n['id']: n for n in build_outliner(project, scenes, nodes, session, native)['nodes']}
        self.assertEqual(baseline['editor-first']['editing_disabled_reason'], 'outliner is read-only')
        self.assertEqual(baseline['editor-second']['editing_disabled_reason'], 'outliner is read-only')

        # Editor-only lock on editor-first while native node and collections remain unlocked.
        nodes[1]['locked'] = True
        resign()
        editor_locked = {n['id']: n for n in build_outliner(project, scenes, nodes, session, native)['nodes']}
        self.assertIn('locked', editor_locked['editor-first']['editing_disabled_reason'])
        self.assertEqual(editor_locked['editor-second']['editing_disabled_reason'], 'outliner is read-only')

        # Native-only and editor-only non-selectable flags are both reported.
        nodes[1]['locked'] = False
        nodes[1]['selectable'] = False
        native['nodes'][2]['selectable'] = False
        resign()
        nonselectable = {n['id']: n for n in build_outliner(project, scenes, nodes, session, native)['nodes']}
        self.assertIn('not selectable', nonselectable['editor-first']['editing_disabled_reason'])
        self.assertIn('not selectable', nonselectable['editor-second']['editing_disabled_reason'])
        self.assertEqual(nonselectable['editor-root']['editing_disabled_reason'], 'outliner is read-only')


if __name__ == '__main__':
    unittest.main()
