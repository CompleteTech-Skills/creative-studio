"""Read-only hierarchy view over validated Editor3D and Scene3D state."""
from __future__ import annotations

from collections import defaultdict

from editor3d_contracts import validate_runtime_state
from rig_errors import RigError
from scene3d_contracts import validate_document
from scene3d_graph import SceneGraph


def _fail(message, code='EDITOR3D_OUTLINER'):
    raise RigError(code, message, stage='editor3d-outliner')


def build_outliner(project, scenes, nodes, session, native_scene):
    """Return an ordered, read-only outliner for the session's active scene.

    Runtime validation binds the editor documents to the saved project. The
    native document is validated independently and then joined by the active
    editor scene's native identity and every editor node's native node ID.
    """
    validate_runtime_state(session, project, scenes, nodes)
    if session['kind'] != 'editor3d-session':
        _fail('A validated editor session is required.', 'EDITOR3D_RUNTIME')
    active_id = session['active_scene']
    if active_id is None:
        return {'project_id': project['id'], 'active_scene': None,
                'native_scene_id': None, 'nodes': []}
    scene_by_id = {item['id']: item for item in scenes}
    scene = scene_by_id[active_id]
    try:
        native = validate_document(native_scene, 'scene')
    except (ValueError, TypeError) as exc:
        raise RigError('SCENE3D_SNAPSHOT', 'Native scene snapshot is invalid.', stage='editor3d-outliner') from exc
    reference = scene['native']
    if native['id'] != reference['id'] or native['version'] != reference['version']:
        _fail('Native scene identity differs from the active editor scene binding.', 'SCENE3D_SNAPSHOT')

    active_nodes = [item for item in nodes if item['scene_id'] == active_id]
    editor_by_id = {item['id']: item for item in active_nodes}
    native_by_id = {item['id']: item for item in native['nodes']}
    native_ids = [item['native_node_id'] for item in active_nodes]
    if len(native_ids) != len(set(native_ids)) or set(native_ids) != set(native_by_id):
        _fail('Editor node bindings do not uniquely match the native scene node set.', 'EDITOR3D_BINDING')
    for binding in active_nodes:
        if binding['native']['id'] != native['id']:
            _fail('Editor node refers to a different native scene.', 'EDITOR3D_BINDING')
        authored = native_by_id[binding['native_node_id']]
        parent = editor_by_id.get(binding['parent']) if binding['parent'] is not None else None
        if (parent['native_node_id'] if parent else None) != authored['parent']:
            _fail('Editor and native parent relationships differ.', 'EDITOR3D_BINDING')
        if binding['collections'] != authored['collections']:
            _fail('Editor and native collection memberships differ.', 'EDITOR3D_BINDING')

    graph = SceneGraph(native)
    evaluated = graph.evaluate_base(aggregate_bounds=False)
    children = defaultdict(list)
    roots = []
    for item in active_nodes:
        if item['parent'] is None:
            roots.append(item)
        else:
            children[item['parent']].append(item)
    for siblings in [roots, *children.values()]:
        siblings.sort(key=lambda item: (item['sibling_order'], item['id']))
    selected = set(session['selection'])
    rows = []

    def visit(binding, depth):
        state = evaluated[binding['native_node_id']]
        native_node = native_by_id[binding['native_node_id']]
        reasons = ['outliner is read-only']
        if not state['editor_visible']:
            reasons.append('hidden in editor')
        if binding['locked'] or state['locked']:
            reasons.append('node or inherited collection is locked')
        if not binding['selectable'] or not native_node['selectable']:
            reasons.append('node is not selectable')
        rows.append({'id': binding['id'], 'native_id': binding['native_node_id'],
            'name': native_node['name'], 'depth': depth,
            'parent_id': binding['parent'], 'sibling_order': binding['sibling_order'],
            'collections': list(binding['collections']),
            'selected': binding['id'] in selected,
            'editor_visible': state['editor_visible'], 'render_visible': state['render_visible'],
            'editing_disabled_reason': '; '.join(reasons)})
        for child in children[binding['id']]:
            visit(child, depth + 1)

    for root in roots:
        visit(root, 0)
    return {'project_id': project['id'], 'active_scene': active_id,
            'native_scene_id': native['id'], 'nodes': rows}


def format_tree(result):
    """Format a structured outliner result as deterministic text."""
    lines = []
    for item in result['nodes']:
        flags = []
        if item['selected']:
            flags.append('selected')
        if not item['editor_visible']:
            flags.append('editor-hidden')
        if not item['render_visible']:
            flags.append('render-hidden')
        suffix = ' [' + ', '.join(flags) + ']' if flags else ''
        lines.append('  ' * item['depth'] + item['name'] + ' (' + item['id'] + ')' + suffix)
    return '\n'.join(lines) if lines else '(empty scene)'
