"""Shared Editor3D outliner and viewport selection behavior.

Selection is editor state. It does not grant permission to edit a locked node.
"""
from __future__ import annotations

from copy import deepcopy

from editor3d_contracts import _error, validate_runtime_state


def _context(project, scenes, nodes, session):
    """Validate snapshot/session consistency and return active-scene indexes."""
    validate_runtime_state(session, project, scenes, nodes)
    scene_map = {scene['id']: scene for scene in scenes}
    node_map = {node['id']: node for node in nodes}
    scene_id = session['active_scene']
    local = {key: node for key, node in node_map.items()
             if node['scene_id'] == scene_id}
    return scene_map.get(scene_id), local


def hierarchy_order(nodes, scene_id):
    """Return scene node IDs in preorder, ordered by sibling order then ID."""
    local = {node['id']: node for node in nodes if node['scene_id'] == scene_id}
    children = {}
    for node in local.values():
        children.setdefault(node['parent'], []).append(node)
    for siblings in children.values():
        siblings.sort(key=lambda node: (node['sibling_order'], node['id']))
    ordered = []
    stack = list(reversed(children.get(None, [])))
    while stack:
        node = stack.pop()
        ordered.append(node['id'])
        stack.extend(reversed(children.get(node['id'], [])))
    return ordered


def _ids_arg(node_ids):
    if isinstance(node_ids, str):
        _error('SELECTION', 'Node IDs must be supplied as a collection, not a string.')
    try:
        values = list(node_ids)
    except TypeError:
        _error('SELECTION', 'Node IDs must be an iterable of IDs.')
    if any(not isinstance(value, str) for value in values):
        _error('SELECTION', 'Every selected node ID must be a string.')
    if len(values) != len(set(values)):
        _error('SELECTION', 'Node IDs must not contain duplicates.')
    return values


def select(project, scenes, nodes, session, operation, node_ids=(), collection_id=None):
    """Return a validated session copy with replace/add/toggle/clear/collection applied.

    `collection` selects every selectable node in `collection_id` in the active
    scene. All explicit IDs are resolved before the copy is changed. Locked
    nodes remain selectable; lock state is an edit permission concern.
    """
    scene, local = _context(project, scenes, nodes, session)
    current = [node_id for node_id in session['selection'] if local[node_id]['selectable']]
    if operation not in ('replace', 'add', 'toggle', 'clear', 'collection'):
        _error('SELECTION', 'Unknown selection operation.', str(operation))
    if operation == 'clear':
        if node_ids or collection_id is not None:
            _error('SELECTION', 'Clear does not accept node or collection IDs.')
        selected = set()
        order = hierarchy_order(nodes, session['active_scene'])
        result = deepcopy(session)
        result['selection'] = [node_id for node_id in order if node_id in selected]
        validate_runtime_state(result, project, scenes, nodes)
        return result
    elif operation == 'collection':
        if scene is None:
            _error('SELECTION', 'Selection requires an active scene.')
        if node_ids:
            _error('SELECTION', 'Collection selection does not accept node IDs.')
        if collection_id not in scene['collections']:
            _error('REFERENCE', 'Collection is absent from the active scene.', str(collection_id))
        requested = [node['id'] for node in local.values()
                     if collection_id in node['collections'] and node['selectable']]
    else:
        if scene is None:
            _error('SELECTION', 'Selection requires an active scene.')
        if collection_id is not None:
            _error('SELECTION', 'This operation does not accept a collection ID.')
        requested = _ids_arg(node_ids)

    for node_id in requested:
        node = local.get(node_id)
        if node is None:
            _error('REFERENCE', 'Node is absent from the active scene.', node_id)
        if not node['selectable']:
            _error('SELECTION', 'Node is not selectable.', node_id)

    if operation in ('replace', 'collection'):
        selected = set(requested)
    elif operation == 'add':
        selected = set(current) | set(requested)
    else:
        selected = set(current).symmetric_difference(requested)
    order = hierarchy_order(nodes, session['active_scene'])
    result = deepcopy(session)
    result['selection'] = [node_id for node_id in order if node_id in selected]
    validate_runtime_state(result, project, scenes, nodes)
    return result


def hierarchy_neighbor(project, scenes, nodes, session, direction):
    """Return the next/previous selectable node ID in active-scene preorder.

    Traversal does not wrap at either end. With no selection, next starts at
    the first selectable node and previous starts at the last one. With several
    selected nodes, traversal starts beyond the last selected node for next or
    before the first selected node for previous.
    """
    _scene, local = _context(project, scenes, nodes, session)
    if direction not in ('next', 'previous'):
        _error('SELECTION', 'Direction must be next or previous.', str(direction))
    eligible = [node_id for node_id in hierarchy_order(nodes, session['active_scene'])
                if local[node_id]['selectable']]
    if not eligible:
        return None
    selected = session['selection']
    if not selected:
        return eligible[0] if direction == 'next' else eligible[-1]
    # Nonselectable nodes can exist in a valid session, so anchor by their
    # position in the full hierarchy and find the nearest eligible neighbor.
    all_order = hierarchy_order(nodes, session['active_scene'])
    selected_positions = [all_order.index(node_id) for node_id in selected]
    if direction == 'next':
        anchor = max(selected_positions)
        return next((node_id for node_id in eligible if all_order.index(node_id) > anchor), None)
    anchor = min(selected_positions)
    return next((node_id for node_id in reversed(eligible)
                 if all_order.index(node_id) < anchor), None)
