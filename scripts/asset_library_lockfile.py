"""Deterministic portable locks for the exact assets observed by a project."""
from __future__ import annotations

from copy import deepcopy
import json

from asset_library_contracts import validate
from asset_library_versions import ScopedResolver, identifier, exact
from rig_errors import RigError, object_hash

SCHEMA_VERSION = 1
MAX_NODES = 4096
MAX_EDGES = 16384
MAX_BYTES = 16 * 1024 * 1024


def _fail(code, message):
    raise RigError('LIBRARY_LOCK_' + code, message)


def _limits(limits):
    limits = {} if limits is None else limits
    if not isinstance(limits, dict) or set(limits) - {'nodes', 'edges', 'bytes'}:
        _fail('LIMIT', 'Limits must contain only nodes, edges and bytes.')
    result = {'nodes': MAX_NODES, 'edges': MAX_EDGES, 'bytes': MAX_BYTES}
    for name, ceiling in result.items():
        value = limits.get(name, ceiling)
        if type(value) is not int or not 1 <= value <= ceiling:
            _fail('LIMIT', 'A lockfile limit is outside its supported bound.')
        result[name] = value
    return result


def _node_id(scope, reference):
    return object_hash({'library': scope, 'reference': reference})


def _seal(document):
    result = deepcopy(document)
    result['lock_sha256'] = object_hash(result)
    return result


def export_lockfile(resolver: ScopedResolver, project_id: str, limits=None):
    """Export exact project bindings and their declared dependency closure."""
    bounds = _limits(limits)
    project_id = identifier(project_id)
    state = resolver.bindings(project_id)
    bindings = {slot: deepcopy(binding) for slot, binding in sorted(state['bindings'].items())}
    nodes, edges, pending = {}, {}, []
    for binding in bindings.values():
        pending.append((binding['library'], exact(binding['reference'])))
    while pending:
        scope, reference = pending.pop()
        nid = _node_id(scope, reference)
        if nid in nodes:
            continue
        if len(nodes) >= bounds['nodes']:
            _fail('LIMIT', 'Dependency closure exceeds the node limit.')
        manifest = resolver.load({'library': scope, 'reference': reference})
        validate(manifest, 'AssetVersion')
        nodes[nid] = {'library': scope, 'reference': reference,
                      'manifest_sha256': manifest['manifest_sha256']}
        outgoing = [(item['target'], {'type': 'dependency', 'relationship': item['relationship'],
                                      'required': item['required'], 'purpose': item['purpose']})
                    for item in manifest['dependencies']]
        outgoing += [(child, {'type': 'style'}) for child in manifest['metadata']['style_refs']]
        outgoing += [(child, {'type': 'parent'}) for child in manifest['provenance']['parents']]
        for target, details in outgoing:
            child = exact(target)
            child_id = _node_id(scope, child)
            edge = {'from': nid, 'to': child_id, **details}
            edges[object_hash(edge)] = edge
            pending.append((scope, child))
            if len(edges) > bounds['edges']:
                _fail('LIMIT', 'Dependency graph exceeds the edge limit.')
    result = _seal({'schema_version': SCHEMA_VERSION, 'project_id': project_id,
                    'binding_revision': state['revision'], 'bindings': bindings,
                    'nodes': [nodes[key] for key in sorted(nodes)],
                    'edges': [edges[key] for key in sorted(edges)]})
    if len(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()) > bounds['bytes']:
        _fail('LIMIT', 'Lockfile exceeds the output size limit.')
    return result


def check_lockfile(resolver: ScopedResolver, document, project_id=None, limits=None):
    """Reopen pinned content and distinguish rebinding, absence and corruption."""
    bounds = _limits(limits)
    if not isinstance(document, dict) or len(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()) > bounds['bytes']:
        _fail('FORMAT', 'Lockfile is malformed or exceeds its size limit.')
    fields = {'schema_version', 'project_id', 'binding_revision', 'bindings', 'nodes', 'edges', 'lock_sha256'}
    if set(document) != fields or document.get('schema_version') != SCHEMA_VERSION:
        _fail('FORMAT', 'Lockfile fields or schema version are invalid.')
    body = {key: deepcopy(value) for key, value in document.items() if key != 'lock_sha256'}
    if not isinstance(document['lock_sha256'], str) or object_hash(body) != document['lock_sha256']:
        return {'status': 'damaged', 'ok': False, 'project_rebound': False,
                'unavailable': [], 'damaged': [], 'lockfile_damaged': True, 'nodes_checked': 0}
    if not isinstance(document['nodes'], list) or not isinstance(document['edges'], list) or len(document['nodes']) > bounds['nodes'] or len(document['edges']) > bounds['edges']:
        _fail('LIMIT', 'Lockfile exceeds graph limits.')
    pid = identifier(project_id if project_id is not None else document['project_id'])
    if document['project_id'] != pid:
        _fail('PROJECT', 'Lockfile belongs to a different project identity.')
    try:
        current = resolver.bindings(pid)['bindings']
    except RigError:
        current = None
    if (not isinstance(document['bindings'], dict) or len(document['bindings']) > 1024
            or type(document['binding_revision']) is not int or document['binding_revision'] < 0):
        return {'status': 'damaged', 'ok': False, 'project_rebound': False,
                'unavailable': [], 'damaged': [], 'lockfile_damaged': True, 'nodes_checked': 0}
    rebound = current != document['bindings']
    unavailable, damaged, loaded = [], [], {}
    for node in document['nodes']:
        try:
            if not isinstance(node, dict) or set(node) != {'library', 'reference', 'manifest_sha256'}:
                _fail('FORMAT', 'Lockfile node fields are invalid.')
            manifest = resolver.load({'library': node['library'], 'reference': exact(node['reference'])})
        except RigError as exc:
            code = exc.report.get('code', '')
            item = {'library': node.get('library') if isinstance(node, dict) else None,
                    'reference': node.get('reference') if isinstance(node, dict) else None}
            if code in ('LIBRARY_MISSING', 'LIBRARY_VERSION_SCOPE'):
                unavailable.append(item)
            else:
                damaged.append(item)
            continue
        if manifest['manifest_sha256'] != node.get('manifest_sha256'):
            damaged.append({'library': node['library'], 'reference': node['reference']})
        loaded[_node_id(node['library'], node['reference'])] = (node, manifest)
    if not unavailable and not damaged:
        # Reconstruct the declared graph from the pinned manifests. This catches
        # dropped, duplicated or edited rows even when someone recomputes the seal.
        expected_edges = {}
        expected_roots = set()
        try:
            for slot, binding in document['bindings'].items():
                identifier(slot)
                if not isinstance(binding, dict) or set(binding) != {'library', 'reference'}:
                    raise ValueError('bad binding')
                expected_roots.add(_node_id(identifier(binding['library']), exact(binding['reference'])))
            for nid, (node, manifest) in loaded.items():
                outgoing = [(item['target'], {'type': 'dependency', 'relationship': item['relationship'],
                                              'required': item['required'], 'purpose': item['purpose']})
                            for item in manifest['dependencies']]
                outgoing += [(child, {'type': 'style'}) for child in manifest['metadata']['style_refs']]
                outgoing += [(child, {'type': 'parent'}) for child in manifest['provenance']['parents']]
                for target, details in outgoing:
                    edge = {'from': nid, 'to': _node_id(node['library'], target), **details}
                    expected_edges[object_hash(edge)] = edge
            present = {object_hash(edge) for edge in document['edges']}
            if (not expected_roots <= set(loaded) or set(loaded) !=
                    {_node_id(node['library'], node['reference']) for node in document['nodes']}
                    or present != set(expected_edges)
                    or any(edge.get('to') not in {_node_id(n['library'], n['reference']) for n in document['nodes']}
                           for edge in document['edges'])):
                return {'status': 'damaged', 'ok': False, 'project_rebound': rebound,
                        'unavailable': unavailable, 'damaged': damaged,
                        'lockfile_damaged': True, 'nodes_checked': len(document['nodes'])}
        except (KeyError, TypeError, ValueError):
            return {'status': 'damaged', 'ok': False, 'project_rebound': rebound,
                    'unavailable': unavailable, 'damaged': damaged,
                    'lockfile_damaged': True, 'nodes_checked': len(document['nodes'])}
    status = 'damaged' if damaged else 'unavailable' if unavailable else 'project-rebound' if rebound else 'ok'
    return {'status': status, 'ok': status == 'ok', 'project_rebound': rebound,
            'unavailable': unavailable, 'damaged': damaged, 'lockfile_damaged': False,
            'nodes_checked': len(document['nodes'])}
