"""Compile validated Geometry Nodes graphs into deterministic data-only requests.

This protocol module does not launch a process or import Blender.
"""
from collections import defaultdict
import heapq
import json
import math

from geonodes_contracts import LIMITS, NODE_TYPES, _default_matches, validate_graph

REQUEST_KIND = 'geonodes-worker-request'
REQUEST_VERSION = 1
MAX_TIMEOUT_SECONDS = 300


def _finite_copy(value):
    try:
        return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Request must contain finite JSON data') from exc


def _bounded_number(value, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return abs(value) <= maximum
    return math.isfinite(value) and abs(value) <= maximum


def _valid_value(kind, value):
    return _default_matches(kind, value)


def _order(graph):
    outgoing = defaultdict(list)
    indegree = {node['id']: 0 for node in graph['nodes']}
    for link in graph['links']:
        outgoing[link['from_node']].append(link['to_node'])
        indegree[link['to_node']] += 1
    ready = [node for node, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    result = []
    while ready:
        node = heapq.heappop(ready)
        result.append(node)
        for target in outgoing[node]:
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(ready, target)
    if len(result) != len(indegree):
        raise ValueError('Graph contains a cycle')
    return result


def compile_request(graph, overrides=None, output_id=None, timeout_seconds=30):
    """Compile a graph and exposed-input overrides into a validated worker request."""
    validate_graph(graph)
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict) or any(not isinstance(key, str) for key in overrides):
        raise ValueError('Overrides must be an object keyed by exposed input id')
    inputs = {item['id']: item for item in graph['group_inputs']}
    unknown = set(overrides) - set(inputs)
    if unknown:
        raise ValueError('Unknown parameter: ' + sorted(unknown)[0])
    parameters = {}
    for item in graph['group_inputs']:
        value = overrides.get(item['id'], item['default'])
        if not _valid_value(item['type'], value):
            raise ValueError('Invalid value for parameter: ' + item['id'])
        parameters[item['id']] = _finite_copy(value)
    if not _bounded_number(timeout_seconds, MAX_TIMEOUT_SECONDS) or not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError('timeout_seconds must be greater than zero and at most 300')
    outputs = graph['group_outputs']
    if output_id is None:
        if len(outputs) != 1:
            raise ValueError('Output selection is ambiguous; specify output_id')
        output_id = outputs[0]['id']
    elif not any(item['id'] == output_id for item in outputs):
        raise ValueError('Unknown output_id')
    selected_output = next(item for item in outputs if item['id'] == output_id)
    if selected_output['type'] != 'geometry':
        raise ValueError('Selected output must be geometry')
    inbound = defaultdict(list)
    for link in graph['links']:
        inbound[(link['to_node'], int(link['to_socket']))].append(
            {'from_node': link['from_node'], 'from_socket': int(link['from_socket'])})
    exposed = {(item['node'], int(item['socket'])): parameters[item['id']] for item in graph['group_inputs']}
    by_id = {item['id']: item for item in graph['nodes']}
    nodes = []
    for node_id in _order(graph):
        node = by_id[node_id]
        sockets = []
        for index, _kind in enumerate(NODE_TYPES[node['bl_idname']]['inputs']):
            key = (node_id, index)
            if key in inbound:
                sockets.append({'socket': index, 'links': inbound[key]})
            elif key in exposed:
                sockets.append({'socket': index, 'value': exposed[key]})
        nodes.append({'id': node_id, 'bl_idname': node['bl_idname'], 'inputs': sockets})
    return _finite_copy({
        'schema_version': REQUEST_VERSION, 'kind': REQUEST_KIND,
        'seed': graph['seed'],
        'limits': {key: graph[key] for key in ('max_vertices', 'max_triangles', 'max_instances')},
        'timeout_seconds': timeout_seconds,
        'output_id': output_id,
        'output': {'node': selected_output['node'], 'socket': int(selected_output['socket']),
                   'type': selected_output['type']},
        'parameters': parameters,
        'parameter_types': {item['id']: item['type'] for item in graph['group_inputs']},
        'nodes': nodes,
    })


def read_request(serialized_or_mapping):
    """Read and validate a worker request without native execution."""
    if isinstance(serialized_or_mapping, str):
        try:
            value = json.loads(serialized_or_mapping, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Non-finite JSON number')))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError('Invalid worker request JSON') from exc
    else:
        value = serialized_or_mapping
    fields = {'schema_version', 'kind', 'seed', 'limits', 'timeout_seconds', 'output_id', 'output', 'parameters', 'parameter_types', 'nodes'}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError('Invalid worker request fields')
    if isinstance(value['schema_version'], bool) or not isinstance(value['schema_version'], int) or value['schema_version'] != REQUEST_VERSION or value['kind'] != REQUEST_KIND:
        raise ValueError('Unsupported worker request version or kind')
    seed = value['seed']
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1:
        raise ValueError('Invalid seed')
    limits = value['limits']
    if not isinstance(limits, dict) or set(limits) != {'max_vertices', 'max_triangles', 'max_instances'}:
        raise ValueError('Invalid limits')
    for key, number in limits.items():
        if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= LIMITS[key]:
            raise ValueError('Invalid limit: ' + key)
    timeout = value['timeout_seconds']
    if not _bounded_number(timeout, MAX_TIMEOUT_SECONDS) or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise ValueError('Invalid timeout_seconds')
    params = value['parameters']
    if not isinstance(params, dict) or len(params) > LIMITS['group_inputs'] or any(not isinstance(k, str) for k in params):
        raise ValueError('Invalid parameters')
    nodes = value['nodes']
    if not isinstance(nodes, list) or not nodes or len(nodes) > LIMITS['nodes']:
        raise ValueError('Invalid nodes')
    ids = set()
    positions = {}
    for position, node in enumerate(nodes):
        if not isinstance(node, dict) or set(node) != {'id', 'bl_idname', 'inputs'} or not isinstance(node['id'], str) or not node['id'] or node['id'] in ids or not isinstance(node['bl_idname'], str) or node['bl_idname'] not in NODE_TYPES or not isinstance(node['inputs'], list):
            raise ValueError('Invalid node')
        ids.add(node['id'])
        positions[node['id']] = position
    total_links = 0
    for node in nodes:
        seen_sockets = set()
        for item in node['inputs']:
            if not isinstance(item, dict) or not isinstance(item.get('socket'), int) or isinstance(item.get('socket'), bool):
                raise ValueError('Invalid node input')
            index = item['socket']
            if index < 0 or index >= len(NODE_TYPES[node['bl_idname']]['inputs']) or index in seen_sockets:
                raise ValueError('Invalid node input socket')
            seen_sockets.add(index)
            if set(item) == {'socket', 'value'}:
                kind = NODE_TYPES[node['bl_idname']]['inputs'][index]
                if not _valid_value(kind, item['value']):
                    raise ValueError('Invalid node input value')
            elif set(item) == {'socket', 'links'}:
                links = item['links']
                if not isinstance(links, list) or (len(links) != 1 and index not in NODE_TYPES[node['bl_idname']].get('multi_inputs', ())):
                    raise ValueError('Invalid node input links')
                total_links += len(links)
                if total_links > LIMITS['links']:
                    raise ValueError('Too many worker request links')
                for link in links:
                    if not isinstance(link, dict) or set(link) != {'from_node', 'from_socket'} or not isinstance(link['from_node'], str) or link['from_node'] not in positions or positions[link['from_node']] >= positions[node['id']]:
                        raise ValueError('Invalid node link')
                    source = next(entry for entry in nodes if entry['id'] == link['from_node'])
                    socket = link['from_socket']
                    if isinstance(socket, bool) or not isinstance(socket, int) or not 0 <= socket < len(NODE_TYPES[source['bl_idname']]['outputs']) or NODE_TYPES[source['bl_idname']]['outputs'][socket] != NODE_TYPES[node['bl_idname']]['inputs'][index]:
                        raise ValueError('Invalid node link socket')
            else:
                raise ValueError('Invalid node input fields')
    if not isinstance(value['output_id'], str) or not value['output_id']:
        raise ValueError('Invalid output_id')
    output = value['output']
    if (not isinstance(output, dict) or set(output) != {'node', 'socket', 'type'} or output['type'] != 'geometry' or
            output['node'] not in ids or isinstance(output['socket'], bool) or
            not isinstance(output['socket'], int) or
            not 0 <= output['socket'] < len(NODE_TYPES[next(n['bl_idname'] for n in nodes if n['id'] == output['node'])]['outputs'])):
        raise ValueError('Invalid output endpoint')
    parameter_types = value['parameter_types']
    if not isinstance(params, dict) or not isinstance(parameter_types, dict) or set(params) != set(parameter_types):
        raise ValueError('Invalid parameters')
    for parameter_id, kind in parameter_types.items():
        if not isinstance(parameter_id, str) or not isinstance(kind, str) or kind not in {'geometry', 'vector', 'integer', 'float', 'boolean'} or not _valid_value(kind, params[parameter_id]):
            raise ValueError('Invalid parameter value')
    return _finite_copy(value)
