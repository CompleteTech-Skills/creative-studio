"""Data-only Geometry Nodes graph v1; validation does not execute a graph.

Socket indices refer to the fixed, default configurations in NODE_TYPES. The
contract deliberately admits no node properties, dynamic sockets or implicit
Blender type conversions. Group inputs expose unlinked node input sockets;
group outputs expose node output sockets. Links to a multi-input socket follow
their order in the links array. Resource budgets are requests, not
proof that executing a graph would stay within them.
"""
from collections import deque
from copy import deepcopy
import math

# Socket order is significant. Only these fixed node configurations are supported.
NODE_TYPES = {
    'GeometryNodeMeshCube': {'inputs': ('vector', 'integer', 'integer', 'integer'),
                             'outputs': ('geometry',)},
    # Rotation is distinct from vector and cannot yet be exposed by this contract.
    'GeometryNodeTransform': {'inputs': ('geometry', 'vector', 'rotation', 'vector'),
                              'outputs': ('geometry',)},
    'GeometryNodeJoinGeometry': {'inputs': ('geometry',), 'outputs': ('geometry',),
                                 'multi_inputs': (0,)},
}
LIMITS = dict(nodes=256, links=255, group_inputs=128, group_outputs=128,
              max_vertices=1_000_000, max_triangles=2_000_000, max_instances=100_000)


def _object(properties, required=None):
    return {'type': 'object', 'properties': properties,
            'required': list(properties) if required is None else required,
            'additionalProperties': False}


_identifier = {'type': 'string', 'minLength': 1, 'maxLength': 128,
               'pattern': r'^[A-Za-z0-9][A-Za-z0-9._:-]*$(?![\s\S])'}
_index = {'type': 'integer', 'minimum': 0, 'maximum': 255}
_node = _object({'id': _identifier, 'bl_idname': {'enum': list(NODE_TYPES)}})
_link = _object({'from_node': _identifier, 'from_socket': _index,
                 'to_node': _identifier, 'to_socket': _index})
_types = ['geometry', 'vector', 'integer', 'float', 'boolean']
_input = _object({'id': _identifier, 'node': _identifier, 'socket': _index,
                  'type': {'enum': _types}, 'default': {}})
_output = _object({'id': _identifier, 'node': _identifier, 'socket': _index,
                   'type': {'enum': _types}})
GRAPH_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'title': 'Geometry Nodes graph v1',
    'description': 'Structural contract; validate_graph also checks socket and graph semantics.',
    **_object({
        'schema_version': {'type': 'integer', 'const': 1},
        'kind': {'const': 'geonodes-graph'},
        'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2**31 - 1},
        **{key: {'type': 'integer', 'minimum': 1, 'maximum': LIMITS[key]}
           for key in ('max_vertices', 'max_triangles', 'max_instances')},
        'nodes': {'type': 'array', 'maxItems': LIMITS['nodes'], 'items': _node},
        'links': {'type': 'array', 'maxItems': LIMITS['links'], 'items': _link},
        'group_inputs': {'type': 'array', 'maxItems': LIMITS['group_inputs'], 'items': _input},
        'group_outputs': {'type': 'array', 'maxItems': LIMITS['group_outputs'], 'items': _output},
    })
}


def schemas():
    """Return a fresh schema without registering it in the shared registry."""
    return {'geonodes-graph.schema.json': deepcopy(GRAPH_SCHEMA)}


def _finite_json(value, depth=0):
    if depth > 64:
        raise ValueError('JSON nesting exceeds 64 levels')
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('JSON numbers must be finite')
        return
    if isinstance(value, list):
        for item in value:
            _finite_json(item, depth + 1)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _finite_json(item, depth + 1)
        return
    raise ValueError('Expected JSON values')


def _default_matches(kind, value):
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) <= 1_000_000
    return ((kind == 'geometry' and value is None) or
            (kind == 'vector' and isinstance(value, list) and len(value) == 3 and all(map(number, value))) or
            (kind == 'integer' and isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 1_000_000) or
            (kind == 'float' and number(value)) or
            (kind == 'boolean' and isinstance(value, bool)))


def validate_graph(value):
    """Validate shape, resource requests and all references; return the input.

    Raises ValueError for invalid documents. jsonschema is loaded only when
    validating, so importing the contract needs neither Blender nor NumPy.
    """
    from jsonschema import Draft202012Validator

    _finite_json(value)
    error = next(Draft202012Validator(GRAPH_SCHEMA).iter_errors(value), None)
    if error:
        raise ValueError('Invalid graph at /' + '/'.join(map(str, error.absolute_path)) + ': ' + error.message)
    nodes = {}
    for node in value['nodes']:
        if node['id'] in nodes:
            raise ValueError('Duplicate node id')
        nodes[node['id']] = NODE_TYPES[node['bl_idname']]

    def socket(node, direction, index):
        if node not in nodes or index >= len(nodes[node][direction]):
            raise ValueError('Unknown node or ' + direction + ' socket')
        return nodes[node][direction][int(index)]

    edges = {node: [] for node in nodes}
    indegree = dict.fromkeys(nodes, 0)
    occupied = set()
    for link in value['links']:
        source, target = link['from_node'], link['to_node']
        if socket(source, 'outputs', link['from_socket']) != socket(target, 'inputs', link['to_socket']):
            raise ValueError('Incompatible socket types')
        destination = (target, link['to_socket'])
        if destination in occupied and link['to_socket'] not in nodes[target].get('multi_inputs', ()):
            raise ValueError('Input socket has multiple connections')
        occupied.add(destination)
        edges[source].append(target)
        indegree[target] += 1
    queue = deque(node for node, count in indegree.items() if count == 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for target in edges[node]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    if visited != len(nodes):
        raise ValueError('Graph contains a cycle')

    ids = set()
    for direction, key in (('inputs', 'group_inputs'), ('outputs', 'group_outputs')):
        exposed = set()
        for item in value[key]:
            if item['id'] in ids:
                raise ValueError('Duplicate exposed socket id')
            ids.add(item['id'])
            endpoint = (item['node'], item['socket'])
            if endpoint in exposed or (direction == 'inputs' and endpoint in occupied):
                raise ValueError('Socket is already exposed or connected')
            exposed.add(endpoint)
            if socket(item['node'], direction, item['socket']) != item['type']:
                raise ValueError('Exposed socket type mismatch')
            if direction == 'inputs' and not _default_matches(item['type'], item['default']):
                raise ValueError('Invalid exposed input default')
    return value
