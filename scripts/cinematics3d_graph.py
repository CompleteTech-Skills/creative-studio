"""Plan a validated Cinematics3D routing graph in memory; execute no pixels."""
from copy import deepcopy
import heapq

from cinematics3d_contracts import validate_document
from rig_errors import require


def plan_graph(registry, graph_reference, outputs):
    """Plan dependencies of output-node IDs, with a lexical ID tie break.

    Nodes and edges preserve the graph's typed sockets and exact references.
    A disabled effect is a pass-through only with exactly one input and one
    output of the same type; its bypass record identifies those socket names.
    The plan is descriptive and does not assert backend support or execution.
    """
    graph = validate_document(registry.get(graph_reference))
    require(graph['kind'] == 'cinematics3d-graph', 'CINEMATICS_KIND', 'Expected a graph.')
    nodes = {node['id']: node for node in graph['nodes']}
    require(isinstance(outputs, (list, tuple)) and bool(outputs)
            and all(isinstance(item, str) and item in nodes
                    and nodes[item]['operation'] == 'output' for item in outputs),
            'CINEMATICS_GRAPH_OUTPUT', 'Expected known output node IDs.')
    requested = sorted(set(outputs))

    # Resolve all effect references through the registry, including unselected
    # branches, so the complete graph retains the registry's exact closure.
    effects = {}
    for node in nodes.values():
        if node['operation'] == 'effect':
            effect = validate_document(registry.get(node['effect']))
            require(effect['kind'] == 'cinematics3d-effect', 'CINEMATICS_KIND', 'Expected an effect.')
            effects[node['id']] = effect

    incoming = {key: [] for key in nodes}
    for edge in graph['edges']:
        incoming[edge['target']].append(edge)
    selected = set()
    pending = list(requested)
    while pending:
        key = pending.pop()
        if key in selected:
            continue
        selected.add(key)
        pending.extend(edge['source'] for edge in incoming[key])

    edges = sorted((deepcopy(edge) for edge in graph['edges'] if edge['target'] in selected),
                   key=lambda e: (e['target'], e['target_port'], e['source'], e['source_port']))
    successors = {key: set() for key in selected}
    dependencies = {key: set() for key in selected}
    for edge in edges:
        successors[edge['source']].add(edge['target'])
        dependencies[edge['target']].add(edge['source'])
    ready = [key for key in selected if not dependencies[key]]
    heapq.heapify(ready)
    order = []
    while ready:
        key = heapq.heappop(ready)
        node = deepcopy(nodes[key])
        node['inputs'].sort(key=lambda p: p['name'])
        node['outputs'].sort(key=lambda p: p['name'])
        node['document'] = effects.get(key)
        node['bypass'] = None
        if node['operation'] == 'effect' and not node['document']['enabled']:
            inputs, outputs_ = node['inputs'], node['outputs']
            require(len(inputs) == len(outputs_) == 1 and inputs[0]['type'] == outputs_[0]['type'],
                    'CINEMATICS_BYPASS', 'Disabled effect ' + key + ' cannot be bypassed unambiguously without conversion.')
            node['bypass'] = dict(input=inputs[0]['name'], output=outputs_[0]['name'], type=inputs[0]['type'])
        order.append(node)
        for target in successors[key]:
            dependencies[target].remove(key)
            if not dependencies[target]:
                heapq.heappush(ready, target)
    return dict(graph=deepcopy(graph_reference), color=deepcopy(graph['color']),
                outputs=requested, nodes=order, edges=edges, executed=False)
