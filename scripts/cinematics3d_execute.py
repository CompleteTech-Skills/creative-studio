"""Bounded executor for the scene-linear RGBA subset of Cinematics3D graphs."""
from __future__ import annotations

from cinematics3d_contracts import STAGES, effect_registry
from cinematics3d_graph import plan_graph
from rig_errors import require

MAX_LIVE_PIXELS = 1_000_000


def execute_graph(registry, plan, buffers, *, max_live_pixels=MAX_LIVE_PIXELS):
    """Execute a ``plan_graph`` result using buffers keyed by input node ID.

    Returns independent requested output arrays and ordered executed/bypassed
    node IDs. Inputs, effects and output routing are counted as executed nodes.
    """
    require(isinstance(plan, dict) and isinstance(plan.get('nodes'), list)
            and isinstance(plan.get('edges'), list) and isinstance(plan.get('outputs'), list),
            'CINEMATICS_PLAN', 'Expected a descriptive graph plan.')
    require(plan.get('color', {}).get('alpha') == 'straight',
            'CINEMATICS_ALPHA', 'Graph color contract must use straight alpha.')
    require(plan == plan_graph(registry, plan.get('graph'), plan['outputs']),
            'CINEMATICS_PLAN', 'Plan differs from the descriptive registry plan.')
    require(type(max_live_pixels) is int and max_live_pixels > 0,
            'CINEMATICS_LIMIT', 'Live pixel budget must be a positive integer.')
    import numpy as np

    nodes = {node['id']: node for node in plan['nodes']}
    require(len(nodes) == len(plan['nodes']), 'CINEMATICS_PLAN', 'Plan node IDs must be unique.')
    incoming = {key: {} for key in nodes}
    for edge in plan['edges']:
        require(edge['source'] in nodes and edge['target'] in nodes,
                'CINEMATICS_PLAN', 'Plan contains a dangling edge.')
        require(edge['target_port'] not in incoming[edge['target']],
                'CINEMATICS_PLAN', 'Plan input socket is connected more than once.')
        incoming[edge['target']][edge['target_port']] = (edge['source'], edge['source_port'])

    # Preflight every selected branch and every input before evaluating any node.
    input_arrays = {}
    frame_pixels = None
    common_shape = None
    path_stage = {}
    stages = effect_registry()
    supported = {'color-grade', 'bloom', 'glow'}
    for node in plan['nodes']:
        key = node['id']
        ins, outs = node['inputs'], node['outputs']
        require(set(incoming[key]) == {port['name'] for port in ins},
                'CINEMATICS_PLAN', 'Every planned input socket must have exactly one edge.')
        for port in ins:
            source, source_port = incoming[key][port['name']]
            require(source_port in {item['name'] for item in nodes[source]['outputs']},
                    'CINEMATICS_PLAN', 'Plan edge references an unknown output socket.')
            source_type = next(item['type'] for item in nodes[source]['outputs'] if item['name'] == source_port)
            require(source_type == port['type'], 'CINEMATICS_GRAPH_TYPE', 'Connected sockets have different types.')
        inherited = max((path_stage.get(source, -1) for source, _ in incoming[key].values()), default=-1)
        if node['operation'] == 'input':
            require(not ins and len(outs) == 1 and outs[0]['type'] == 'rgba',
                    'CINEMATICS_UNSUPPORTED', 'Input nodes must have one RGBA output.')
            require(key in buffers, 'CINEMATICS_INPUT', 'Missing caller buffer for input node ' + key + '.')
            frame = buffers[key]
            require(isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] == 4
                    and frame.dtype in (np.dtype('float32'), np.dtype('float64')),
                    'CINEMATICS_PIXELS', 'Input buffers must be H x W x 4 float32 or float64 arrays.')
            require(frame.shape[0] > 0 and frame.shape[1] > 0,
                    'CINEMATICS_PIXELS', 'Input frames cannot be empty.')
            common_shape = frame.shape if common_shape is None else common_shape
            require(frame.shape == common_shape, 'CINEMATICS_PIXELS', 'All graph inputs must have the same frame shape.')
            require(bool(np.isfinite(frame).all()) and bool(((frame[..., 3] >= 0) & (frame[..., 3] <= 1)).all()),
                    'CINEMATICS_ALPHA', 'Input RGBA must be finite with straight alpha in [0, 1].')
            frame_pixels = frame.shape[0] * frame.shape[1]
            input_arrays[key] = frame
            path_stage[key] = inherited
        elif node['operation'] == 'effect':
            require(len(ins) == len(outs) == 1 and ins[0]['type'] == outs[0]['type'] == 'rgba',
                    'CINEMATICS_UNSUPPORTED', 'Only single-input single-output RGBA effects are supported.')
            document = node.get('document')
            require(isinstance(document, dict), 'CINEMATICS_PLAN', 'Effect document is missing from plan.')
            require(registry.get(node['effect']) == document, 'CINEMATICS_REFERENCE',
                    'Planned effect differs from its exact registry reference.')
            operation = document['operation']['type']
            if document['enabled']:
                require(operation in supported, 'CINEMATICS_UNSUPPORTED', 'Enabled graph effect is unsupported: ' + operation)
                stage = STAGES.index(stages[operation]['stage'])
                require(stage >= inherited, 'CINEMATICS_STAGE_ORDER', 'Color stages are reversed in the selected graph.')
                path_stage[key] = stage
            else:
                require(node.get('bypass') is not None, 'CINEMATICS_BYPASS', 'Disabled effect has no validated bypass.')
                path_stage[key] = inherited
        elif node['operation'] == 'output':
            require(len(ins) == 1 and ins[0]['type'] == 'rgba' and not outs,
                    'CINEMATICS_UNSUPPORTED', 'Output nodes must have one RGBA input.')
            path_stage[key] = inherited
        else:
            require(False, 'CINEMATICS_UNSUPPORTED', 'Unsupported graph node operation.')

    require(all(key in nodes and nodes[key]['operation'] == 'output' for key in plan['outputs']),
            'CINEMATICS_GRAPH_OUTPUT', 'Plan requests an unknown output node.')
    require(frame_pixels is not None, 'CINEMATICS_INPUT', 'Selected graph has no RGBA input.')
    # Account for retained input copies, every effect result (including bypass
    # copies), and independently returned output copies before evaluation.
    allocations = sum(node['operation'] in ('input', 'effect') for node in plan['nodes']) + len(plan['outputs'])
    require(frame_pixels * allocations <= max_live_pixels,
            'CINEMATICS_LIMIT', 'Graph exceeds live pixel budget.')

    values = {}
    executed, bypassed = [], []
    for node in plan['nodes']:
        key = node['id']
        if node['operation'] == 'input':
            values[(key, node['outputs'][0]['name'])] = np.array(input_arrays[key], copy=True)
            executed.append(key)
        elif node['operation'] == 'effect':
            source, port = incoming[key][node['inputs'][0]['name']]
            frame = values[(source, port)]
            document = node['document']
            if not document['enabled']:
                result = np.array(frame, copy=True)
                bypassed.append(key)
                executed.append(key)
            elif document['operation']['type'] == 'color-grade':
                from cinematics3d_grade import apply_grade
                result = apply_grade(frame, document)
                executed.append(key)
            else:
                from cinematics3d_bloom import apply_effect
                result = apply_effect(frame, document, alpha='straight')
                executed.append(key)
            values[(key, node['outputs'][0]['name'])] = result
        else:
            source, port = incoming[key][node['inputs'][0]['name']]
            values[(key, None)] = values[(source, port)]
            executed.append(key)

    result = {key: np.array(values[(key, None)], copy=True) for key in plan['outputs']}
    return dict(outputs=result, executed=executed, bypassed=bypassed)
