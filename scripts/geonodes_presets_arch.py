"""Offline, bounded Geometry Nodes staircase tread graph.

In canonical Scene3D coordinates X is width, Y is up, and +Z is the
ascending direction. The first tread occupies Y=[0, riser_height] and
Z=[0, tread_depth]; width is centered on X. Blender vectors use the
scatter preset's (x, y, z) -> (x, -z, y) conversion. Every step is a
separate solid box; this data graph does not execute or generate UVs.
"""
import math

from geonodes_contracts import LIMITS, validate_graph


def _positive(value, name):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and 0 < value <= 1_000_000
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(name + ' must be a positive finite metric dimension within the socket limit')
    return float(value)


def parametric_staircase(*, width=1.0, riser_height=0.18, tread_depth=0.3, step_count=1):
    """Build a validated graph of adjacent solid treads with metric dimensions.

    Each cube's size and translation are exposed as independent vector inputs;
    changing the original parameters requires regenerating the graph. Resource
    counts describe the requested cubes, not observed Blender execution.
    """
    width = _positive(width, 'width')
    riser_height = _positive(riser_height, 'riser_height')
    tread_depth = _positive(tread_depth, 'tread_depth')
    if type(step_count) is not int or step_count < 1:
        raise ValueError('step_count must be a positive integer')
    counts = dict(nodes=2 * step_count + 1, links=2 * step_count,
                  group_inputs=2 * step_count, group_outputs=1,
                  max_vertices=8 * step_count, max_triangles=12 * step_count,
                  max_instances=1)
    if any(value > LIMITS[key] for key, value in counts.items()):
        raise ValueError('staircase exceeds graph limits')
    # The graph contract bounds each exposed vector component to one million.
    if ((step_count - .5) * riser_height > 1_000_000 or
            (step_count - .5) * tread_depth > 1_000_000):
        raise ValueError('staircase centers exceed socket limits')

    nodes = [dict(id='join', bl_idname='GeometryNodeJoinGeometry')]
    links, inputs = [], []
    for index in range(step_count):
        cube, transform = f'cube_{index}', f'transform_{index}'
        nodes.extend([dict(id=cube, bl_idname='GeometryNodeMeshCube'),
                      dict(id=transform, bl_idname='GeometryNodeTransform')])
        links.extend([dict(from_node=cube, from_socket=0, to_node=transform, to_socket=0),
                      dict(from_node=transform, from_socket=0, to_node='join', to_socket=0)])
        inputs.extend([dict(id=f'size_{index}', node=cube, socket=0, type='vector',
                            default=[width, tread_depth, riser_height]),
                       dict(id=f'center_{index}', node=transform, socket=1, type='vector',
                            default=[0.0, -(index + .5) * tread_depth, (index + .5) * riser_height])])
    graph = dict(schema_version=1, kind='geonodes-graph', seed=0,
                 max_vertices=counts['max_vertices'], max_triangles=counts['max_triangles'],
                 max_instances=counts['max_instances'], nodes=nodes, links=links,
                 group_inputs=inputs,
                 group_outputs=[dict(id='geometry', node='join', socket=0, type='geometry')])
    return validate_graph(graph)
