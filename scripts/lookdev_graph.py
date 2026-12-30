"""Bounded CPU evaluation for the typed LookDev material graph subset.

This module evaluates values only. It does not render, decode textures, or make
claims about any renderer. Texture access is supplied by a caller-owned sampler.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable

if __package__:
    from .rig_errors import RigError, require
else:
    from rig_errors import RigError, require


def _linear_color(value):
    """Convert an explicitly encoded constant color to linear-sRGB."""
    channels = value['value']
    if value['encoding'] == 'srgb':
        channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                    for c in channels]
    return tuple(channels)


def _finite_number(value, code, message):
    require(type(value) in (int, float) and math.isfinite(value), code, message)
    return float(value)


def _compile(graph, *, max_depth, max_work):
    nodes = {node['id']: node for node in graph['nodes']}
    output = graph['output']
    order, heights, visiting = [], {}, set()

    def visit(identifier, depth):
        require(depth <= max_depth, 'LOOKDEV_GRAPH_DEPTH',
                'Reachable graph exceeds the evaluation depth limit.')
        require(identifier not in visiting, 'LOOKDEV_CYCLE', 'Cyclic graph dependency.')
        if identifier in heights:
            require(depth + heights[identifier] - 1 <= max_depth,
                    'LOOKDEV_GRAPH_DEPTH', 'Reachable graph exceeds the evaluation depth limit.')
            return heights[identifier]
        require(identifier in nodes, 'LOOKDEV_REFERENCE', 'Graph refers to a missing node.')
        visiting.add(identifier)
        node = nodes[identifier]
        height = 1
        for link in node['inputs'].values():
            height = max(height, 1 + visit(link['node'], depth + 1))
        visiting.remove(identifier)
        require(depth + height - 1 <= max_depth, 'LOOKDEV_GRAPH_DEPTH',
                'Reachable graph exceeds the evaluation depth limit.')
        heights[identifier] = height
        order.append(node)
        require(len(order) <= max_work, 'LOOKDEV_GRAPH_WORK',
                'Reachable graph exceeds the compile work limit.')
        return height

    visit(output['node'], 1)
    return tuple(order)


def _sample(sampler, reference, location, channels):
    require(sampler is not None, 'LOOKDEV_GRAPH_SAMPLE',
            'A reachable texture node requires a verified texture sampler.')
    try:
        value = sampler(dict(reference), location, channels)
    except RigError:
        raise
    except Exception as exc:
        raise RigError('LOOKDEV_GRAPH_SAMPLE', 'Texture sampler could not provide a verified sample.') from exc
    if channels in ('r', 'g', 'b', 'a'):
        value = _finite_number(value, 'LOOKDEV_GRAPH_SAMPLE',
                               'Texture sampler must return a finite scalar.')
        require(0 <= value <= 1, 'LOOKDEV_GRAPH_SAMPLE',
                'Texture scalar samples must be normalized to [0,1].')
        return value
    expected = 3 if channels == 'rgb' else 4
    require(isinstance(value, (tuple, list)) and len(value) == expected,
            'LOOKDEV_GRAPH_SAMPLE', 'Texture sampler returned the wrong channel count.')
    color = tuple(_finite_number(channel, 'LOOKDEV_GRAPH_SAMPLE',
                                 'Texture color samples must be finite.') for channel in value)
    require(all(0 <= channel <= 1 for channel in color), 'LOOKDEV_GRAPH_SAMPLE',
            'Texture color samples must be normalized to [0,1].')
    return color[:3]


def evaluate_material_graph(registry, material_reference, sample_locations, *,
                            sampler: Callable | None = None, max_depth=64,
                            max_work=10000):
    """Evaluate one effective material graph at each supplied sample location.

    ``sampler`` is called as ``sampler(texture_ref, location, channels)`` and
    must return one verified normalized scalar or RGB/RGBA tuple for that exact
    selection. Results are returned only after every location has succeeded.
    """
    require(type(max_depth) is int and 1 <= max_depth <= 256,
            'LOOKDEV_GRAPH_LIMIT', 'max_depth must be an integer from 1 through 256.')
    require(type(max_work) is int and 1 <= max_work <= 1_000_000,
            'LOOKDEV_GRAPH_LIMIT', 'max_work must be an integer from 1 through 1000000.')
    require(isinstance(sample_locations, (list, tuple)) and len(sample_locations) <= 10000,
            'LOOKDEV_GRAPH_LOCATIONS', 'Expected at most 10000 sample locations.')
    effective = registry.effective_material(material_reference)
    require(effective.get('graph') is not None, 'LOOKDEV_GRAPH_MISSING',
            'Effective material has no graph to evaluate.')
    graph = registry.get(effective['graph'])
    order = _compile(graph, max_depth=max_depth, max_work=max_work)
    require(len(order) * len(sample_locations) <= max_work,
            'LOOKDEV_GRAPH_WORK', 'Graph sample work exceeds the evaluation work limit.')
    require(all(node['type'] != 'texture' for node in order) or callable(sampler),
            'LOOKDEV_GRAPH_SAMPLE', 'A reachable texture node requires a verified texture sampler.')
    results = []
    for location in sample_locations:
        values = {}
        for node in order:
            kind = node['type']
            inputs = node['inputs']
            if kind == 'constant-float':
                result = float(node['value'])
            elif kind == 'constant-color':
                result = _linear_color(node['value'])
            elif kind == 'texture':
                result = _sample(sampler, node['texture'], location, node['channels'])
            elif kind == 'multiply-float':
                result = values[inputs['a']['node']] * values[inputs['b']['node']]
                require(math.isfinite(result) and abs(result) <= 1e9,
                        'LOOKDEV_GRAPH_RANGE', 'Graph multiplication exceeds the finite +/-1e9 bound.')
            elif kind == 'clamp-float':
                result = min(1.0, max(0.0, values[inputs['value']['node']]))
            elif kind == 'mix-color':
                left = values[inputs['a']['node']]
                right = values[inputs['b']['node']]
                factor = values[inputs['factor']['node']]
                result = tuple(a * (1.0 - factor) + b * factor
                               for a, b in zip(left[:3], right[:3]))
            elif kind == 'principled-output':
                result = dict(effective['surface'])
                result['base_color'] = [*values[inputs['base_color']['node']][:3],
                                        effective['surface'].get('base_color', [0, 0, 0, 1])[3]]
                result['metallic'] = values[inputs['metallic']['node']]
                result['roughness'] = values[inputs['roughness']['node']]
            else:
                raise RigError('LOOKDEV_GRAPH_UNSUPPORTED', 'Unsupported reachable graph node: ' + str(kind))
            values[node['id']] = result
        surface = values[graph['output']['node']]
        require(isinstance(surface, dict), 'LOOKDEV_GRAPH_OUTPUT',
                'Graph did not produce a principled surface.')
        results.append(surface)
    return results

