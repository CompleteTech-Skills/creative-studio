"""Compare two verified Director graph bundles without executing native work."""
from collections import deque
import argparse
import json
from pathlib import Path
import sys

import director_contracts as dc
from director_graph import _read, impact, traceability
from rig_errors import RigError, decode_json


def _bundle(root):
    """Load and revalidate one demonstration bundle using bounded readers."""
    root = Path(root)
    request = decode_json(dc._read_json_file(root / 'request.json'))
    dc.validate_method_request('GraphCompiler.compile', request)
    result = decode_json(dc._read_json_file(root / 'graph.json'))
    dc.validate_method_result('GraphCompiler.compile', result, request)
    if result['status'] != 'succeeded' or result['value'] is None:
        raise RigError('DIRECTOR_REVIEW_COMPILE', 'A review bundle must contain a successful compilation.', stage='review')
    plan = decode_json(_read(root, request['input']['plan']))
    mappings = traceability(plan, result['value'], request=request, root=root)
    return dict(root=root, request=request, result=result, plan=plan,
                graph=result['value'], traceability=mappings)


def _ref_key(ref):
    return (ref['artifact_id'], ref['semantic_version'], ref['path'], ref['sha256'], ref['byte_size'])


def _edge_map(graph):
    return {(edge['source'], edge['target'], json.dumps(edge['artifact'], sort_keys=True, separators=(',', ':')))
            for edge in graph['edges']}


def _direct_changes(previous, current):
    before = {node['id']: {key: value for key, value in node.items() if key != 'cache_key'}
              for node in previous['nodes']}
    after = {node['id']: {key: value for key, value in node.items() if key != 'cache_key'}
             for node in current['nodes']}
    changed = {key for key in set(before) | set(after) if before.get(key) != after.get(key)}
    old_edges, new_edges = _edge_map(previous), _edge_map(current)
    changed.update(edge[1] for edge in old_edges ^ new_edges)
    return changed


def _global_bindings_differ(previous, current):
    """Capability and resolution evidence bind every compiled node directly."""
    left, right = previous['request']['input'], current['request']['input']
    fields = ('capabilities', 'resolution')
    return any(left.get(name) != right.get(name) for name in fields)


def _paths(previous, current, impact_report, direct_ids):
    old_edges = _edge_map(previous)
    new_edges = _edge_map(current)
    adjacency = {}
    for edge in old_edges | new_edges:
        source, target, _artifact = edge
        adjacency.setdefault(source, {}).setdefault(target, set()).add(
            'both' if edge in old_edges and edge in new_edges else 'previous' if edge in old_edges else 'current')
    starts = sorted(direct_ids & (set(impact_report['stale']) - set(impact_report['removed'])))
    after_ids = {node['id'] for node in current['nodes']}
    paths = []
    for target in sorted((set(impact_report['stale']) & after_ids) - direct_ids):
        found = None
        for start in starts:
            queue = deque([(start, [])])
            visited = {start}
            while queue:
                node, path = queue.popleft()
                if node == target:
                    found = path
                    break
                for child in sorted(adjacency.get(node, {})):
                    if child not in visited:
                        visited.add(child)
                        labels = sorted(adjacency[node][child])
                        queue.append((child, path + [dict(source=node, target=child, revisions=labels)]))
            if found is not None:
                break
        if found is not None:
            paths.append(dict(node=target, edges=found))
    return paths


def review_bundles(previous_root, current_root):
    """Return deterministic requirement and node impact for two local bundles."""
    before = _bundle(previous_root)
    after = _bundle(current_root)
    impact_report = impact(before['graph'], after['graph'])
    direct_ids = _direct_changes(before['graph'], after['graph'])
    if _global_bindings_differ(before, after):
        direct_ids.update(node['id'] for node in before['graph']['nodes'])
        direct_ids.update(node['id'] for node in after['graph']['nodes'])
    old_req = {item['requirement']: item for item in before['traceability']}
    new_req = {item['requirement']: item for item in after['traceability']}
    requirements = []
    for key in sorted(set(old_req) | set(new_req)):
        old, new = old_req.get(key), new_req.get(key)
        if old is None:
            classification = 'added'
        elif new is None:
            classification = 'removed'
        elif old['test'] != new['test'] or tuple(map(_ref_key, old['evidence'])) != tuple(map(_ref_key, new['evidence'])):
            classification = 'changed_binding'
        elif set(new['nodes']) & (set(impact_report['stale']) - direct_ids - set(impact_report['removed'])):
            classification = 'downstream_invalidated'
        elif set(new['nodes']) & direct_ids:
            classification = 'direct_change'
        else:
            classification = 'unaffected'
        requirements.append(dict(requirement=key, classification=classification,
                                 previous=old, current=new))
    removed = set(impact_report['removed'])
    changed = direct_ids - removed
    downstream = set(impact_report['stale']) - direct_ids - removed
    paths = _paths(before['graph'], after['graph'], impact_report, direct_ids)
    return dict(schema_version=1, kind='director-graph-review', read_only=True,
                compilation_status='verified', execution_performed=False, approval_granted=False,
                requirements=requirements,
                nodes=dict(stale=impact_report['stale'], direct=sorted(changed),
                           downstream_invalidated=sorted(downstream),
                           removed=sorted(removed), unaffected=impact_report['preserved']),
                paths=paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', required=True, type=Path, help='previous compiled bundle directory')
    parser.add_argument('--current', required=True, type=Path, help='revised compiled bundle directory')
    args = parser.parse_args(argv)
    try:
        report = review_bundles(args.previous, args.current)
        print(json.dumps(report, sort_keys=True, separators=(',', ':')))
        return 0
    except (RigError, OSError, ValueError, KeyError) as exc:
        error = exc.report if isinstance(exc, RigError) else str(exc)
        print(json.dumps(dict(kind='director-graph-review', status='failed', error=error), sort_keys=True))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
