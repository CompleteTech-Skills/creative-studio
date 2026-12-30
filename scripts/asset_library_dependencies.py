"""Read-only, bounded reports for exact Asset Library dependency pins.

This module derives every result from the library's current immutable manifests.
It does not persist a graph or select a replacement version.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Protocol

from asset_library_contracts import validate
from asset_library_types import AssetRef
from rig_errors import RigError

MAX_GRAPH_NODES = 4096


class DependencyLibrary(Protocol):
    def list_references(self, *, limit: int | float = MAX_GRAPH_NODES) -> list[AssetRef]: ...
    def inspect(self, reference: AssetRef, *, verify_payloads: bool = True) -> dict: ...
    def read_own_file(self, reference: AssetRef, path: str) -> bytes: ...


def _key(ref: dict) -> tuple[str, str, str]:
    return ref['id'], ref['version'], ref['sha256']


def _ref(key: tuple[str, str, str]) -> dict[str, str]:
    return dict(id=key[0], version=key[1], sha256=key[2])


def _edge_key(edge: dict) -> tuple:
    target = edge['target']
    return (_key(target), edge['purpose'], edge['origin'], edge['relationship'], edge['required'],
            tuple(edge.get('capabilities', [])))


def dependency_report(library: DependencyLibrary, reference: AssetRef, *,
                      limit: int = MAX_GRAPH_NODES) -> dict[str, Any]:
    """Report the exact dependency graph reachable from ``reference``.

    ``list_references`` and ``inspect(..., verify_payloads=False)`` supply the
    snapshot. Payloads are checked separately with read_own_file, so an absent
    blob is reported as incomplete evidence rather than hiding its declarations.
    """
    if type(limit) is not int or not 1 <= limit <= MAX_GRAPH_NODES:
        raise RigError('LIBRARY_DEPENDENCIES_LIMIT', 'Graph limit must be a bounded positive integer.')
    validate(reference, 'AssetRef')
    root = dict(reference)

    listed = library.list_references(limit=min(limit + 1, MAX_GRAPH_NODES))
    truncated = len(listed) > limit
    listed = listed[:limit]
    refs = {_key(dict(item)): dict(item) for item in listed}
    root_key = _key(root)
    if root_key not in refs:
        # Exact inspect is authoritative for a requested reference; this also
        # distinguishes an absent root from a truncated inventory.
        manifest = library.inspect(root, verify_payloads=False)
        refs[root_key] = root
        if len(refs) > limit:
            raise RigError('LIBRARY_DEPENDENCIES_LIMIT', 'Requested graph exceeds the node bound.')
    else:
        manifest = None

    manifests: dict[tuple[str, str, str], dict] = {}
    declared: list[dict] = []
    missing_nodes: dict[tuple[str, str, str], list[str]] = {}
    missing_manifests: set[tuple[str, str, str]] = set()
    incomplete = []
    for node in sorted(refs):
        try:
            doc = manifest if node == root_key and manifest is not None else library.inspect(refs[node], verify_payloads=False)
        except Exception as exc:
            incomplete.append({'reference': _ref(node), 'reason': 'manifest-unavailable'})
            missing_manifests.add(node)
            continue
        manifests[node] = doc
        for dep in doc.get('dependencies', []):
            edge = {'source': _ref(node), 'target': dict(dep['target']), 'purpose': dep['purpose'],
                    'origin': dep['origin'], 'relationship': dep['relationship'],
                    'required': dep['required'], 'capabilities': list(dep.get('capabilities', []))}
            declared.append(edge)
        missing = []
        for file in doc.get('files', []):
            try:
                library.read_own_file(refs[node], file['path'])
            except Exception as exc:
                # read_own_file verifies the full manifest. Prefer its
                # structured logical path so one missing blob does not mark
                # every file in that manifest absent.
                failed_path = getattr(exc, 'report', {}).get('asset')
                paths = {item['path'] for item in doc.get('files', [])}
                missing.append(failed_path if failed_path in paths else file['path'])
        if missing:
            missing_nodes[node] = sorted(set(missing))

    declared.sort(key=lambda e: (_key(e['source']), _edge_key(e)))
    adjacency: dict[tuple, list[tuple]] = defaultdict(list)
    reverse: dict[tuple, list[tuple]] = defaultdict(list)
    for edge in declared:
        source, target = _key(edge['source']), _key(edge['target'])
        adjacency[source].append(target)
        reverse[target].append(source)
        if target not in refs:
            missing_manifests.add(target)
            incomplete.append({'reference': _ref(target), 'reason': 'manifest-unavailable'})
    for values in adjacency.values(): values.sort()
    for values in reverse.values(): values.sort()

    # Outgoing exact dependency reachability, excluding the root from its own
    # transitive list unless a cycle reaches it.
    reachable = set()
    queue = deque(adjacency[root_key])
    while queue:
        node = queue.popleft()
        if node in reachable: continue
        reachable.add(node)
        queue.extend(adjacency.get(node, []))

    distances = {root_key: 0}
    queue = deque([root_key])
    while queue:
        node = queue.popleft()
        for consumer in reverse.get(node, []):
            if consumer not in distances:
                distances[consumer] = distances[node] + 1
                queue.append(consumer)
    consumers = [{'reference': _ref(node), 'distance': distances[node],
                  'kind': 'direct' if distances[node] == 1 else 'transitive'}
                 for node in sorted(distances) if node != root_key]

    # A deterministic DFS reports one witness for each back edge. This stays
    # linear in nodes and edges even when malformed input contains dense cycles.
    color: dict[tuple, int] = {}
    parent: dict[tuple, tuple] = {}
    cycles = set()
    for start in sorted(manifests):
        if color.get(start, 0):
            continue
        color[start] = 1
        stack = [(start, iter(adjacency.get(start, [])))]
        while stack:
            node, targets = stack[-1]
            try:
                target = next(targets)
            except StopIteration:
                color[node] = 2
                stack.pop()
                continue
            if target not in manifests:
                continue
            if color.get(target, 0) == 0:
                parent[target] = node
                color[target] = 1
                stack.append((target, iter(adjacency.get(target, []))))
            elif color[target] == 1:
                chain = [node]
                while chain[-1] != target:
                    chain.append(parent[chain[-1]])
                cycles.add(tuple(reversed(chain)))
    cycle_rows = [{'path': [_ref(node) for node in (*cycle, cycle[0])]} for cycle in sorted(cycles)]

    pins: dict[str, set[str]] = defaultdict(set)
    for edge in declared:
        if _key(edge['source']) == root_key or _key(edge['source']) in reachable:
            pins[edge['target']['id']].add(edge['target']['version'])
    conflicts = [{'id': asset_id, 'versions': sorted(versions)}
                 for asset_id, versions in sorted(pins.items()) if len(versions) > 1]

    # Keep one deterministic shortest root-to-missing path per input. A single
    # BFS avoids enumerating an exponential number of paths through diamonds.
    path_parent: dict[tuple, tuple | None] = {root_key: None}
    queue = deque([root_key])
    while queue:
        node = queue.popleft()
        for target in adjacency.get(node, []):
            if target not in path_parent:
                path_parent[target] = node
                queue.append(target)
    missing_paths = []
    for target in sorted(set(missing_nodes) | missing_manifests):
        if target not in path_parent:
            continue
        path = [target]
        while path[-1] != root_key:
            path.append(path_parent[path[-1]])
        row = {'path': [_ref(node) for node in reversed(path)]}
        if target in missing_manifests:
            row['reason'] = 'manifest-unavailable'
        if target in missing_nodes:
            row['files'] = missing_nodes[target]
        missing_paths.append(row)
    missing_paths.sort(key=lambda row: tuple(_key(ref) for ref in row['path']))
    if truncated:
        incomplete.append({'reason': 'reference-inventory-truncated'})
    unique_incomplete = {(item.get('reference', {}).get('id'), item.get('reference', {}).get('version'),
                          item.get('reference', {}).get('sha256'), item['reason']): item
                         for item in incomplete}
    incomplete = [unique_incomplete[key] for key in sorted(unique_incomplete, key=lambda value: tuple('' if x is None else x for x in value))]
    return {'root': _ref(root_key), 'declared_edges': declared,
            'reachable': [_ref(node) for node in sorted(reachable)], 'consumers': consumers,
            'missing_paths': missing_paths, 'cycles': cycle_rows, 'conflicts': conflicts,
            'complete': not incomplete and not missing_nodes,
            'incomplete_reasons': incomplete,
            'missing_manifests': [_ref(node) for node in sorted(missing_manifests)],
            'payload_missing': [{'reference': _ref(node), 'files': paths}
                                for node, paths in sorted(missing_nodes.items())]}

