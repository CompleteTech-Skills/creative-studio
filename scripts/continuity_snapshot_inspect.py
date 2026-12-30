#!/usr/bin/env python3
"""Read-only byte and reference inspection for relocated continuity snapshots.

This checks pinned bytes and document structure. It does not replay state or
inspect native geometry, motion, rendering, or visual approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from continuity_contracts import (KINDS, MAX_BYTES, MAX_DEPENDENCY_BYTES,
                                  _read_regular_bytes, _reference_path,
                                  portable_path, validate_document)

DOCUMENT_KINDS = set(KINDS) | {'bindings'}
DEFAULT_READS = 4096
DEFAULT_DEPTH = 64
DEFAULT_DOCUMENTS = 4096


def _read(path, limit):
    return _read_regular_bytes(path, limit=limit)


def inspect_snapshot(root, snapshot_path, *, max_reads=DEFAULT_READS,
                     max_depth=DEFAULT_DEPTH, max_documents=DEFAULT_DOCUMENTS):
    """Inspect every declared dependency from a validated snapshot.

    ``snapshot_path`` is relative to ``root``. Output findings preserve a chain
    of portable paths from the snapshot through each document reference.
    """
    for name, value in (('max_reads', max_reads), ('max_depth', max_depth),
                        ('max_documents', max_documents)):
        minimum = 0 if name == 'max_depth' else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be a positive integer')
    root = Path(root).resolve(strict=True)
    snapshot_rel = portable_path(str(snapshot_path))
    snapshot_file = root.joinpath(*snapshot_rel.split('/'))
    snapshot_bytes = _read(snapshot_file, MAX_BYTES)
    snapshot = json.loads(snapshot_bytes.decode('utf-8'))
    snapshot = validate_document(snapshot, 'snapshot')
    findings, conflicts = [], []
    path_bindings = {}
    identity_bindings = {}
    seen = {}
    docs = 0
    reads = 1
    total_bytes = len(snapshot_bytes)
    verified_bytes = len(snapshot_bytes)
    unavailable = list(snapshot.get('unavailable_fields', []))

    def failure(status, chain, detail):
        findings.append({'status': status, 'chain': list(chain), 'path': chain[-1], 'detail': detail})

    def walk_ref(ref, chain, depth):
        nonlocal reads, docs, total_bytes, verified_bytes
        if depth > max_depth:
            failure('limit_depth', chain + [ref.get('path', '?')], 'maximum reference depth exceeded')
            return
        try:
            rel = portable_path(ref['path'])
        except (KeyError, ValueError) as exc:
            failure('invalid_reference', chain, str(exc)); return
        next_chain = chain + [rel]
        binding = (ref.get('id'), ref.get('version'), ref.get('sha256'), ref.get('kind'))
        path_key = rel.casefold()
        identity_key = (ref.get('kind'), ref.get('id'), ref.get('version'))
        prior_path = path_bindings.get(path_key)
        prior_identity = identity_bindings.get(identity_key)
        for prior in (prior_path, prior_identity):
            if prior is not None and prior != (rel, binding):
                conflicts.append({'path': rel, 'first': [prior[0], *prior[1]],
                                  'other': [rel, *binding], 'chain': next_chain})
        path_bindings.setdefault(path_key, (rel, binding))
        identity_bindings.setdefault(identity_key, (rel, binding))
        if path_key in seen:
            if seen[path_key] != ref.get('sha256'):
                failure('changed', next_chain, 'contradictory expected hashes for shared path')
            return
        if reads >= max_reads:
            failure('limit_reads', next_chain, 'maximum read count exceeded'); return
        if ref.get('kind') in DOCUMENT_KINDS and docs >= max_documents:
            failure('limit_documents', next_chain, 'maximum document count exceeded'); return
        reads += 1
        seen[path_key] = ref.get('sha256')
        try:
            target = _reference_path(root, rel)
            per_file_limit = MAX_BYTES if ref.get('kind') in DOCUMENT_KINDS else MAX_DEPENDENCY_BYTES
            data = _read(target, min(per_file_limit, MAX_DEPENDENCY_BYTES - total_bytes))
        except FileNotFoundError:
            failure('missing', next_chain, 'dependency is absent'); return
        except (OSError, ValueError) as exc:
            failure('unreadable', next_chain, str(exc)); return
        total_bytes += len(data)
        if total_bytes > MAX_DEPENDENCY_BYTES:
            failure('limit_bytes', next_chain, 'maximum aggregate dependency bytes exceeded'); return
        actual = hashlib.sha256(data).hexdigest()
        if actual != ref.get('sha256'):
            failure('changed', next_chain, 'dependency bytes do not match pinned sha256'); return
        verified_bytes += len(data)
        kind = ref.get('kind', '')
        if kind not in DOCUMENT_KINDS:
            return  # Native payloads are opaque leaves; their bytes were verified.
        docs += 1
        if docs > max_documents:
            failure('limit_documents', next_chain, 'maximum document count exceeded'); return
        try:
            value = validate_document(json.loads(data.decode('utf-8')), kind)
        except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
            failure('invalid_document', next_chain, str(exc)); return
        for child in _refs(value):
            walk_ref(child, next_chain, depth + 1)

    for ref in _refs(snapshot):
        walk_ref(ref, [snapshot_rel], 1)
    return {'status': 'verified' if not findings and not conflicts else 'incomplete',
            'snapshot_id': snapshot['snapshot_id'], 'verified_bytes': verified_bytes,
            'replayed_state': False, 'unavailable_fields': unavailable,
            'geometry_inspected': False, 'visual_approval': False,
            'findings': findings, 'conflicts': conflicts,
            'counts': {'reads': reads, 'documents': docs, 'unique_dependencies': len(seen),
                       'bytes_read': total_bytes}}


def _refs(value):
    """Collect contract refs by their complete typed shape."""
    if isinstance(value, dict):
        if set(value) == {'id', 'version', 'path', 'sha256', 'kind'}:
            yield value
        else:
            for item in value.values():
                yield from _refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _refs(item)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', help='snapshot path relative to --root')
    parser.add_argument('--root', required=True, help='relocated project root')
    parser.add_argument('--max-reads', type=int, default=DEFAULT_READS)
    parser.add_argument('--max-depth', type=int, default=DEFAULT_DEPTH)
    parser.add_argument('--max-documents', type=int, default=DEFAULT_DOCUMENTS)
    args = parser.parse_args(argv)
    try:
        result = inspect_snapshot(args.root, args.snapshot, max_reads=args.max_reads,
                                  max_depth=args.max_depth, max_documents=args.max_documents)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        result = {'status': 'invalid_snapshot', 'detail': str(exc), 'replayed_state': False}
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result['status'] == 'verified' else 1


if __name__ == '__main__':
    raise SystemExit(main())
