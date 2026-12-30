"""Read-only rebuild impact reports for verified Scene3D snapshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scene3d_contracts import all_refs, load_project


def _shot_closures(bundle):
    """Return shot IDs mapped to their complete typed dependency path closure."""
    documents = bundle['documents']
    result = {}
    for shot_ref in bundle['project']['shots']:
        shot = documents[shot_ref['path']]
        shot_id = shot['id']
        paths = set()
        pending = [(shot_ref['path'], ())]
        while pending:
            path, ancestry = pending.pop()
            if path in paths:
                continue
            paths.add(path)
            document = documents.get(path)
            if document is None:
                # load_project normally guarantees this cannot happen. Keep the
                # report conservative if a future loader exposes partial data.
                continue
            for reference in all_refs(document):
                child = reference['path']
                if child not in paths:
                    pending.append((child, ancestry + (path,)))
        result[shot_id] = paths
    return result


def impact_report(before, after):
    """Compare two fully verified snapshots without changing either input.

    Changes are classified by exact inventory bytes. Project manifest edits are
    intentionally omitted: they can alter labels or other global metadata but
    do not by themselves invalidate a scene input. Shot closures are derived
    solely from schema-typed references in each verified shot.
    """
    before_bundle = load_project(Path(before))
    after_bundle = load_project(Path(after))
    before_inventory = before_bundle['inventory']
    after_inventory = after_bundle['inventory']
    before_shots = _shot_closures(before_bundle)
    after_shots = _shot_closures(after_bundle)

    changed_paths = sorted((set(before_inventory) | set(after_inventory)) - {'project.json'})
    changes = []
    for path in changed_paths:
        left = before_inventory.get(path)
        right = after_inventory.get(path)
        if left is None:
            status = 'added'
        elif right is None:
            status = 'removed'
        elif left['sha256'] != right['sha256']:
            status = 'changed'
        else:
            continue

        affected = sorted(
            shot_id for shot_id in set(before_shots) | set(after_shots)
            if path in before_shots.get(shot_id, set()) or path in after_shots.get(shot_id, set())
        )
        # Include only closures that actually contain this path, keeping the
        # dependency explanation useful and stable for shared inputs.
        dependency_paths = sorted({
            dependency
            for shot_id in affected
            for closure in (before_shots.get(shot_id, set()), after_shots.get(shot_id, set()))
            if path in closure
            for dependency in closure
        })
        changes.append(dict(status=status, path=path, affected_shots=affected,
                            dependency_paths=dependency_paths))
    return {'changes': changes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path, help='verified earlier Scene3D snapshot')
    parser.add_argument('after', type=Path, help='verified later Scene3D snapshot')
    args = parser.parse_args(argv)
    print(json.dumps(impact_report(args.before, args.after), sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
