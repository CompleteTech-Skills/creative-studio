"""Read-only semantic comparison of two studio-project v1 documents."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from studio_project_contracts import validate_project

_CHUNK_SIZE = 1024 * 1024


def _load_project(filename):
    project_path = Path(filename).expanduser().resolve()
    try:
        with project_path.open('r', encoding='utf-8') as stream:
            project = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'cannot read project {filename!s}: {exc}') from exc
    try:
        validate_project(project)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid project {filename!s}: {exc}') from exc
    return project_path.parent, project


def _input_digest(project_dir, relative):
    """Hash one regular input with bounded memory and reject escaping links."""
    root = project_dir.resolve()
    candidate = root.joinpath(*relative.split('/'))
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
        if not resolved.is_file():
            raise ValueError('input is not a regular file')
        digest = hashlib.sha256()
        with resolved.open('rb') as stream:
            while True:
                block = stream.read(_CHUNK_SIZE)
                if not block:
                    break
                digest.update(block)
        return digest.hexdigest()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f'cannot safely read input {relative!r}: {exc}') from exc


def _hashes(project_dir, project):
    return {target['id']: {path: _input_digest(project_dir, path)
                           for path in sorted(target['inputs'])}
            for target in sorted(project['targets'], key=lambda item: item['id'])}


def _reaches(successors, start, goal):
    pending = list(successors.get(start, ()))
    seen = set()
    while pending:
        item = pending.pop()
        if item == goal:
            return True
        if item not in seen:
            seen.add(item)
            pending.extend(successors.get(item, ()))
    return False


def compare_projects(old_project, new_project, old_dir, new_dir):
    """Return a deterministic semantic comparison of two valid projects."""
    validate_project(old_project)
    validate_project(new_project)
    old_targets = {item['id']: item for item in old_project['targets']}
    new_targets = {item['id']: item for item in new_project['targets']}
    old_hashes = _hashes(old_dir, old_project)
    new_hashes = _hashes(new_dir, new_project)
    records = {}
    direct_causes = {}
    for identifier in sorted(old_targets.keys() | new_targets.keys()):
        before = old_targets.get(identifier)
        after = new_targets.get(identifier)
        causes = []
        changed_fields = []
        if before is None:
            change = 'added'
            causes.append('target_added')
            changed_fields.append('target')
        elif after is None:
            change = 'removed'
            causes.append('target_removed')
            changed_fields.append('target')
        else:
            for field in ('stage', 'resources', 'outputs', 'depends_on'):
                before_value = before[field]
                after_value = after[field]
                if field in ('outputs', 'depends_on'):
                    before_value = set(before_value)
                    after_value = set(after_value)
                if before_value != after_value:
                    causes.append(f'{field}_changed')
                    changed_fields.append(field)
            before_inputs = old_hashes[identifier]
            after_inputs = new_hashes[identifier]
            for path in sorted(before_inputs.keys() | after_inputs.keys()):
                if before_inputs.get(path) != after_inputs.get(path):
                    causes.append(f'input_hash_changed:{path}')
                    changed_fields.append('inputs')
            change = 'modified' if causes else 'unchanged'
        if change != 'unchanged':
            direct_causes[identifier] = causes
        records[identifier] = dict(id=identifier, change=change, changed_fields=changed_fields)

    successors = {identifier: [] for identifier in new_targets}
    for identifier, target in new_targets.items():
        for prerequisite in target['depends_on']:
            successors[prerequisite].append(identifier)
    for child_list in successors.values():
        child_list.sort()
    for identifier, record in records.items():
        causes = direct_causes.get(identifier, [])
        if causes:
            record['status'] = 'stale'
            record['direct_causes'] = causes
            record['downstream_causes'] = []
        else:
            affecting = [cause for cause in sorted(direct_causes)
                         if _reaches(successors, cause, identifier)]
            record['status'] = 'stale' if affecting else 'clean'
            record['direct_causes'] = []
            record['downstream_causes'] = affecting
    return {
        'schema_version': 1,
        'old_project_id': old_project['project_id'],
        'new_project_id': new_project['project_id'],
        'targets': [records[key] for key in sorted(records)],
    }


def format_text(report):
    rows = report['targets']
    stale = [row for row in rows if row['status'] == 'stale']
    clean = [row for row in rows if row['status'] == 'clean']
    lines = [f"Project diff: {report['old_project_id']} -> {report['new_project_id']}",
             f"{len(stale)} stale target(s), {len(clean)} clean target(s)."]
    for row in rows:
        if row['status'] == 'clean':
            continue
        why = row['direct_causes'] or [f"downstream of {', '.join(row['downstream_causes'])}"]
        lines.append(f"{row['id']}: {row['change']} ({'; '.join(why)})")
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old', required=True, metavar='OLD_PROJECT.json')
    parser.add_argument('--new', required=True, metavar='NEW_PROJECT.json')
    parser.add_argument('--json', action='store_true', dest='as_json', help='emit deterministic JSON')
    args = parser.parse_args(argv)
    try:
        old_dir, old_project = _load_project(args.old)
        new_dir, new_project = _load_project(args.new)
        report = compare_projects(old_project, new_project, old_dir, new_dir)
    except (OSError, ValueError) as exc:
        print(f'studio-diff: {exc}', file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(',', ':')))
    else:
        print(format_text(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
