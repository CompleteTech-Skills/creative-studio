"""Read-only dry-run planning for studio-project targets."""
import argparse
import hashlib
import json
import os
import stat
from pathlib import Path
import sys

from studio_project_contracts import validate_project
from studio_artifact_cache import cache_key

MAX_JOBS = 64
MAX_KEY_FILE_BYTES = 1024 * 1024 * 1024


def plan_build(project, project_root='.', target=None, jobs=4, tool_versions=None):
    """Return a read-only plan and keys where declared tools and bytes are available.

    ``tool_versions`` maps stage names to explicit, non-empty version strings.
    Keys stay unresolved when a tool version, input, or prerequisite output is
    unavailable. File reads are capped at MAX_KEY_FILE_BYTES.
    """
    if type(jobs) is not int or not 1 <= jobs <= MAX_JOBS:
        raise ValueError(f'jobs must be an integer from 1 to {MAX_JOBS}')
    order = validate_project(project)
    by_id = {item['id']: item for item in project['targets']}
    if target is not None and target not in by_id:
        raise ValueError(f'unknown target: {target}')
    selected = set(order) if target is None else set()
    if target is not None:
        pending = [target]
        while pending:
            identifier = pending.pop()
            if identifier in selected:
                continue
            selected.add(identifier)
            pending.extend(by_id[identifier]['depends_on'])
    selected_order = [identifier for identifier in order if identifier in selected]
    producers = {path: item['id'] for item in project['targets'] for path in item['outputs']}
    base = Path(project_root)

    def status(relative):
        return 'existing' if (base / relative).is_file() else 'missing'

    if tool_versions is not None and not isinstance(tool_versions, dict):
        raise ValueError('tool_versions must map stage names to version strings')
    tool_versions = {} if tool_versions is None else tool_versions

    def digest_file(relative):
        """Hash a regular, non-linked file with a strict byte bound."""
        path = base / relative
        try:
            if path.is_symlink():
                return None
            fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) |
                         getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_KEY_FILE_BYTES:
                    return None
                digest, total = hashlib.sha256(), 0
                while True:
                    block = stream.read(min(1024 * 1024, MAX_KEY_FILE_BYTES + 1 - total))
                    if not block:
                        return digest.hexdigest() if total == info.st_size else None
                    total += len(block)
                    if total > MAX_KEY_FILE_BYTES:
                        return None
                    digest.update(block)
        except OSError:
            return None

    stages = []
    stage_keys = {}
    for identifier in selected_order:
        item = by_id[identifier]
        direct_deps = set(item['depends_on'])
        dependency_outputs = [
            {'path': path, 'producer': dep, 'status': status(path), 'bytes': 'unresolved'}
            for dep in item['depends_on'] if dep in selected
            for path in by_id[dep]['outputs']
        ]
        inputs = []
        named_hashes = {}
        ready = isinstance(tool_versions.get(item['stage']), str) and bool(tool_versions[item['stage']].strip())
        for path in item['inputs']:
            owner = producers.get(path)
            if owner in selected and owner in direct_deps:
                continue
            inputs.append({'path': path, 'status': status(path)})
            digest = digest_file(path)
            if digest is None:
                ready = False
            else:
                named_hashes[f'input/{hashlib.sha256(identifier.encode()).hexdigest()}/{path}'] = digest
        for dep in item['depends_on']:
            if dep not in selected:
                continue
            if stage_keys.get(dep) is None:
                ready = False
            for path in by_id[dep]['outputs']:
                digest = digest_file(path)
                if digest is None:
                    ready = False
                else:
                    named_hashes[f'dependency/{hashlib.sha256(dep.encode()).hexdigest()}/{path}'] = digest
                    next(record for record in dependency_outputs
                         if record['producer'] == dep and record['path'] == path)['bytes'] = digest
        key = None
        if ready:
            key = cache_key(item['stage'], named_hashes,
                            {'target': identifier, 'stage': item['stage'], 'resources': item['resources']},
                            tool_versions[item['stage']])
        stage_keys[identifier] = key
        stages.append({'target': identifier, 'stage': item['stage'], 'key': key,
                       'depends_on': [dep for dep in item['depends_on'] if dep in selected],
                       'inputs': inputs, 'dependency_outputs': dependency_outputs,
                       'outputs': [{'path': path, 'status': status(path)} for path in item['outputs']],
                       'resources': dict(item['resources'])})
    return {'order': selected_order, 'jobs': jobs, 'stages': stages,
            'dependency_bytes': 'unresolved where unavailable; no execution or cache lookup performed'}


def build_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', default='studio-project.json')
    parser.add_argument('--target')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error('only --dry-run planning is implemented')
    try:
        project_path = Path(args.file)
        project = json.loads(project_path.read_text(encoding='utf-8'))
        plan = plan_build(project, project_path.parent, args.target, args.jobs)
        print(json.dumps(plan, indent=2))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f'studio build: {exc}', file=sys.stderr)
        return 2
    return 0


main = build_main

if __name__ == '__main__':
    raise SystemExit(build_main())
