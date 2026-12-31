"""Read-only dry-run planning for studio-project targets."""
import argparse
import json
from pathlib import Path
import sys

from studio_project_contracts import validate_project

MAX_JOBS = 64


def plan_build(project, project_root='.', target=None, jobs=4):
    """Return a read-only plan; dependency output bytes remain unresolved."""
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

    stages = []
    for identifier in selected_order:
        item = by_id[identifier]
        direct_deps = set(item['depends_on'])
        dependency_outputs = [
            {'path': path, 'producer': dep, 'status': status(path), 'bytes': 'unresolved'}
            for dep in item['depends_on'] if dep in selected
            for path in by_id[dep]['outputs']
        ]
        inputs = []
        for path in item['inputs']:
            owner = producers.get(path)
            if owner in selected and owner in direct_deps:
                continue
            inputs.append({'path': path, 'status': status(path)})
        stages.append({'target': identifier, 'stage': item['stage'],
                       'depends_on': [dep for dep in item['depends_on'] if dep in selected],
                       'inputs': inputs, 'dependency_outputs': dependency_outputs,
                       'outputs': [{'path': path, 'status': status(path)} for path in item['outputs']],
                       'resources': dict(item['resources'])})
    return {'order': selected_order, 'jobs': jobs, 'stages': stages,
            'dependency_bytes': 'unresolved; no execution or cache lookup performed'}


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
