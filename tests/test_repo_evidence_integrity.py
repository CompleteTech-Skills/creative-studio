"""Audit tracked JSON evidence and the file references in retained manifests."""
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
# Match paths in prose as well as standalone values, without matching URL paths.
LOCAL_PATH = re.compile(
    r'(?<![\w./:\\-])(?:file://)?/(?:home|Users|root|tmp|var|opt|mnt|private|Volumes|etc|usr|workspace)(?:/|$)'
    r'|(?<![\w])(?:[A-Za-z]:[/\\]|\\\\[^\\\s]+\\)', re.IGNORECASE)


def parse_finite_json(text):
    def reject_constant(value):
        raise ValueError('non-finite JSON number')
    def finite_float(number):
        value = float(number)
        if not math.isfinite(value):
            raise ValueError('non-finite JSON number')
        return value
    return json.loads(text, parse_constant=reject_constant, parse_float=finite_float)


def contains_local_path(value):
    if isinstance(value, str):
        return bool(LOCAL_PATH.search(value))
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            if ('/' in current or '\\' in current) and LOCAL_PATH.search(current):
                return True
        elif isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return False


def manifest_references(name, value):
    """Yield fields whose formats explicitly describe retained files or bundles."""
    if not isinstance(value, dict):
        return
    if name == 'delivery-manifest.json':
        for section in ('project_files', 'supporting_files', 'public_files'):
            for record in value.get(section, []):
                yield record['path'], False
        for record in value.get('bundles', {}).values():
            yield record['path'], True
        # History is a logical file inside the reviews transport bundle.
    elif name == 'acceptance.json':
        # Scene render paths in the production fixture receipt refer to its
        # original generated output, which was not retained in the repository.
        if 'performance_evidence' in value:
            yield value['performance_evidence'], False
        for fixture in value.get('fixtures', []):
            for path in fixture.get('artifacts', {}).values():
                yield path, False
            if 'archive' in fixture and 'path' in fixture['archive']:
                yield fixture['archive']['path'], False
        def evidence_paths(item):
            if isinstance(item, dict):
                if 'artifact_id' in item and 'path' in item:
                    yield item['path'], False
                for child in item.values():
                    yield from evidence_paths(child)
            elif isinstance(item, list):
                for child in item:
                    yield from evidence_paths(child)
        yield from evidence_paths(value.get('traceability', []))


def reference_exists(base, path, directory=False):
    if not isinstance(path, str) or not path or PurePosixPath(path).is_absolute() or PureWindowsPath(path).drive or PureWindowsPath(path).is_absolute() or '\\' in path:
        return False
    target = (base / path).resolve()
    if not target.is_relative_to(ROOT.resolve()):
        return False
    return target.is_dir() if directory else target.is_file()


class RepositoryEvidenceIntegrity(unittest.TestCase):
    def test_tracked_evidence(self):
        names = subprocess.check_output(['git', 'ls-files', '-z', '--', 'examples', 'tests/results'], cwd=ROOT)
        paths = sorted(p for p in names.decode('utf-8').split('\0') if p.endswith('.json'))
        self.assertTrue(paths, 'no tracked JSON evidence found')
        problems = []
        for name in paths:
            path = ROOT / name
            try:
                value = parse_finite_json(path.read_text(encoding='utf-8'))
            except (OSError, ValueError, UnicodeError) as error:
                problems.append(f'{name}: invalid or unreadable JSON ({type(error).__name__})')
                continue
            if contains_local_path(value):
                problems.append(f'{name}: absolute local path')
            try:
                for relative, directory in manifest_references(path.name, value):
                    if not reference_exists(path.parent, relative, directory):
                        problems.append(f'{name}: missing or invalid reference {relative!r}')
            except (KeyError, TypeError) as error:
                problems.append(f'{name}: malformed file reference ({type(error).__name__})')
        if problems:
            self.fail('\n' + '\n'.join(problems))


class EvidenceAuditBehavior(unittest.TestCase):
    def test_rejects_nonfinite_numbers(self):
        with self.assertRaises(ValueError):
            parse_finite_json('{"value": 1e999}')
        with self.assertRaises(ValueError):
            parse_finite_json('{"value": NaN}')

    def test_recognizes_local_paths_in_nested_strings(self):
        self.assertTrue(contains_local_path({'note': 'file://' + '/home/' + 'operator/item'}))
        self.assertTrue(contains_local_path(['C:' + '\\' + 'Users' + '\\' + 'operator' + '\\item']))
        self.assertFalse(contains_local_path({'url': 'https://example.org/a', 'path': 'examples/a.json'}))

    def test_manifest_references_and_containment(self):
        acceptance = {'fixtures': [{'artifacts': {'viewer': 'viewer.html'},
                                    'archive': {'path': 'archive.zip'}}]}
        self.assertEqual(list(manifest_references('acceptance.json', acceptance)),
                         [('viewer.html', False), ('archive.zip', False)])
        delivery = {'project_files': [{'path': 'project.json'}],
                    'bundles': {'source': {'path': 'bundle'}}}
        self.assertEqual(list(manifest_references('delivery-manifest.json', delivery)),
                         [('project.json', False), ('bundle', True)])
        self.assertTrue(reference_exists(ROOT, 'CONTRIBUTING.md'))
        self.assertFalse(reference_exists(ROOT, 'missing-evidence.json'))
        self.assertFalse(reference_exists(ROOT, '../outside'))
        self.assertFalse(reference_exists(ROOT, 'C:' + '\\' + 'outside'))
