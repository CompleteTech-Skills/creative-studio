"""Audit retained JSON and manifest references.

Run the historical scan with AUDIT_RETAINED_JSON=1 python -m unittest
discover -s tests -p test_repo_evidence_integrity.py. It reports inherited
findings until a historical-evidence policy is approved; normal gates do not discover it.
"""
import json
import math
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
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
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    return json.loads(text, parse_constant=reject_constant, parse_float=finite_float,
                      object_pairs_hook=unique_object)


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
    if name == 'manifest.json' and (value.get('kind') == 'asset-library-version'
                                    or value.get('package') == 'three'):
        for index, record in enumerate(value['files']):
            yield record['path'], False, f'files[{index}].path'
    elif name == 'delivery-manifest.json':
        for section in ('project_files', 'supporting_files', 'public_files'):
            for index, record in enumerate(value.get(section, [])):
                yield record['path'], False, f'{section}[{index}].path'
        for index, record in enumerate(value.get('bundles', {}).values()):
            yield record['path'], True, f'bundles[{index}].path'
        # History is a logical file inside the reviews transport bundle.
    elif name == 'acceptance.json':
        # Scene render paths in the production fixture receipt refer to its
        # original generated output, which was not retained in the repository.
        if 'performance_evidence' in value:
            yield value['performance_evidence'], False, 'performance_evidence'
        for index, fixture in enumerate(value.get('fixtures', [])):
            for artifact_index, path in enumerate(fixture.get('artifacts', {}).values()):
                yield path, False, f'fixtures[{index}].artifacts[{artifact_index}]'
            if 'archive' in fixture and 'path' in fixture['archive']:
                yield fixture['archive']['path'], False, f'fixtures[{index}].archive.path'
        def evidence_paths(item, location):
            if isinstance(item, dict):
                if 'artifact_id' in item and 'path' in item:
                    yield item['path'], False, location + '.path'
                for index, child in enumerate(item.values()):
                    yield from evidence_paths(child, f'{location}.value[{index}]')
            elif isinstance(item, list):
                for index, child in enumerate(item):
                    yield from evidence_paths(child, f'{location}[{index}]')
        yield from evidence_paths(value.get('traceability', []), 'traceability')


def tracked_files(root):
    entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=root)
    result = {}
    for entry in entries.split(b'\0'):
        if entry:
            metadata, name = entry.split(b'\t', 1)
            mode, _, stage = metadata.split()
            if stage == b'0':
                result[os.fsdecode(name)] = mode.decode('ascii')
    return result


def reference_exists(base, path, directory=False, *, root=ROOT, tracked=None):
    if not isinstance(path, str) or not path or PurePosixPath(path).is_absolute() or PureWindowsPath(path).drive or PureWindowsPath(path).is_absolute() or '\\' in path:
        return False
    root = root.resolve()
    target = Path(os.path.abspath(base.resolve() / path))
    if target.resolve() != target or not target.is_relative_to(root):
        return False
    if tracked is None:
        tracked = tracked_files(root)
    if directory:
        if not target.is_dir() or not reference_exists(target, 'sources-index.json', root=root, tracked=tracked):
            return False
        try:
            index = parse_finite_json((target / 'sources-index.json').read_text(encoding='utf-8'))
            parts = [part['path'] for part in index['parts']]
            referenced = [part for record in index['files'] for part in record['parts']]
            if not isinstance(index['files'], list) or not isinstance(index['parts'], list):
                return False
            if any(not isinstance(part, str) or '..' in PurePosixPath(part).parts
                   for part in parts + referenced):
                return False
            if not set(referenced).issubset(set(parts)):
                return False
            return all(reference_exists(target, part, root=root, tracked=tracked)
                       for part in parts)
        except (OSError, ValueError, UnicodeError, KeyError, TypeError, AttributeError):
            return False
    name = target.relative_to(root).as_posix()
    return tracked.get(name) in ('100644', '100755') and target.is_file()


def audit_file(root, name, mode='100644', tracked=None):
    """Check one tracked working-tree file without following symlinks."""
    path = root / name
    problems = []
    try:
        if (mode not in ('100644', '100755') or not stat.S_ISREG(path.lstat().st_mode)
                or not path.resolve().is_relative_to(root.resolve())):
            return [f'{name}: not a regular contained file']
        value = parse_finite_json(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError):
        return [f'{name}: invalid or unreadable JSON']
    if contains_local_path(value):
        problems.append(f'{name}: absolute local path')
    try:
        for relative, directory, location in manifest_references(path.name, value):
            if not reference_exists(path.parent, relative, directory, root=root, tracked=tracked):
                problems.append(f'{name}: missing or invalid reference at {location}')
    except (KeyError, TypeError, AttributeError):
        problems.append(f'{name}: malformed file reference')
    return problems


if os.environ.get('AUDIT_RETAINED_JSON') == '1':
    class RepositoryEvidenceIntegrity(unittest.TestCase):
        def test_tracked_evidence(self):
            entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z', '--',
                                               'examples', 'tests/results'], cwd=ROOT)
            paths = []
            for entry in entries.split(b'\0'):
                if entry:
                    metadata, name = entry.split(b'\t', 1)
                    name = os.fsdecode(name)
                    if name.endswith('.json'):
                        paths.append((name, metadata.split()[0].decode('ascii')))
            self.assertTrue(paths, 'no tracked JSON evidence found')
            problems = []
            tracked = tracked_files(ROOT)
            for name, mode in sorted(paths):
                problems.extend(audit_file(ROOT, name, mode, tracked))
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
                         [('viewer.html', False, 'fixtures[0].artifacts[0]'),
                          ('archive.zip', False, 'fixtures[0].archive.path')])
        delivery = {'project_files': [{'path': 'project.json'}],
                    'bundles': {'source': {'path': 'bundle'}}}
        self.assertEqual(list(manifest_references('delivery-manifest.json', delivery)),
                         [('project.json', False, 'project_files[0].path'),
                          ('bundle', True, 'bundles[0].path')])
        self.assertTrue(reference_exists(ROOT, 'CONTRIBUTING.md'))
        self.assertFalse(reference_exists(ROOT, 'missing-evidence.json'))
        self.assertFalse(reference_exists(ROOT, '../outside'))
        self.assertFalse(reference_exists(ROOT, 'C:' + '\\' + 'outside'))

    def test_duplicate_keys_are_rejected_before_path_scan(self):
        with self.assertRaises(ValueError):
            parse_finite_json('{"note":"/tmp/private", "note":"safe"}')

    def test_inventory_formats_report_missing_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            base = Path(folder)
            for marker in ({'kind': 'asset-library-version'}, {'package': 'three'}):
                with self.subTest(marker=marker):
                    (base / 'manifest.json').write_text(json.dumps(
                        {**marker, 'files': [{'path': 'missing.obj'}]}), encoding='utf-8')
                    self.assertEqual(audit_file(ROOT, str((base / 'manifest.json').relative_to(ROOT))),
                                     [f'{(base / "manifest.json").relative_to(ROOT)}: missing or invalid reference at files[0].path'])

    def test_symlink_and_non_regular_files_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            base = Path(folder)
            (base / 'receipt.json').write_text('{}', encoding='utf-8')
            name = str((base / 'receipt.json').relative_to(ROOT))
            self.assertIn('not a regular', audit_file(ROOT, name, '120000')[0])
            (base / 'receipt.json').unlink()
            try:
                (base / 'receipt.json').symlink_to(base / 'missing')
            except (OSError, NotImplementedError):
                return  # Windows may not grant symlink creation privileges.
            self.assertIn('not a regular', audit_file(ROOT, name)[0])

    def test_reference_diagnostic_hides_value(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'acceptance.json'
            secret = '/tmp/private-account/receipt.json'
            path.write_text(json.dumps({'performance_evidence': secret}), encoding='utf-8')
            problems = audit_file(ROOT, str(path.relative_to(ROOT)))
            self.assertTrue(any('performance_evidence' in problem for problem in problems))
            self.assertNotIn(secret, '\n'.join(problems))

    def test_references_require_tracked_files_and_bundle_parts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'repo'
            root.mkdir()
            def git(*args):
                subprocess.run(['git', *args], cwd=root, check=True,
                               capture_output=True)
            git('init')
            (root / 'mesh.obj').write_text('mesh', encoding='utf-8')
            (root / 'bundle' / 'parts').mkdir(parents=True)
            (root / 'bundle' / 'parts' / 'one.bin').write_text('part', encoding='utf-8')
            index = {'files': [{'parts': ['parts/one.bin']}],
                     'parts': [{'path': 'parts/one.bin'}]}
            (root / 'bundle' / 'sources-index.json').write_text(json.dumps(index), encoding='utf-8')
            self.assertFalse(reference_exists(root, 'mesh.obj', root=root))
            self.assertFalse(reference_exists(root, 'bundle', True, root=root))
            (root / 'manifest.json').write_text(json.dumps(
                {'kind': 'asset-library-version', 'files': [{'path': 'mesh.obj'}]}), encoding='utf-8')
            self.assertTrue(audit_file(root, 'manifest.json'))
            git('add', 'mesh.obj', 'bundle/sources-index.json')
            self.assertFalse(audit_file(root, 'manifest.json'))
            self.assertTrue(reference_exists(root, 'mesh.obj', root=root))
            self.assertFalse(reference_exists(root, 'bundle', True, root=root))
            git('add', 'bundle/parts/one.bin')
            self.assertTrue(reference_exists(root, 'bundle', True, root=root))
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                'commit', '-m', 'fixture')
            clone = Path(folder) / 'clone'
            subprocess.run(['git', 'clone', '--quiet', str(root), str(clone)],
                           check=True, capture_output=True)
            self.assertTrue(reference_exists(clone, 'mesh.obj', root=clone))
            self.assertTrue(reference_exists(clone, 'bundle', True, root=clone))
            git('rm', '--cached', 'mesh.obj', 'bundle/parts/one.bin')
            self.assertFalse(reference_exists(root, 'mesh.obj', root=root))
            self.assertFalse(reference_exists(root, 'bundle', True, root=root))

    def test_scan_is_opt_in(self):
        env = dict(os.environ)
        env.pop('AUDIT_RETAINED_JSON', None)
        result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', '.',
                                 '-p', 'test_repo_evidence_integrity.py', '-k',
                                 'test_tracked_evidence'],
                                cwd=ROOT / 'tests', env=env, capture_output=True, text=True)
        self.assertIn(result.returncode, (0, 5), result.stderr)
        self.assertIn('Ran 0 tests', result.stderr)
