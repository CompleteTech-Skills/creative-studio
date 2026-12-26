"""Audit retained JSON and manifest references.

With requirements-delivery.txt installed, run the historical scan with
AUDIT_RETAINED_JSON=1 python -m unittest discover -s tests -p test_repo_evidence_integrity.py.
It reports inherited findings until a historical-evidence policy is approved.
Normal gates discover the behavior tests and leave the historical scan opt-in.
"""
from dataclasses import dataclass
import json
import math
import os
import stat
import tempfile
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from portable_paths import existing_relative
from production_sources import _path as delivery_path

# Match paths in prose as well as standalone values, without matching URL paths.
LOCAL_PATH = re.compile(
    r'(?<![\w./\\-])(?:'
    # The documented assistant:/root reviewer and its sub-agents are IDs.
    r'(?:(?<!\bassistant:)/root'
    r'|/(?:home|Users|tmp|var|opt|mnt|private|Volumes|etc|usr|workspace))'
    # Allow prose delimiters without treating a filename extension as a full stop.
    r"(?=$|[/\s,;:!?)}\]>\"'`’”]|\.(?!\w))"
    r'|[A-Za-z]:[/\\]|\\\\[^\\\s]+\\'
    r"|(?<!:)//[^/\\\s<>\"'`]+/[^/\\\s<>\"'`]+"
    r"|file:(?://[^/\\\s<>\"'`]*/|/(?!/))"
    r')', re.IGNORECASE)


@dataclass(frozen=True)
class Reference:
    path: object
    location: str
    kind: str = 'file'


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
            yield Reference(record['path'], f'files[{index}].path')
    elif name == 'rig.json' and value.get('kind') == 'hatch-3d-rig':
        yield Reference('identity.json', 'identity.json')
        yield Reference(value['source']['path'], 'source.path')
        for index, record in enumerate(value['source']['dependencies']):
            yield Reference(record['path'], f'source.dependencies[{index}].path')
        yield Reference(value['geometry']['data']['path'], 'geometry.data.path')
        for index, record in enumerate(value['skins']):
            yield Reference(record['data']['path'], f'skins[{index}].data.path')
        for section in ('animations', 'validation'):
            for index, record in enumerate(value[section]):
                yield Reference(record['path'], f'{section}[{index}].path')
        for index, record in enumerate(value['review']['receipts']):
            yield Reference(record['path'], f'review.receipts[{index}].path', 'rig-review')
    elif name == 'delivery-manifest.json':
        for section in ('project_files', 'supporting_files', 'public_files'):
            for index, record in enumerate(value.get(section, [])):
                yield Reference(record['path'], f'{section}[{index}].path')
        for index, record in enumerate(value.get('bundles', {}).values()):
            yield Reference(record['path'], f'bundles[{index}].path', 'bundle')
        # History is a logical file inside the reviews transport bundle.
    elif name == 'acceptance.json':
        # Scene render paths in the production fixture receipt refer to its
        # original generated output, which was not retained in the repository.
        if 'performance_evidence' in value:
            yield Reference(value['performance_evidence'], 'performance_evidence')
        for index, fixture in enumerate(value.get('fixtures', [])):
            for artifact_index, path in enumerate(fixture.get('artifacts', {}).values()):
                yield Reference(path, f'fixtures[{index}].artifacts[{artifact_index}]')
            if 'archive' in fixture and 'path' in fixture['archive']:
                yield Reference(fixture['archive']['path'], f'fixtures[{index}].archive.path')
        def evidence_paths(item, location):
            if isinstance(item, dict):
                if 'artifact_id' in item and 'path' in item:
                    yield Reference(item['path'], location + '.path')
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


def reference_exists(base, path, directory=False, *, root=ROOT, tracked=None, delivery=False):
    if not isinstance(path, str) or '\0' in path:
        return False
    try:
        root = root.resolve()
        target = delivery_path(base, path) if delivery or directory else base.resolve() / existing_relative(path)
        if not target.is_relative_to(root) or target.resolve() != target:
            return False
        if tracked is None:
            tracked = tracked_files(root)
        if directory:
            if not target.is_dir() or not reference_exists(target, 'sources-index.json', root=root,
                                                          tracked=tracked, delivery=True):
                return False
            index = parse_finite_json((target / 'sources-index.json').read_text(encoding='utf-8'))
            if not isinstance(index['files'], list) or not isinstance(index['parts'], list):
                return False
            parts = [part['path'] for part in index['parts']]
            referenced = [part for record in index['files'] for part in record['parts']]
            if not set(referenced).issubset(set(parts)):
                return False
            return all(reference_exists(target, part, root=root, tracked=tracked, delivery=True)
                       for part in parts)
        name = target.relative_to(root).as_posix()
        return tracked.get(name) in ('100644', '100755') and target.is_file()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return False


def rig_review_references(base, reference):
    # The loader resolves evidence from the rig root, even for nested receipts.
    location = reference.location.removesuffix('.path') + '.evidence'
    try:
        receipt = parse_finite_json((base / reference.path).read_text(encoding='utf-8'))
        for index, record in enumerate(receipt['evidence']):
            yield Reference(record['path'], f'{location}[{index}].path')
    except (OSError, ValueError, KeyError, TypeError):
        yield Reference(None, location)


def regular_evidence_file(root, name):
    relative = Path(name)
    if relative.anchor or '..' in relative.parts:
        return False
    current = root
    for part in relative.parts[:-1]:
        current = current / part
        if not stat.S_ISDIR(current.lstat().st_mode):
            return False
    path = root / relative
    return stat.S_ISREG(path.lstat().st_mode) and path.resolve() == root.resolve() / relative


def audit_file(root, name, mode='100644', tracked=None):
    """Check one tracked working-tree file without following symlinks."""
    path = root / name
    problems = []
    try:
        if mode not in ('100644', '100755') or not regular_evidence_file(root, name):
            return [f'{name}: not a regular contained file']
        value = parse_finite_json(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, RuntimeError):
        return [f'{name}: invalid or unreadable JSON']
    if contains_local_path(value):
        problems.append(f'{name}: absolute local path')
    try:
        for reference in manifest_references(path.name, value):
            if not reference_exists(path.parent, reference.path, reference.kind == 'bundle',
                                    root=root, tracked=tracked, delivery=path.name == 'delivery-manifest.json'):
                problems.append(f'{name}: missing or invalid reference at {reference.location}')
            elif reference.kind == 'rig-review':
                for evidence in rig_review_references(path.parent, reference):
                    if not reference_exists(path.parent, evidence.path, root=root, tracked=tracked):
                        problems.append(f'{name}: missing or invalid reference at {evidence.location}')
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

    def test_root_directories_in_prose(self):
        for note in ("Output directory: /tmp.", "Saved in (/" + "home)",
                     "Saved in /tmp today", "See /root, then retry", "Use [/Volumes]"):
            with self.subTest(note=note):
                self.assertTrue(contains_local_path({"note": note}))
        for note in ("See https://example.invalid/tmp.", "Reviewed by (assistant:/root)",
                     "Reviewed by assistant:/root" + "/validation.", "Use /tmp-cache or /tmp.json"):
            with self.subTest(note=note):
                self.assertFalse(contains_local_path({"note": note}))

    def test_colon_delimited_receipt_paths(self):
        reviewer = 'assistant:/root'
        for identity in (reviewer, reviewer + '/validation/sub-agent'):
            with self.subTest(identity=identity):
                self.assertFalse(contains_local_path({'reviewer': identity}))
        output = 'output:/root' + '/file'
        self.assertTrue(contains_local_path(output))
        self.assertTrue(contains_local_path(f'{reviewer}/validation {output}'))
        self.assertTrue(contains_local_path('otherassistant:/root' + '/file'))
        for path in ('/' + 'home' + '/operator/render.png', '/tmp/render.png',
                     'C:' + '/exports/render.png', 'file:///exports/render.png'):
            with self.subTest(path=path):
                self.assertTrue(contains_local_path({'note': f'Render output:{path}'}))
        for url in ('https://example.invalid/tmp/render.png', 'http://tmp/render.png'):
            with self.subTest(url=url):
                self.assertFalse(contains_local_path({'note': f'Render output:{url}'}))

    def test_recognizes_unc_and_file_urls_without_matching_web_urls(self):
        for value in ('//example.invalid/share/render.png', r'\\example.invalid\share\render.png',
                      'file://LOCALHOST/tmp/render.png', 'file:///fixtures/render.png',
                      'file://example.invalid/share/render.png'):
            with self.subTest(value=value):
                self.assertTrue(contains_local_path({'note': f'Exported to ({value})'}))
        for value in ('https://example.invalid/share/render.png',
                      'https://example.invalid//share/render.png',
                      'https://localhost/tmp/render.png', 'examples/tmp/render.png',
                      'examples//share/render.png'):
            with self.subTest(value=value):
                self.assertFalse(contains_local_path({'note': f'Exported to ({value})'}))

    def test_manifest_references_and_containment(self):
        acceptance = {'fixtures': [{'artifacts': {'viewer': 'viewer.html'},
                                    'archive': {'path': 'archive.zip'}}]}
        self.assertEqual(list(manifest_references('acceptance.json', acceptance)),
                         [Reference('viewer.html', 'fixtures[0].artifacts[0]'),
                          Reference('archive.zip', 'fixtures[0].archive.path')])
        delivery = {'project_files': [{'path': 'project.json'}],
                    'bundles': {'source': {'path': 'bundle'}}}
        self.assertEqual(list(manifest_references('delivery-manifest.json', delivery)),
                         [Reference('project.json', 'project_files[0].path'),
                          Reference('bundle', 'bundles[0].path', 'bundle')])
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

    def test_rejects_symlinked_ancestor_inside_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            target = root / 'examples' / 'original'
            (target / 'nested').mkdir(parents=True)
            (target / 'nested' / 'receipt.json').write_text('{}', encoding='utf-8')
            try:
                (root / 'examples' / 'alias').symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('Directory symlinks unavailable')
            name = 'examples/alias/nested/receipt.json'
            self.assertEqual(audit_file(root, name), [f'{name}: not a regular contained file'])

    def test_reference_diagnostic_hides_value(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'acceptance.json'
            secret = '/tmp/private-account/receipt.json'
            path.write_text(json.dumps({'performance_evidence': secret}), encoding='utf-8')
            problems = audit_file(ROOT, str(path.relative_to(ROOT)))
            self.assertTrue(any('performance_evidence' in problem for problem in problems))
            self.assertNotIn(secret, '\n'.join(problems))

    def test_rig_manifest_checks_files_loaded_from_rig_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'rig.json'
            (root / name).write_text(json.dumps({
                'kind': 'hatch-3d-rig',
                'source': {'path': 'source.glb',
                           'dependencies': [{'path': 'source.glb'}, {'path': 'texture.png'}]},
                'geometry': {'data': {'path': 'geometry.npz'}},
                'skins': [{'data': {'path': 'weights.npz'}}],
                'animations': [{'path': 'clip.json'}],
                'validation': [{'path': 'validation.json'}],
                'review': {'receipts': [{'path': 'review/receipt.json'}]},
            }), encoding='utf-8')
            files = {
                'identity.json': 'identity.json',
                'source.glb': 'source.path',
                'texture.png': 'source.dependencies[1].path',
                'geometry.npz': 'geometry.data.path',
                'weights.npz': 'skins[0].data.path',
                'clip.json': 'animations[0].path',
                'validation.json': 'validation[0].path',
                'review/receipt.json': 'review.receipts[0].path',
                'render.png': 'review.receipts[0].evidence[0].path',
            }
            (root / 'review').mkdir()
            for relative in files:
                (root / relative).touch()
            (root / 'review/receipt.json').write_text(json.dumps({
                'kind': 'hatch-3d-rig-review', 'evidence': [{'path': 'render.png'}],
            }), encoding='utf-8')
            tracked = dict.fromkeys(files, '100644')
            self.assertEqual(audit_file(root, name, tracked=tracked), [])
            for relative, location in files.items():
                with self.subTest(relative=relative):
                    path = root / relative
                    content = path.read_bytes()
                    path.unlink()
                    try:
                        self.assertIn(f'{name}: missing or invalid reference at {location}',
                                      audit_file(root, name, tracked=tracked))
                    finally:
                        path.write_bytes(content)

    def test_delivery_rejects_paths_that_only_exist_after_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'delivery-manifest.json'
            (root / 'project.json').touch()
            (root / 'public').mkdir()
            (root / 'public/render.png').touch()
            tracked = dict.fromkeys(('project.json', 'public/render.png'), '100644')
            for section in ('project_files', 'supporting_files', 'public_files'):
                for relative in ('missing-dir/../project.json', './project.json', 'public//render.png'):
                    with self.subTest(section=section, relative=relative):
                        (root / name).write_text(json.dumps({
                            section: [{'path': relative}, {'path': 'project.json'}],
                        }), encoding='utf-8')
                        self.assertEqual(audit_file(root, name, tracked=tracked),
                                         [f'{name}: missing or invalid reference at {section}[0].path'])

    def test_invalid_reference_paths_do_not_stop_later_findings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'acceptance.json'
            (root / name).write_text(json.dumps({
                'performance_evidence': 'render\0.png',
                'fixtures': [{'artifacts': {'unresolvable': 'blocked.json', 'missing': 'missing.json'}}],
            }), encoding='utf-8')
            resolve = type(root).resolve

            def resolve_path(path, *args, **kwargs):
                if path == root / 'blocked.json':
                    raise OSError('synthetic resolution failure')
                return resolve(path, *args, **kwargs)

            with patch.object(type(root), 'resolve', resolve_path):
                self.assertEqual(audit_file(root, name, tracked={}), [
                    f'{name}: missing or invalid reference at performance_evidence',
                    f'{name}: missing or invalid reference at fixtures[0].artifacts[0]',
                    f'{name}: missing or invalid reference at fixtures[0].artifacts[1]',
                ])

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
