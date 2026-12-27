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
from asset_library_contracts import portable_path as asset_path
from camera3d_contracts import portable_path as camera3d_path
from portable_paths import existing_relative
from production_delivery import BUNDLES
from production_sources import _path as delivery_path

# The documented assistant:/root reviewer and its sub-agents are IDs.
REVIEWER = re.compile(r'(?<![\w.-])assistant:/root', re.IGNORECASE)
WEB_URL = re.compile(r"""\bhttps?://[^\s<>"'`]+""", re.IGNORECASE)
# Repository-approved redacted path placeholders act as relative bases.
PLACEHOLDER = re.compile(
    r'(?<![\w.-])(?:(?:(?<![/\\])/)?<local-cache-folder>'
    r'|<local-work-dir>|<cache-dir>|<media-workdir>|<media-tool-dir>)(?=[/\\])',
    re.IGNORECASE,
)

# Match paths in prose as well as standalone values, without matching URL paths.
LOCAL_PATH = re.compile(
    r'(?<![\w./\\-])(?:'
    r'/(?:root|home|Users|tmp|var|opt|mnt|private|Volumes|etc|usr|workspace)'
    # Allow prose delimiters without treating a filename extension as a full stop.
    r"(?=$|[/\s,;:!?)}\]>\"'`’”…–—]|\.(?!\w))"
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
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            if '/' not in current and '\\' not in current:
                continue
            if '://' in current:
                current = WEB_URL.sub(' ', current)
            if ':/' in current:
                current = REVIEWER.sub('reviewer', current)
            if '<' in current:
                current = PLACEHOLDER.sub('placeholder', current)
            if LOCAL_PATH.search(current):
                return True
        elif isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return False


def field(record, *keys):
    for key in keys:
        if not isinstance(record, dict):
            return None
        record = record.get(key)
    return record


def path_records(records, location, *keys, kind='file'):
    """Keep a bad entry local so subsequent inventory entries are still checked."""
    if not isinstance(records, list):
        yield Reference(None, location)
        return
    for index, record in enumerate(records):
        yield Reference(field(record, *keys), f'{location}[{index}].{".".join(keys)}', kind)


def bundle_parts(index):
    """Only parts are retained files. Original file paths are logical names."""
    files, parts = field(index, 'files'), field(index, 'parts')
    if not isinstance(files, list) or not files or not isinstance(parts, list):
        raise ValueError('invalid source inventory')
    paths = [field(part, 'path') for part in parts]
    if any(not isinstance(path, str) or not path.startswith('parts/') for path in paths):
        raise ValueError('invalid source part')
    referenced = set()
    for record in files:
        items = field(record, 'parts')
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ValueError('invalid part references')
        referenced.update(items)
    if len(paths) != len(referenced) or set(paths) != referenced:
        raise ValueError('inconsistent part inventory')
    return paths


def evidence_paths(item):
    # Use numeric positions even for mapping keys, which may contain private text.
    stack = [(item, 'traceability')]
    while stack:
        item, location = stack.pop()
        if isinstance(item, dict):
            if 'artifact_id' in item and 'path' in item:
                yield Reference(item['path'], location + '.path')
            item, location = list(item.values()), location + '.value'
        if isinstance(item, list):
            for index in reversed(range(len(item))):
                stack.append((item[index], f'{location}[{index}]'))


def asset_record_mismatch(record, location, inventory):
    path = field(record, 'path')
    if not isinstance(path, str) or inventory.get(path) != record:
        yield Reference(None, location, 'asset')


def asset_record_list_mismatches(records, location, inventory, *, required=False):
    if not isinstance(records, list) or (required and not records):
        yield Reference(None, location, 'asset')
        return
    for index, record in enumerate(records):
        yield from asset_record_mismatch(record, f'{location}[{index}].path', inventory)


def asset_library_references(value):
    files = value.get('files')
    inventory = {}
    if not isinstance(files, list) or not files:
        yield Reference(None, 'files', 'asset')
    else:
        seen = set()
        for index, record in enumerate(files):
            path = field(record, 'path')
            if isinstance(path, str):
                folded = path.casefold()
                if folded in seen:
                    yield Reference(None, f'files[{index}].path', 'asset')
                    continue
                seen.add(folded)
                inventory[path] = record
            yield Reference(path, f'files[{index}].path', 'asset')

    provenance = value.get('provenance')
    if not isinstance(provenance, dict):
        yield Reference(None, 'provenance', 'asset')
    else:
        yield from asset_record_list_mismatches(
            provenance.get('sources'), 'provenance.sources', inventory, required=True)
        yield from asset_record_list_mismatches(
            provenance.get('license_evidence'), 'provenance.license_evidence', inventory, required=True)
        yield from asset_record_list_mismatches(
            provenance.get('permissions'), 'provenance.permissions', inventory)
        provider = provenance.get('provider')
        if not isinstance(provider, list):
            yield Reference(None, 'provenance.provider', 'asset')
        else:
            for index, item in enumerate(provider):
                yield from asset_record_mismatch(
                    field(item, 'receipt'), f'provenance.provider[{index}].receipt.path', inventory)
        if 'source_records' in provenance:
            records = provenance['source_records']
            if not isinstance(records, list):
                yield Reference(None, 'provenance.source_records', 'asset')
            else:
                for index, item in enumerate(records):
                    yield from asset_record_mismatch(
                        field(item, 'file'), f'provenance.source_records[{index}].file.path', inventory)
        if 'conversions' in provenance:
            conversions = provenance['conversions']
            if not isinstance(conversions, list):
                yield Reference(None, 'provenance.conversions', 'asset')
            else:
                for index, item in enumerate(conversions):
                    if not isinstance(item, dict):
                        yield Reference(None, f'provenance.conversions[{index}]', 'asset')
                        continue
                    for section in ('inputs', 'outputs'):
                        yield from asset_record_list_mismatches(
                            item.get(section), f'provenance.conversions[{index}].{section}',
                            inventory, required=True)
        if 'edit_history' in provenance:
            edits = provenance['edit_history']
            if not isinstance(edits, list):
                yield Reference(None, 'provenance.edit_history', 'asset')
            else:
                for index, item in enumerate(edits):
                    if not isinstance(item, dict):
                        yield Reference(None, f'provenance.edit_history[{index}]', 'asset')
                        continue
                    yield from asset_record_list_mismatches(
                        item.get('evidence'), f'provenance.edit_history[{index}].evidence', inventory)

    previews = value.get('previews')
    if not isinstance(previews, list):
        yield Reference(None, 'previews', 'asset')
    else:
        for index, preview in enumerate(previews):
            if not isinstance(preview, dict):
                yield Reference(None, f'previews[{index}]', 'asset')
                continue
            for key in ('file', 'settings_file', 'camera_file', 'lighting_file'):
                yield from asset_record_mismatch(
                    preview.get(key), f'previews[{index}].{key}.path', inventory)

    published = field(value, 'publication', 'inventory')
    if not isinstance(published, list) or not published:
        yield Reference(None, 'publication.inventory', 'asset')
    else:
        seen_published = set()
        for index, path in enumerate(published):
            if not isinstance(path, str) or path not in inventory or path in seen_published:
                yield Reference(None, f'publication.inventory[{index}]', 'asset')
            else:
                seen_published.add(path)
        if seen_published != set(inventory):
            yield Reference(None, 'publication.inventory', 'asset')


def manifest_references(name, value):
    """Yield fields whose formats explicitly describe retained files or bundles."""
    if not isinstance(value, dict):
        if name in ('manifest.json', 'rig.json', 'delivery-manifest.json', 'acceptance.json',
                    'sources-index.json', 'registry.json'):
            yield Reference(None, 'manifest')
        return
    kind = value.get('kind')
    if kind == 'asset-library-version':
        yield from asset_library_references(value)
    elif name == 'manifest.json' and value.get('package') == 'three':
        yield from path_records(value.get('files') or None, 'files', 'path')
    elif kind == 'camera3d-registry' and (
        'resources' in value or 'schema_version' in value or not ('ok' in value and 'validation' in value)
    ):
        yield from path_records(value.get('resources') or None, 'resources', 'path', kind='camera3d')
    elif kind == 'hatch-3d-physics-cache':
        yield from path_records(value.get('files'), 'files', 'path')
    elif kind == 'hatch-asset-library-baseline-evidence':
        yield from path_records(field(value, 'preservation', 'files'), 'preservation.files',
                                'retained_relative_path')
    elif name == 'historical-index.json':
        prefix, files = value.get('archive_prefix'), value.get('files')
        if not isinstance(prefix, str) or not prefix.endswith('/') or not isinstance(files, dict):
            yield Reference(None, 'archive_prefix')
            return
        for index, path in enumerate(files):
            yield Reference(prefix + path, f'files[{index}]', 'repository')
    elif kind in ('public-production-render-evidence', 'model3d-asset'):
        yield from path_records(value.get('files'), 'files', 'path', kind='repository')
        if kind == 'model3d-asset':
            yield from path_records(value.get('sources'), 'sources', 'file', 'path', kind='repository')
            yield Reference(field(value, 'geometry', 'path'), 'geometry.path', 'repository')
            yield from path_records(value.get('mesh_details', []), 'mesh_details',
                                    'geometry', 'path', kind='repository')
    elif kind == 'hatch-3d-rig':
        yield Reference('identity.json', 'identity.json')
        yield Reference(field(value, 'source', 'path'), 'source.path')
        yield from path_records(field(value, 'source', 'dependencies'), 'source.dependencies', 'path')
        yield Reference(field(value, 'geometry', 'data', 'path'), 'geometry.data.path')
        yield from path_records(value.get('skins'), 'skins', 'data', 'path')
        for section in ('animations', 'validation'):
            yield from path_records(value.get(section), section, 'path')
        yield from path_records(field(value, 'review', 'receipts'), 'review.receipts', 'path',
                                kind='rig-review')
    elif name == 'sources-index.json':
        try:
            for index, path in enumerate(bundle_parts(value)):
                yield Reference(path, f'parts[{index}].path')
        except ValueError:
            yield Reference(None, 'parts')
    elif name == 'delivery-manifest.json':
        for section in ('project_files', 'supporting_files', 'public_files'):
            yield from path_records(value.get(section, []), section, 'path')
        bundles = value.get('bundles', {})
        if not isinstance(bundles, dict):
            yield Reference(None, 'bundles')
            return
        for index, (role, record) in enumerate(bundles.items()):
            path = field(record, 'path')
            if kind == 'hatch-public-production-delivery' and path != BUNDLES.get(role):
                path = None
            yield Reference(path, f'bundles[{index}].path', 'bundle')
        # History is a logical file inside the reviews transport bundle.
    elif name == 'acceptance.json':
        # Scene render paths in the production fixture receipt refer to its
        # original generated output, which was not retained in the repository.
        if 'performance_evidence' in value:
            yield Reference(value['performance_evidence'], 'performance_evidence')
        fixtures = value.get('fixtures', [])
        if not isinstance(fixtures, list):
            yield Reference(None, 'fixtures')
            fixtures = []
        for index, fixture in enumerate(fixtures):
            if not isinstance(fixture, dict):
                yield Reference(None, f'fixtures[{index}]')
                continue
            artifacts = fixture.get('artifacts', {})
            if not isinstance(artifacts, dict):
                yield Reference(None, f'fixtures[{index}].artifacts')
            else:
                for artifact_index, path in enumerate(artifacts.values()):
                    yield Reference(path, f'fixtures[{index}].artifacts[{artifact_index}]')
            if 'archive' in fixture:
                yield Reference(field(fixture, 'archive', 'path'), f'fixtures[{index}].archive.path')
        yield from evidence_paths(value.get('traceability', []))


def tracked_files(root):
    entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=root)
    result = {}
    for entry in entries.split(b'\0'):
        if entry:
            metadata, name = entry.split(b'\t', 1)
            mode, _, stage = metadata.split()
            result[os.fsdecode(name)] = mode.decode('ascii') if stage == b'0' else 'unmerged'
    return result


def regular_evidence_file(root, name):
    relative = Path(name)
    if relative.anchor or '..' in relative.parts or not relative.parts:
        return False
    current = root
    for index, part in enumerate(relative.parts):
        current = current / part
        info = current.lstat()
        # Windows junctions may have directory mode even though they redirect reads.
        if getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return False
        expected = stat.S_ISREG if index == len(relative.parts) - 1 else stat.S_ISDIR
        if not expected(info.st_mode):
            return False
    return current.resolve() == root.resolve() / relative


def reference_exists(base, path, directory=False, *, root=ROOT, tracked=None, delivery=False):
    if not isinstance(path, str):
        return False
    try:
        # Check the original spelling and every component before any resolution,
        # including the manifest's parent and the bundle's index.
        target = base / existing_relative(path)
        file = target / 'sources-index.json' if directory else target
        name = file.relative_to(root).as_posix()
        if tracked is None:
            tracked = tracked_files(root)
        if tracked.get(name) not in ('100644', '100755') or not regular_evidence_file(root, name):
            return False
        if delivery or directory:
            delivery_path(base, path)
        if not directory:
            return True
        index = parse_finite_json(file.read_text(encoding='utf-8'))
        return all(reference_exists(target, part, root=root, tracked=tracked, delivery=True)
                   for part in bundle_parts(index))
    except (OSError, ValueError, RuntimeError):
        return False


def rig_review_references(base, reference):
    # The loader resolves evidence from the rig root, even for nested receipts.
    location = reference.location.removesuffix('.path') + '.evidence'
    try:
        receipt = parse_finite_json((base / reference.path).read_text(encoding='utf-8'))
    except (OSError, ValueError, RuntimeError):
        yield Reference(None, location)
        return
    yield from path_records(field(receipt, 'evidence'), location, 'path')


def audit_file(root, name, mode='100644', tracked=None):
    """Check one tracked working-tree file without following symlinks."""
    path = root / name
    label = name if name.isprintable() and not contains_local_path(name) else 'evidence file'
    problems = []
    try:
        if mode == 'unmerged':
            return [f'{label}: unmerged index entry']
        if mode not in ('100644', '100755') or not regular_evidence_file(root, name):
            return [f'{label}: not a regular contained file']
        value = parse_finite_json(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, RuntimeError):
        return [f'{label}: invalid or unreadable JSON']
    if contains_local_path(value):
        problems.append(f'{label}: absolute local path')
    manifest_root = path.parent
    # save_rig stores the previous root manifest unchanged in rig/revisions.
    if field(value, 'kind') == 'hatch-3d-rig' and manifest_root.parts[-2:] == ('rig', 'revisions'):
        manifest_root = manifest_root.parent.parent
    for reference in manifest_references(path.name, value):
        base = root if reference.kind == 'repository' else manifest_root
        relative = reference.path
        if reference.kind == 'asset' and isinstance(relative, str):
            try:
                relative = asset_path(relative)
            except ValueError:
                relative = None
        elif reference.kind == 'camera3d' and isinstance(relative, str):
            try:
                relative = str(camera3d_path(relative))
            except ValueError:
                relative = None
        if not reference_exists(base, relative, reference.kind == 'bundle', root=root, tracked=tracked,
                                delivery=path.name in ('delivery-manifest.json', 'sources-index.json')):
            problems.append(f'{label}: missing or invalid reference at {reference.location}')
        elif reference.kind == 'rig-review':
            for evidence in rig_review_references(base, reference):
                if not reference_exists(base, evidence.path, root=root, tracked=tracked):
                    problems.append(f'{label}: missing or invalid reference at {evidence.location}')
    return problems


if os.environ.get('AUDIT_RETAINED_JSON') == '1':
    class RepositoryEvidenceIntegrity(unittest.TestCase):
        def test_tracked_evidence(self):
            tracked = tracked_files(ROOT)
            paths = sorted(name for name in tracked if name.startswith(('examples/', 'tests/results/'))
                           and name.lower().endswith('.json'))
            self.assertTrue(paths, 'no tracked JSON evidence found')
            problems = []
            for name in paths:
                problems.extend(audit_file(ROOT, name, tracked[name], tracked))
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
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / 'CONTRIBUTING.md').touch()
            tracked = {'CONTRIBUTING.md': '100644'}
            self.assertTrue(reference_exists(root, 'CONTRIBUTING.md', root=root, tracked=tracked))
            self.assertFalse(reference_exists(root, 'missing-evidence.json', root=root, tracked=tracked))
            self.assertFalse(reference_exists(root, '../outside', root=root, tracked=tracked))
            self.assertFalse(reference_exists(root, 'C:' + '\\' + 'outside', root=root, tracked=tracked))

    def test_duplicate_keys_are_rejected_before_path_scan(self):
        with self.assertRaises(ValueError):
            parse_finite_json('{"note":"/tmp/private", "note":"safe"}')

    @staticmethod
    def _minimal_asset_manifest(path):
        record = {'path': path}
        return {
            'kind': 'asset-library-version',
            'files': [record],
            'provenance': {'sources': [dict(record)], 'license_evidence': [dict(record)],
                           'permissions': [], 'provider': []},
            'previews': [],
            'publication': {'inventory': [path]},
        }

    def test_inventory_formats_report_missing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for label, payload in (
                ('asset-library-version', self._minimal_asset_manifest('missing.obj')),
                ('three', {'package': 'three', 'files': [{'path': 'missing.obj'}]}),
            ):
                with self.subTest(format=label):
                    (root / 'manifest.json').write_text(json.dumps(payload), encoding='utf-8')
                    self.assertEqual(audit_file(root, 'manifest.json', tracked={}),
                                     ['manifest.json: missing or invalid reference at files[0].path'])

    def test_symlink_and_non_regular_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / 'receipt.json').write_text('{}', encoding='utf-8')
            self.assertIn('not a regular', audit_file(root, 'receipt.json', '120000', tracked={})[0])
            (root / 'receipt.json').unlink()
            try:
                (root / 'receipt.json').symlink_to(root / 'missing')
            except (OSError, NotImplementedError):
                return  # Windows may not grant symlink creation privileges.
            self.assertIn('not a regular', audit_file(root, 'receipt.json', tracked={})[0])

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
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            secret = '/tmp/private-account/receipt.json'
            (root / 'acceptance.json').write_text(json.dumps({'performance_evidence': secret}), encoding='utf-8')
            problems = audit_file(root, 'acceptance.json', tracked={})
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
            snapshot = 'rig/revisions/old.json'
            (root / snapshot).parent.mkdir(parents=True)
            (root / snapshot).write_bytes((root / name).read_bytes())
            self.assertEqual(audit_file(root, snapshot, tracked=tracked), [])
            for relative, location in files.items():
                with self.subTest(relative=relative):
                    path = root / relative
                    content = path.read_bytes()
                    path.unlink()
                    try:
                        self.assertIn(f'{name}: missing or invalid reference at {location}',
                                      audit_file(root, name, tracked=tracked))
                        self.assertIn(f'{snapshot}: missing or invalid reference at {location}',
                                      audit_file(root, snapshot, tracked=tracked))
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
            (root / 'blocked.json').touch()
            resolve = type(root).resolve

            def resolve_path(path, *args, **kwargs):
                if path == root / 'blocked.json':
                    raise OSError('synthetic resolution failure')
                return resolve(path, *args, **kwargs)

            with patch.object(type(root), 'resolve', resolve_path):
                self.assertEqual(audit_file(root, name, tracked={'blocked.json': '100644'}), [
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
                self._minimal_asset_manifest('mesh.obj')), encoding='utf-8')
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

    def test_url_paths_and_prose_boundaries(self):
        for text in ('See https://[2001:db8::1]/tmp/render.png', 'http://example.invalid/?next=/tmp',
                     'https://example.invalid/download:/tmp/a', 'assistant:/root' + '/agent'):
            with self.subTest(text=text):
                self.assertFalse(contains_local_path(text))
        for text in ('See https://example.invalid and /tmp…', 'output:/tmp—retry',
                     'https://example.invalid (/tmp)', 'non-assistant:/root' + '/render'):
            with self.subTest(text=text):
                self.assertTrue(contains_local_path(text))

    def test_retained_inventories_use_their_declared_base(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            base = root / 'examples'
            base.mkdir()
            local = {'path': 'payload.bin'}
            repo = {'path': 'examples/payload.bin'}
            cases = [
                ('cache.json', {'kind': 'hatch-3d-physics-cache', 'files': [local]}),
                ('evidence-index.json', {'kind': 'hatch-asset-library-baseline-evidence',
                                         'preservation': {'files': [{'retained_relative_path': 'payload.bin'}]}}),
                ('historical-index.json', {'archive_prefix': 'examples/', 'files': {'payload.bin': {}}}),
                ('provenance.json', {'kind': 'public-production-render-evidence', 'files': [repo]}),
                ('model.json', {'kind': 'model3d-asset', 'sources': [{'file': repo}],
                                'files': [repo], 'geometry': repo}),
                ('sources-index.json', {'kind': 'hatch-production-sources',
                                        'files': [{'parts': ['parts/payload.bin']}],
                                        'parts': [{'path': 'parts/payload.bin'}]}),
            ]
            (base / 'parts').mkdir()
            for name, value in cases:
                with self.subTest(name=name):
                    (base / name).write_text(json.dumps(value), encoding='utf-8')
                    path = 'examples/' + ('parts/' if name == 'sources-index.json' else '') + 'payload.bin'
                    tracked = {path: '100644'}
                    self.assertTrue(audit_file(root, 'examples/' + name, tracked=tracked))
                    (root / path).touch()
                    self.assertTrue(audit_file(root, 'examples/' + name, tracked={}))
                    self.assertEqual(audit_file(root, 'examples/' + name, tracked=tracked), [])
                    (root / path).unlink()

    def test_malformed_records_do_not_hide_later_references(self):
        cases = [
            ('manifest.json', {'package': 'three', 'files': [{}, {'path': 'missing'}]},
             ['files[0].path', 'files[1].path']),
            ('delivery-manifest.json', {'project_files': [None], 'bundles': {'x': {'path': 'missing'}}},
             ['project_files[0].path', 'bundles[0].path']),
            ('acceptance.json', {'fixtures': [{'archive': {}}, {'artifacts': {'item': 'missing'}}]},
             ['fixtures[0].archive.path', 'fixtures[1].artifacts[0]']),
            ('rig.json', {'kind': 'hatch-3d-rig', 'geometry': {'data': {'path': 'missing'}}},
             ['source.path', 'geometry.data.path']),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name, data, fields in cases:
                with self.subTest(name=name):
                    (root / name).write_text(json.dumps(data), encoding='utf-8')
                    problems = audit_file(root, name, tracked={})
                    for field in fields:
                        self.assertIn(f'{name}: missing or invalid reference at {field}', problems)

    def test_rig_review_invalid_json_or_records_are_local_findings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'review.json'
            ref = Reference(path.name, 'review.receipts[0].path', 'rig-review')
            for text in ('[' * 2000 + ']' * 2000, '{"evidence":{}}', '{"evidence":[{},{"path":"next"}]}'):
                with self.subTest(start=text[:20]):
                    path.write_text(text, encoding='utf-8')
                    findings = list(rig_review_references(root, ref))
                    self.assertIsNone(findings[0].path)
                    if 'next' in text:
                        self.assertEqual(findings[1].path, 'next')

    def test_references_do_not_resolve_through_directory_links(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / 'real').mkdir()
            (root / 'real/item').touch()
            try:
                (root / 'alias').symlink_to(root / 'real', target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('Directory symlinks unavailable')
            tracked = dict.fromkeys(('real/item', 'alias/item'), '100644')
            for delivery in (False, True):
                with self.subTest(delivery=delivery):
                    self.assertFalse(reference_exists(root / 'alias', 'item', root=root,
                                                      tracked=tracked, delivery=delivery))

    def test_bundle_requires_an_exact_part_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            bundle = root / 'bundle'
            (bundle / 'parts').mkdir(parents=True)
            (bundle / 'parts/one.bin').touch()
            tracked = dict.fromkeys(('bundle/sources-index.json', 'bundle/parts/one.bin'), '100644')
            for files, parts in (([], []), ([{'parts': {}}], []), ([{'parts': []}], ['parts/one.bin']),
                                 ([{'parts': ['sources-index.json']}], ['sources-index.json']),
                                 ([{'parts': ['parts/one.bin']}], ['parts/one.bin'] * 2)):
                with self.subTest(files=files, parts=parts):
                    (bundle / 'sources-index.json').write_text(json.dumps({
                        'files': files, 'parts': [{'path': part} for part in parts],
                    }), encoding='utf-8')
                    self.assertFalse(reference_exists(root, 'bundle', True, root=root, tracked=tracked))

    def test_asset_library_path_policy_applies_to_tracked_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / 'bad name.obj').touch()
            (root / 'manifest.json').write_text(json.dumps(
                self._minimal_asset_manifest('bad name.obj')), encoding='utf-8')
            self.assertEqual(audit_file(root, 'manifest.json', tracked={'bad name.obj': '100644'}),
                             ['manifest.json: missing or invalid reference at files[0].path'])

    def test_delivery_cannot_substitute_another_tracked_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'delivery-manifest.json'
            (root / name).write_text(json.dumps({
                'kind': 'hatch-public-production-delivery',
                'bundles': {'reviews': {'path': 'audio-source-bundle'}},
            }), encoding='utf-8')
            index = 'audio-source-bundle/sources-index.json'
            (root / index).parent.mkdir()
            (root / index).write_text('{"files":[{"parts":[]}],"parts":[]}', encoding='utf-8')
            self.assertIn(f'{name}: missing or invalid reference at bundles[0].path',
                          audit_file(root, name, tracked={index: '100644'}))

    def test_diagnostics_hide_untrusted_names_and_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'examples/bad@/tmp/private/acceptance.json'
            (root / name).parent.mkdir(parents=True)
            (root / name).write_text(json.dumps({
                'traceability': {'/tmp/private': {'artifact_id': 1, 'path': '/tmp/private'}},
            }), encoding='utf-8')
            problems = audit_file(root, name, tracked={})
            self.assertNotIn('/tmp/private', '\n'.join(problems))
            self.assertIn('traceability.value[0].path', problems[-1])

    def test_unmerged_evidence_cannot_pass_as_a_regular_index_entry(self):
        entries = b'100644 abc 2\texamples/a.json\x00100644 def 3\texamples/a.json\x00'
        with patch.object(subprocess, 'check_output', return_value=entries):
            tracked = tracked_files(ROOT)
        name = 'examples/a.json'
        self.assertEqual(audit_file(ROOT, name, tracked[name], tracked),
                         [f'{name}: unmerged index entry'])

    def test_scan_is_opt_in(self):
        env = dict(os.environ)
        env.pop('AUDIT_RETAINED_JSON', None)
        result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', '.',
                                 '-p', 'test_repo_evidence_integrity.py', '-k',
                                 'test_tracked_evidence'],
                                cwd=ROOT / 'tests', env=env, capture_output=True, text=True)
        self.assertIn(result.returncode, (0, 5), result.stderr)
        self.assertIn('Ran 0 tests', result.stderr)

    def test_asset_library_checks_provenance_previews_and_publication_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            base = root / 'examples' / 'asset-library-foundation'
            for relative in ('mesh/triangle.obj', 'source/license.txt', 'source/perm.txt',
                             'source/receipt.json', 'source/raw.obj', 'source/converted.obj',
                             'source/edit.json', 'previews/thumb.png', 'previews/settings.json',
                             'previews/camera.json', 'previews/lighting.json', 'README.md'):
                target = base / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            records = {
                relative: {'path': relative, 'role': 'payload', 'sha256': '0' * 64, 'bytes': 1}
                for relative in ('mesh/triangle.obj', 'source/license.txt', 'source/perm.txt',
                                 'source/receipt.json', 'source/raw.obj', 'source/converted.obj',
                                 'source/edit.json', 'previews/thumb.png', 'previews/settings.json',
                                 'previews/camera.json', 'previews/lighting.json')
            }
            tracked = {f'examples/asset-library-foundation/{path}': '100644'
                       for path in (*records, 'README.md')}
            name = 'examples/asset-library-foundation/manifest.json'

            def make_manifest():
                return {
                    'kind': 'asset-library-version',
                    'files': [dict(record) for record in records.values()],
                    'provenance': {
                        'sources': [dict(records['mesh/triangle.obj'])],
                        'license_evidence': [dict(records['source/license.txt'])],
                        'permissions': [dict(records['source/perm.txt'])],
                        'provider': [{'name': 'gen', 'receipt': dict(records['source/receipt.json'])}],
                        'source_records': [{'file': dict(records['source/raw.obj'])}],
                        'conversions': [{
                            'inputs': [dict(records['source/raw.obj'])],
                            'outputs': [dict(records['source/converted.obj'])],
                        }],
                        'edit_history': [{'evidence': [dict(records['source/edit.json'])]}],
                    },
                    'previews': [{
                        'file': dict(records['previews/thumb.png']),
                        'settings_file': dict(records['previews/settings.json']),
                        'camera_file': dict(records['previews/camera.json']),
                        'lighting_file': dict(records['previews/lighting.json']),
                    }],
                    'publication': {'inventory': list(records)},
                }

            (root / name).write_text(json.dumps(make_manifest()), encoding='utf-8')
            self.assertEqual(audit_file(root, name, tracked=tracked), [])

            def mutate_and_audit(mutate):
                manifest = make_manifest()
                mutate(manifest)
                (root / name).write_text(json.dumps(manifest), encoding='utf-8')
                return audit_file(root, name, tracked=tracked)

            cases = [
                ('missing license path',
                 lambda m: m['provenance']['license_evidence'][0].update(path='source/missing.txt'),
                 'provenance.license_evidence[0].path'),
                ('uninventoried tracked license path',
                 lambda m: m['provenance']['license_evidence'][0].update(path='README.md'),
                 'provenance.license_evidence[0].path'),
                ('mismatched license record',
                 lambda m: m['provenance']['license_evidence'][0].update(path='mesh/triangle.obj', role='license'),
                 'provenance.license_evidence[0].path'),
                ('missing source path',
                 lambda m: m['provenance']['sources'][0].update(path='mesh/missing.obj'),
                 'provenance.sources[0].path'),
                ('missing permission path',
                 lambda m: m['provenance']['permissions'][0].update(path='source/missing-perm.txt'),
                 'provenance.permissions[0].path'),
                ('missing provider receipt',
                 lambda m: m['provenance']['provider'][0]['receipt'].update(path='source/missing-receipt.json'),
                 'provenance.provider[0].receipt.path'),
                ('missing source record file',
                 lambda m: m['provenance']['source_records'][0]['file'].update(path='source/missing-raw.obj'),
                 'provenance.source_records[0].file.path'),
                ('missing conversion output',
                 lambda m: m['provenance']['conversions'][0]['outputs'][0].update(path='source/missing-out.obj'),
                 'provenance.conversions[0].outputs[0].path'),
                ('missing edit evidence',
                 lambda m: m['provenance']['edit_history'][0]['evidence'][0].update(path='source/missing-edit.json'),
                 'provenance.edit_history[0].evidence[0].path'),
                ('missing preview camera file',
                 lambda m: m['previews'][0]['camera_file'].update(path='previews/missing-camera.json'),
                 'previews[0].camera_file.path'),
                ('omitted publication inventory path',
                 lambda m: m['publication']['inventory'].remove('source/license.txt'),
                 'publication.inventory'),
                ('extra publication inventory path',
                 lambda m: m['publication']['inventory'].append('README.md'),
                 f'publication.inventory[{len(records)}]'),
                ('duplicate publication inventory path',
                 lambda m: m['publication']['inventory'].append('source/license.txt'),
                 f'publication.inventory[{len(records)}]'),
            ]
            for label, mutate, location in cases:
                with self.subTest(case=label):
                    self.assertEqual(mutate_and_audit(mutate),
                                     [f'{name}: missing or invalid reference at {location}'])

    def test_camera3d_registry_requires_tracked_resources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            base = root / 'examples' / 'camera3d'
            base.mkdir(parents=True)
            files = ('optics.json', 'render.json', 'main-camera.json')
            for filename in files:
                (base / filename).write_text('{}', encoding='utf-8')
            name = 'examples/camera3d/registry.json'
            registry = {
                'schema_version': 1,
                'kind': 'camera3d-registry',
                'resources': [{'path': filename} for filename in files],
            }
            (root / name).write_text(json.dumps(registry), encoding='utf-8')
            tracked = {f'examples/camera3d/{filename}': '100644' for filename in files}
            self.assertEqual(audit_file(root, name, tracked=tracked), [])

            dropped = dict(tracked)
            dropped.pop('examples/camera3d/render.json')
            self.assertEqual(audit_file(root, name, tracked=dropped),
                             [f'{name}: missing or invalid reference at resources[1].path'])

            (base / 'render.json').unlink()
            self.assertEqual(audit_file(root, name, tracked=tracked),
                             [f'{name}: missing or invalid reference at resources[1].path'])
            (base / 'render.json').write_text('{}', encoding='utf-8')

            registry['resources'][1]['path'] = './render.json'
            (root / name).write_text(json.dumps(registry), encoding='utf-8')
            self.assertEqual(audit_file(root, name, tracked=tracked),
                             [f'{name}: missing or invalid reference at resources[1].path'])

            report_name = 'tests/results/camera3d-contracts/registry-example.json'
            (root / report_name).parent.mkdir(parents=True)
            (root / report_name).write_text(json.dumps({
                'ok': True, 'kind': 'camera3d-registry', 'validation': 'registry-byte-closure',
            }), encoding='utf-8')
            self.assertEqual(audit_file(root, report_name, tracked={}), [])

    def test_default_behavior_tests_do_not_query_checkout_git_index(self):
        error = subprocess.CalledProcessError(128, ['git', 'ls-files'])
        with patch.object(sys.modules[__name__], 'tracked_files', side_effect=error):
            self.test_manifest_references_and_containment()
            self.test_inventory_formats_report_missing_files()
            self.test_symlink_and_non_regular_files_are_rejected()
            self.test_reference_diagnostic_hides_value()

    def test_approved_placeholders_are_relative_bases(self):
        for note in (
            '<local-work-dir>/tmp/render.png',
            '<local-work-dir>/' + 'home' + '/operator/render.png',
            '<local-work-dir>\\' + 'tmp\\render.png',
            '<cache-dir>/tmp/work',
            '/<local-cache-folder>/tmp/cache',
            '<media-workdir>/tmp/frame.png',
            '<media-tool-dir>/usr/bin/ffmpeg',
            'TMPDIR=<cache-dir>/tmp/work',
        ):
            with self.subTest(allowed=note):
                self.assertFalse(contains_local_path({'note': note}))
        for note in (
            '<local-work-dir>/tmp/render.png copied from /tmp/real.png',
            '<local-work-dir>/tmp/render.png and C:' + '\\' + 'exports\\real.png',
            '<local-work-dir> /tmp/render.png',
            '<other>/tmp/render.png',
            'bad<local-work-dir>/tmp/render.png',
            '/tmp/<local-work-dir>/render.png',
        ):
            with self.subTest(rejected=note):
                self.assertTrue(contains_local_path({'note': note}))
