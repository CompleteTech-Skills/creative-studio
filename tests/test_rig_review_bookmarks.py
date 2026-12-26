"""Review bookmark and annotation records, and the viewer code that reads and writes them."""
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
from review_bookmarks import (KINDS, MAX_ANNOTATIONS, MAX_BOOKMARKS, MODES, PROJECTIONS, SEVERITIES, read_contract,
                              schemas, validate_contract)
from rig_errors import RigError

# The guide's examples are the fixtures, so they cannot drift from the contract.
GUIDE = (ROOT / 'references/review-bookmarks.md').read_text(encoding='utf-8')
BOOKMARKS, ANNOTATIONS = map(json.loads, re.findall(r'```json\n(.*?)```', GUIDE, re.S))
VIEWER = ROOT / 'assets/rig-viewer'


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(key) if key.isdigit() else key for key in path.split('/')]
    target = value
    for key in parents:
        target = target[key]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def leaves(value, path=''):
    """Yield the path of every field, however deeply nested."""
    for key, child in value.items() if isinstance(value, dict) else enumerate(value):
        if isinstance(value, dict):
            yield f'{path}{key}'
        if isinstance(child, (dict, list)):
            yield from leaves(child, f'{path}{key}/')


def bookmark(label, **changes):
    return dict(BOOKMARKS['bookmarks'][0], label=label, **changes)


def extension(path):
    return dict(namespace='studio.notes', payload=dict(path=path, sha256='a' * 64, bytes=1))


# Path, new value, expected code. The viewer must reject each of these as well.
BAD_BOOKMARKS = [
    *(('schema_version', value, 'REVIEW_SCHEMA') for value in (0, 2, '1', True, None)),
    *((path, value, 'REVIEW_SCHEMA') for path, value in (
        ('id', '../x'), ('id', 'x\n'), ('version', '1.0'), ('version', '01.0.0'),
        ('subject', {}), ('subject/sha256', 'A' * 64), ('subject/id', ''),
        ('bookmarks', None), ('bookmarks', {}), ('bookmarks', [None]),
        ('bookmarks', [bookmark(f'v{i}') for i in range(MAX_BOOKMARKS + 1)]),
        ('extensions', {}), ('extensions', [{}]), ('extensions', [extension('../notes.json')]),
        ('extensions', [extension(f'{i}.json') for i in range(33)]),
        ('bookmarks/0/label', ''), ('bookmarks/0/label', 'x' * 129), ('bookmarks/0/label', 'a\x00b'),
        ('bookmarks/0/label', 'a\nb'), ('bookmarks/0/label', 'a\n'), ('bookmarks/0/label', '\ud800'),
        ('bookmarks/0/label', 5),
        ('bookmarks/0/position', [0, 0]), ('bookmarks/0/position', [0, 0, 0, 0]),
        ('bookmarks/0/position', [0, 0, '1']), ('bookmarks/0/position', [0, 0, True]),
        ('bookmarks/0/position', [0, 0, None]), ('bookmarks/0/target', [1.1e9, 0, 0]),
        ('bookmarks/0/up', [0, 5, 0]), ('bookmarks/0/fov_deg', .5), ('bookmarks/0/fov_deg', 171),
        ('bookmarks/0/fov_deg', None), ('bookmarks/0/projection', 'ortho'), ('bookmarks/0/projection', []),
        ('bookmarks/0/active_mode', 'uv-checker'), ('bookmarks/0/active_mode', 'constructor'))),
    ('bookmarks/0/up', [0, 0, 0], 'REVIEW_DIRECTION'), ('bookmarks/0/up', [0, .9, 0], 'REVIEW_DIRECTION'),
    ('bookmarks/0/up', [1, 1, 0], 'REVIEW_DIRECTION'),
    ('bookmarks/0/position', BOOKMARKS['bookmarks'][0]['target'], 'REVIEW_VIEW'),
    ('bookmarks/0/position', [-.2, 1.4, 1e-7], 'REVIEW_VIEW'),
    ('bookmarks/0/position', [-.2, 5, 0], 'REVIEW_VIEW'), ('bookmarks/0/position', [-.2, -5, 0], 'REVIEW_VIEW'),
    ('bookmarks', [bookmark('same'), bookmark('same')], 'REVIEW_DUPLICATE'),
]
GOOD_BOOKMARKS = [
    ('subject', None), ('bookmarks', []), ('bookmarks', [bookmark(f'v{i}') for i in range(MAX_BOOKMARKS)]),
    ('extensions', []), ('extensions', [extension('notes/a.json'), extension('notes/b.json')]),
    ('bookmarks/0/label', '<b onclick="x()">&amp;</b>'), ('bookmarks/0/label', '\N{GRINNING FACE}' * 128),
    ('bookmarks/0/fov_deg', 1), ('bookmarks/0/fov_deg', 170), ('bookmarks/0/up', [0, -.6, .8]),
    ('bookmarks/0/position', [-.2, 1.4, 1e-5]), ('bookmarks/0/position', [1e9, -1e9, 1e9]),
    # The orbit controls stop a millionth of a radian from straight up. That view must be savable.
    ('bookmarks/0/position', [-.2, 1.4 + 3, 3e-6]),
    *(('bookmarks/0/projection', value) for value in PROJECTIONS),
    *(('bookmarks/0/active_mode', value) for value in MODES),
]


class ReviewContractTests(unittest.TestCase):
    def rejects(self, value, code, check=validate_contract):
        with self.assertRaises(RigError) as caught:
            check(value)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        json.dumps(caught.exception.report)

    def test_valid_records(self):
        for value in (BOOKMARKS, ANNOTATIONS):
            before = deepcopy(value)
            self.assertIs(validate_contract(value), value)
            self.assertEqual(value, before)
        for path, new in GOOD_BOOKMARKS:
            with self.subTest(path=path, new=str(new)[:80]):
                validate_contract(edit(BOOKMARKS, path, new))
        pin = ANNOTATIONS['annotations'][0]
        for path, new in (('annotations', []), ('subject', BOOKMARKS['subject']), ('annotations/0/surface_normal', None),
                          ('annotations/0/resolved', True), ('annotations/0/note', 'one\r\n\ttwo'),
                          ('annotations/0/note', '<script>x</script>'), ('extensions', [extension('photo.json')]),
                          ('annotations', [dict(pin, pin_id=f'p{i}') for i in range(MAX_ANNOTATIONS)]),
                          *(('annotations/0/severity', value) for value in SEVERITIES)):
            with self.subTest(path=path, new=str(new)[:80]):
                validate_contract(edit(ANNOTATIONS, path, new))

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        for value in (BOOKMARKS, ANNOTATIONS):
            for path in leaves(value):
                with self.subTest(kind=value['kind'], path=path):
                    parent = path.rpartition('/')[0]
                    self.rejects(edit(value, (parent + '/' if parent else '') + 'extra', 1), 'REVIEW_SCHEMA')
                    self.rejects(edit(value, path, KeyError), 'REVIEW_KIND' if path == 'kind' else 'REVIEW_SCHEMA')
        for value in (None, [], 'review-bookmarks', {}, dict(BOOKMARKS, kind='hatch-3d-rig'),
                      dict(BOOKMARKS, kind=['review-bookmarks'])):
            self.rejects(value, 'REVIEW_KIND')
        self.rejects(dict(BOOKMARKS, kind='review-annotations'), 'REVIEW_SCHEMA')

    def test_hostile_bookmarks(self):
        for path, new, code in BAD_BOOKMARKS:
            with self.subTest(path=path, new=str(new)[:80]):
                self.rejects(edit(BOOKMARKS, path, new), code)
        for value in (math.nan, math.inf, -math.inf):
            self.rejects(edit(BOOKMARKS, 'bookmarks/0/fov_deg', value), 'RIG_NONFINITE')

    def test_hostile_annotations(self):
        pin = ANNOTATIONS['annotations'][0]
        for path, new, code in (
                ('annotations', [pin, pin], 'REVIEW_DUPLICATE'),
                ('annotations', [dict(pin, pin_id=f'p{i}') for i in range(MAX_ANNOTATIONS + 1)], 'REVIEW_SCHEMA'),
                ('annotations/0/pin_id', 'a b', 'REVIEW_SCHEMA'), ('annotations/0/pin_id', '<i>', 'REVIEW_SCHEMA'),
                ('annotations/0/world_pos', [0, 0], 'REVIEW_SCHEMA'), ('annotations/0/world_pos', None, 'REVIEW_SCHEMA'),
                ('annotations/0/surface_normal', [0, 0, 0], 'REVIEW_DIRECTION'),
                ('annotations/0/surface_normal', [1, 1, 1], 'REVIEW_DIRECTION'),
                ('annotations/0/surface_normal', [1e300, 0, 0], 'REVIEW_SCHEMA'),
                ('annotations/0/severity', 'fatal', 'REVIEW_SCHEMA'), ('annotations/0/note', '', 'REVIEW_SCHEMA'),
                ('annotations/0/note', 'x' * 4097, 'REVIEW_SCHEMA'), ('annotations/0/note', 'a\x1b[2J', 'REVIEW_SCHEMA'),
                ('annotations/0/note', 'a\udfff', 'REVIEW_SCHEMA'), ('annotations/0/resolved', 0, 'REVIEW_SCHEMA')):
            with self.subTest(path=path, new=str(new)[:80]):
                self.rejects(edit(ANNOTATIONS, path, new), code)

    def test_extension_paths_cannot_collide(self):
        for paths in (['a.json', 'a.json'], ['a.json', 'A.JSON'], ['cafe\u0301.json']):
            with self.subTest(paths=paths):
                self.rejects(edit(BOOKMARKS, 'extensions', [extension(path) for path in paths]), 'REVIEW_PATH')

    def test_reading_a_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'review-bookmarks.json'
            path.write_text(json.dumps(BOOKMARKS), encoding='utf-8')
            self.assertEqual(read_contract(path), BOOKMARKS)
            text = json.dumps(BOOKMARKS)
            for payload, code in ((text.replace('"kind"', '"id": "x", "kind"', 1), 'RIG_JSON_DUPLICATE'),
                                  (text.replace('26.99', '1e999'), 'RIG_NONFINITE'), (text[:-1], 'RIG_JSON'),
                                  ('[' * 5000 + ']' * 5000, None)):
                with self.subTest(code=code):
                    path.write_text(payload, encoding='utf-8')
                    if code:
                        self.rejects(path, code, read_contract)
                    else:
                        with self.assertRaises(RigError):
                            read_contract(path)

    def test_generated_schemas_match_and_are_independent_copies(self):
        generated = generated_schemas()
        for name, schema in schemas().items():
            path = ROOT / 'profiles' / name
            self.assertEqual(generated[path], schema)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), schema)
            schema['properties'].clear()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        validate_contract(BOOKMARKS)


class ReviewViewerTests(unittest.TestCase):
    def test_viewer_bundle_carries_the_schema_and_stays_offline(self):
        from rig_test_helpers import fixture
        from rig_viewer import create_review_ui
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / 'viewer'
            create_review_ui(fixture(temporary), bundle)
            config = json.loads((bundle / 'review.json').read_text(encoding='utf-8'))
            self.assertEqual(config['bookmark_schema'], schemas()['review-bookmarks.schema.json'])
            subject = dict(id=config['rig']['id'], sha256=config['rig_sha256'])
            validate_contract(dict(BOOKMARKS, subject=subject))
            for name in ('index.html', 'viewer.css', 'viewer.js', 'viewer-bookmarks.js'):
                source = (bundle / name).read_text(encoding='utf-8')
                self.assertNotRegex(source, r'https?://|\burl\(')
                self.assertNotRegex(source, r'innerHTML|outerHTML|insertAdjacentHTML|document\.write')

    @unittest.skipUnless(shutil.which('node'), 'Node.js is needed to run the viewer code without a browser.')
    def test_viewer_camera_list_and_panel(self):
        values = [BOOKMARKS, *(edit(BOOKMARKS, path, new) for path, new in GOOD_BOOKMARKS),
                  *(edit(BOOKMARKS, path, new) for path, new, _ in BAD_BOOKMARKS),
                  *(edit(BOOKMARKS, path, KeyError) for path in leaves(BOOKMARKS)),
                  ANNOTATIONS, None, [], 'x', dict(BOOKMARKS, __proto__=1), dict(BOOKMARKS, constructor=1)]

        def accepted(value):
            try:
                return validate_contract(value)['kind'] == 'review-bookmarks'
            except RigError:
                return False
        expected = [accepted(value) for value in values]
        self.assertEqual(expected.count(True), 1 + len(GOOD_BOOKMARKS))
        # Python never writes a number that overflows, but a hand-edited file can hold one.
        cases = [json.dumps(value) for value in values] + [json.dumps(BOOKMARKS).replace('26.99', '1e999')]
        with tempfile.TemporaryDirectory() as temporary:
            # Node resolves the bare name 'three' here the way the page's import map does.
            package = Path(temporary) / 'viewer/node_modules/three'
            shutil.copytree(VIEWER, Path(temporary) / 'viewer')
            shutil.copytree(VIEWER / 'vendor/build', package)
            (Path(temporary) / 'viewer/package.json').write_text('{"type": "module"}')
            (package / 'package.json').write_text('{"type": "module", "exports": {".": "./three.module.min.js"}}')
            run = subprocess.run(['node', str(ROOT / 'tests/review_bookmarks_viewer.mjs'), str(Path(temporary) / 'viewer')],
                                 input=json.dumps(dict(schema=schemas()['review-bookmarks.schema.json'],
                                                       sample=BOOKMARKS, cases=cases)),
                                 capture_output=True, text=True, encoding='utf-8', timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        report = json.loads(run.stdout)
        self.assertGreaterEqual(report['tests'], 10)
        for case, viewer, python in zip(cases, report['accepted'], [*expected, False], strict=True):
            with self.subTest(case=case[:300]):
                self.assertEqual(viewer, python)


if __name__ == '__main__':
    unittest.main()
