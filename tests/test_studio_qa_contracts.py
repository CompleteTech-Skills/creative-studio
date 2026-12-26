"""Studio QA rubric and provenance-ledger contracts, hostile documents and file checks."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import studio_qa
from generate_schemas import build as generated_schemas
from rig_errors import RigError
from studio_qa_contracts import (ASSURANCE, EMPTY_SHA256, KINDS, LIMITS, ORIGIN_LABELS, RULE_DOMAINS,
                                 brief_text_sha256, entry_sha256, recorded_files, rule_catalog, schemas,
                                 validate_contract)

# Assembled, because CI rejects added lines that contain a home-directory path.
HOME = '/home/' + 'alice'
UNSAFE_PATHS = (HOME + '/a.png', '/a.png', '../a.png', 'a/../b.png', './a.png', 'a//b.png', 'a\\b.png',
                'C:/Users/' + 'alice/a.png', 'C:a.png', '\\\\host\\share\\a.png', '//host/a.png', 'file:///a.png',
                'https://host/a.png', 'alice@host:a.png', '~/a.png', '~alice/a.png', 'a.png ', 'a.png\n', 'a.png/',
                'a\x00.png', '')


def digest(content):
    return hashlib.sha256(content).hexdigest()


def rubric():
    return json.loads((ROOT / 'examples/studio-qa/character-rubric.json').read_text(encoding='utf-8'))


def seal(value):
    """Recompute the chain, as someone who rewrites a whole ledger could."""
    previous = None
    for index, entry in enumerate(value['entries']):
        entry.update(sequence=index, previous_sha256=previous)
        previous = entry['entry_sha256'] = entry_sha256(value['id'], entry)
    return value


def entry(**changes):
    return dict(dict(
        brief_text_sha256=brief_text_sha256('A small blue robot.'), seed=7,
        reference_assets=[dict(path='refs/robot.png', sha256=digest(b'reference'), origin_label='fixture')],
        tool_versions=[dict(name='hatch-pet', version=None)],
        artifact_outputs=[dict(path='out/idle.png', sha256=digest(b'first'))]), **changes)


def ledger():
    repaired = entry(seed=None, brief_text_sha256=None, artifact_outputs=[
        dict(path='out/idle.png', sha256=digest(b'second')), dict(path='out/sheet.png', sha256=digest(b'sheet'))])
    return seal(dict(schema_version=1, kind='provenance-ledger', id='robot', version='1.0.0',
                     assurance=dict(ASSURANCE), entries=[entry(), repaired, entry(
                         artifact_outputs=[dict(path='out/run.png', sha256=digest(b'run'))])]))


def payload(content=b'notes'):
    return dict(path='notes.json', sha256=digest(content), bytes=len(content))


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


class ContractTests(unittest.TestCase):
    def rejects(self, value, code):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        return caught.exception.report

    def test_valid_documents(self):
        for value in (rubric(), dict(rubric(), evidence_scope='production_visual_review'), ledger()):
            with self.subTest(kind=value['kind']):
                self.assertIs(validate_contract(value), value)

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        for value, nested in ((rubric(), ('rules/0',)), (ledger(), (
                'assurance', 'entries/0', 'entries/0/reference_assets/0', 'entries/0/tool_versions/0',
                'entries/0/artifact_outputs/0'))):
            for name in value:
                with self.subTest(kind=value['kind'], missing=name):
                    self.rejects(edit(value, name, KeyError),
                                 'STUDIO_QA_KIND' if name == 'kind' else 'STUDIO_QA_SCHEMA')
            self.rejects(dict(value, hostname='box'), 'STUDIO_QA_SCHEMA')
            for path in nested:
                target = value
                for key in path.split('/'):
                    target = target[int(key) if key.isdigit() else key]
                self.rejects(edit(value, path + '/hostname', 'box'), 'STUDIO_QA_SCHEMA')
                for name in target:
                    with self.subTest(kind=value['kind'], missing=path + '/' + name):
                        self.rejects(edit(value, path + '/' + name, KeyError), 'STUDIO_QA_SCHEMA')
            for version in (2, True, 1.0, '1', None):
                self.rejects(edit(value, 'schema_version', version), 'STUDIO_QA_SCHEMA')
        for value in (None, [], {}, dict(kind='model3d-asset'), dict(kind=['provenance-ledger']), dict(kind={})):
            self.rejects(value, 'STUDIO_QA_KIND')

    def test_evidence_scope_is_strict(self):
        for scope in ('', 'fixture', 'production', 'FIXTURE_GATE', None, ['fixture_gate']):
            with self.subTest(scope=scope):
                self.rejects(edit(rubric(), 'evidence_scope', scope), 'STUDIO_QA_SCHEMA')

    def test_rules_state_exactly_their_own_limits(self):
        value = rubric()
        self.assertEqual([rule['id'] for rule in value['rules']], list(RULE_DOMAINS))
        self.assertEqual({name: rule['domain'] for name, rule in rule_catalog().items()}, RULE_DOMAINS)
        for index, rule in enumerate(value['rules']):
            base = f'rules/{index}/limits'
            self.assertEqual(set(rule['limits']), set(rule_catalog()[rule['id']]['limits']))
            self.rejects(edit(value, base, {}), 'STUDIO_QA_SCHEMA')
            self.rejects(edit(value, base + '/extra', 1), 'STUDIO_QA_SCHEMA')
            for name in rule['limits']:
                for wrong in (KeyError, None, True, '1', -1, 1e10):
                    with self.subTest(rule=rule['id'], limit=name, wrong=wrong):
                        self.rejects(edit(value, base + '/' + name, wrong), 'STUDIO_QA_SCHEMA')
                for number in (math.nan, math.inf, -math.inf):
                    self.rejects(edit(value, base + '/' + name, number), 'RIG_NONFINITE')
            # One rule on its own is a valid rubric, so 2D and 3D rubrics can stay separate.
            validate_contract(edit(value, 'rules', [rule]))
        self.rejects(edit(value, 'rules', []), 'STUDIO_QA_SCHEMA')
        self.rejects(edit(value, 'rules/0/id', 'made_up'), 'STUDIO_QA_SCHEMA')
        self.rejects(edit(value, 'rules/0/severity', 'ignore'), 'STUDIO_QA_SCHEMA')
        self.rejects(edit(value, 'rules/1', value['rules'][0]), 'STUDIO_QA_RULE')

    def test_limits_that_could_never_fail_or_never_pass_are_rejected(self):
        index = list(RULE_DOMAINS).index
        for rule, name, wrong in (('transparent_zero_rgb', 'max_pixels', 1), ('cell_margin_bleed', 'margin_px', 0),
                                  ('luminance_clipping', 'max_clipped_pct', 100),
                                  ('luminance_clipping', 'clip_level', 0)):
            with self.subTest(rule=rule, limit=name):
                self.rejects(edit(rubric(), f'rules/{index(rule)}/limits/{name}', wrong), 'STUDIO_QA_SCHEMA')
        for rule, name, wrong in (('core_component_count', 'minimum', 2),
                                  ('foreground_coverage', 'maximum', .001),
                                  ('texel_density', 'minimum_px_per_m', 5000),
                                  ('aabb_scale_m', 'minimum', [.1, 4, .1])):
            with self.subTest(rule=rule, limit=name):
                self.rejects(edit(rubric(), f'rules/{index(rule)}/limits/{name}', wrong), 'STUDIO_QA_LIMITS')

    def test_tampered_chain_links_are_rejected(self):
        value = ledger()
        first, second, third = value['entries']
        other = digest(b'other')
        for path, new in (('0/brief_text_sha256', other), ('0/brief_text_sha256', None), ('0/seed', 8),
                          ('0/reference_assets/0/sha256', other), ('0/reference_assets/0/path', 'refs/other.png'),
                          ('0/reference_assets/0/origin_label', 'generated'), ('0/reference_assets', []),
                          ('0/tool_versions/0/version', '9'), ('0/artifact_outputs/0/sha256', other),
                          ('0/entry_sha256', other), ('1/entry_sha256', first['entry_sha256']),
                          ('0/previous_sha256', other), ('1/previous_sha256', other), ('1/previous_sha256', None),
                          ('0/sequence', 1), ('2/sequence', 1)):
            with self.subTest(path=path):
                report = self.rejects(edit(value, 'entries/' + path, new), 'STUDIO_QA_CHAIN')
                self.assertEqual(report['asset'], '/entries/' + path[0])
        for entries in ([second, third], [first, third], [second, first, third], [first, first, second, third]):
            self.rejects(dict(value, entries=entries), 'STUDIO_QA_CHAIN')
        # Repairing one entry's own hash breaks the link from the next entry.
        forged = edit(value, 'entries/0/seed', 8)
        forged['entries'][0]['entry_sha256'] = entry_sha256('robot', forged['entries'][0])
        self.assertEqual(self.rejects(forged, 'STUDIO_QA_CHAIN')['asset'], '/entries/1')
        # A wrong position is rejected even when the hashes were recomputed around it.
        forged = edit(dict(value, entries=[first]), 'entries/0/sequence', 1)
        forged['entries'][0]['entry_sha256'] = entry_sha256('robot', forged['entries'][0])
        self.rejects(forged, 'STUDIO_QA_CHAIN')
        # Entries cannot move to a ledger with another ID.
        self.rejects(dict(value, id='rabbit'), 'STUDIO_QA_CHAIN')

    def test_a_rewritten_or_shortened_chain_is_visible_only_in_its_head(self):
        # This is the limit that the assurance text states, not a defence.
        value = ledger()
        head = value['entries'][-1]['entry_sha256']
        for changed in (seal(edit(value, 'entries/0/seed', 8)), dict(value, entries=value['entries'][:2])):
            validate_contract(changed)
            self.assertNotEqual(changed['entries'][-1]['entry_sha256'], head)

    def test_the_assurance_text_cannot_be_changed(self):
        self.assertIs(ASSURANCE['signed'], False)
        for name, new in (('signed', True), ('proves', 'Everything here is true.'), ('claims', '')):
            self.rejects(edit(ledger(), 'assurance/' + name, new), 'STUDIO_QA_SCHEMA')

    def test_missing_and_empty_hashes_are_rejected(self):
        fields = ('reference_assets/0/sha256', 'artifact_outputs/0/sha256')
        for field in fields:
            for wrong in (KeyError, None, '', '0' * 63, 'A' * 64, 'sha256:' + 'a' * 64, 'a' * 64 + '\n', 0):
                with self.subTest(field=field, wrong=wrong):
                    self.rejects(edit(ledger(), 'entries/0/' + field, wrong), 'STUDIO_QA_SCHEMA')
        for field in (*fields, 'brief_text_sha256'):
            self.rejects(seal(edit(ledger(), 'entries/0/' + field, EMPTY_SHA256)), 'STUDIO_QA_EMPTY_HASH')
        for text in ('', ' \r\n\t'):
            with self.assertRaises(RigError):
                brief_text_sha256(text)
        self.assertEqual(brief_text_sha256('cafe\u0301\r\nblue\r'), digest('caf\u00e9\nblue\n'.encode()))

    def test_unknown_inputs_are_null_and_an_entry_needs_one_known_input(self):
        blank = entry(brief_text_sha256=None, seed=None, reference_assets=[])
        self.rejects(seal(edit(ledger(), 'entries/0', blank)), 'STUDIO_QA_INPUT')
        for name in ('brief_text_sha256', 'seed', 'reference_assets'):
            validate_contract(seal(edit(ledger(), 'entries/0', dict(blank, **{name: entry()[name]}))))
        for seed in (0, 2**32 - 1):
            validate_contract(seal(edit(ledger(), 'entries/0/seed', seed)))
        # 7.0 is an integer to JSON Schema, but would hash differently from 7.
        for seed in (-1, 2**32, 7.0, True, '7'):
            self.rejects(seal(edit(ledger(), 'entries/0/seed', seed)), 'STUDIO_QA_SCHEMA')
        for name in ('tool_versions', 'artifact_outputs'):
            self.rejects(seal(edit(ledger(), 'entries/0/' + name, [])), 'STUDIO_QA_SCHEMA')
        self.rejects(edit(ledger(), 'entries', []), 'STUDIO_QA_SCHEMA')

    def test_origin_labels_are_distinct_and_stay_with_their_content(self):
        for label in ORIGIN_LABELS:
            value = ledger()
            for item in value['entries']:
                item['reference_assets'] = [dict(item['reference_assets'][0], origin_label=label)]
            validate_contract(seal(value))
        for label in ('', 'unknown', 'Fixture', None):
            self.rejects(seal(edit(ledger(), 'entries/0/reference_assets/0/origin_label', label)), 'STUDIO_QA_SCHEMA')
        self.rejects(seal(edit(ledger(), 'entries/1/reference_assets/0/origin_label', 'generated')), 'STUDIO_QA_ORIGIN')

    def test_no_field_accepts_a_local_path_host_or_account(self):
        extended = dict(ledger(), extensions=[dict(namespace='studio.notes', payload=payload())])
        for field in ('entries/0/reference_assets/0/path', 'entries/0/artifact_outputs/0/path',
                      'extensions/0/payload/path'):
            for path in UNSAFE_PATHS:
                with self.subTest(field=field, path=path):
                    report = self.rejects(seal(edit(extended, field, path)), 'STUDIO_QA_SCHEMA')
                    # The report can be published too, so it must not repeat the rejected path.
                    self.assertNotIn('alice', json.dumps(report))
        for field in ('entries/0/tool_versions/0/name', 'entries/0/tool_versions/0/version'):
            for text in ('/usr/bin/blender', 'C:\\blender', 'alice@host', 'blender 4.5.3 (' + HOME + ')', '', 'a\n',
                         'x' * 65):
                with self.subTest(field=field, text=text):
                    self.rejects(seal(edit(ledger(), field, text)), 'STUDIO_QA_SCHEMA')
        # A list or object in place of text is not repeated either.
        report = self.rejects(seal(edit(ledger(), 'entries/0/tool_versions', {HOME: 1})), 'STUDIO_QA_SCHEMA')
        self.assertNotIn('alice', json.dumps(report))

    def test_ambiguous_paths_and_tools_are_rejected(self):
        output = ledger()['entries'][0]['artifact_outputs'][0]
        for field, new in (('artifact_outputs', [output, output]),
                           ('artifact_outputs/0/path', 'refs/robot.png'),
                           ('artifact_outputs/0/path', 'refs/Robot.png'),
                           ('artifact_outputs/0/path', 'out/cafe\u0301.png')):
            with self.subTest(field=field, new=new):
                self.rejects(seal(edit(ledger(), 'entries/0/' + field, new)), 'STUDIO_QA_PATH')
        self.rejects(seal(edit(ledger(), 'entries/2/artifact_outputs/0/path', 'out/IDLE.png')), 'STUDIO_QA_PATH')
        self.rejects(seal(edit(ledger(), 'entries/0/artifact_outputs/0/path', 'out/nul.png')), 'RIG_PATH')
        tools = [dict(name='Blender', version='4.5.3'), dict(name='blender', version='4.2.0')]
        self.rejects(seal(edit(ledger(), 'entries/0/tool_versions', tools)), 'STUDIO_QA_TOOL')

    def test_the_newest_record_of_a_path_wins(self):
        self.assertEqual(recorded_files(ledger()), {
            'refs/robot.png': digest(b'reference'), 'out/idle.png': digest(b'second'),
            'out/sheet.png': digest(b'sheet'), 'out/run.png': digest(b'run')})

    def test_extensions_are_optional_payloads(self):
        for value in (rubric(), ledger()):
            extended = dict(value, extensions=[dict(namespace='studio.notes', payload=payload())])
            validate_contract(extended)
            self.assertEqual(recorded_files(extended), dict(recorded_files(value), **{'notes.json': digest(b'notes')}))
        self.rejects(edit(extended, 'extensions/0/payload/path', 'out/idle.png'), 'STUDIO_QA_HASH_CONFLICT')
        self.rejects(edit(extended, 'extensions/0/payload/path', 'out/RUN.png'), 'STUDIO_QA_PATH')

    def test_document_sizes_are_bounded(self):
        value = ledger()
        many = [dict(path=f'out/{index}.png', sha256=digest(b'x')) for index in range(LIMITS['artifact_outputs'] + 1)]
        validate_contract(seal(edit(value, 'entries/0/artifact_outputs', many[:-1])))
        self.rejects(edit(value, 'entries/0/artifact_outputs', many), 'STUDIO_QA_SCHEMA')
        self.rejects(edit(value, 'entries', [value['entries'][0]] * (LIMITS['entries'] + 1)), 'STUDIO_QA_SCHEMA')

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(list(schemas()), [kind + '.schema.json' for kind in KINDS])
        for (name, schema), value in zip(schemas().items(), (rubric(), ledger())):
            with self.subTest(name=name):
                self.assertEqual(generated[name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
                Draft202012Validator.check_schema(schema)
                Draft202012Validator(schema).validate(value)
                schema['properties'].clear()
                self.assertTrue(schemas()[name]['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for name, content in (('refs/robot.png', b'reference'), ('out/idle.png', b'second'),
                              ('out/sheet.png', b'sheet'), ('out/run.png', b'run')):
            (self.root / name).parent.mkdir(exist_ok=True)
            (self.root / name).write_bytes(content)
        self.manifest = self.root / 'ledger.json'
        self.write(ledger())

    def write(self, value):
        self.manifest.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = studio_qa.main(list(args))
        text = (errors if status else output).getvalue()
        self.assertNotIn(str(self.root), text)
        self.assertNotIn(self.root.name, text)
        return status, json.loads(text)

    def validate(self, *extra):
        return self.run_cli('validate', '--file', str(self.manifest), *extra)

    def verify(self):
        return self.validate('--root', str(self.root), '--outputs', 'out')

    def rejects(self, code, result):
        status, value = result
        self.assertEqual((status, value['ok'], value['error']['code']), (2, False, code), value)
        return value['error']

    def link(self, name, target, directory=False):
        try:
            (self.root / name).symlink_to(target, target_is_directory=directory)
        except OSError:
            self.skipTest('symbolic links are unavailable')

    def test_validate_says_what_was_checked(self):
        status, result = self.validate()
        self.assertEqual(status, 0, result)
        self.assertEqual((result['entries'], result['chain_valid'], result['payloads_verified'], result['files'],
                          result['orphans_checked']), (3, True, False, None, False))
        self.assertEqual(result['head_sha256'], ledger()['entries'][-1]['entry_sha256'])
        self.assertEqual(result['assurance'], ASSURANCE)
        status, result = self.verify()
        self.assertEqual((status, result['payloads_verified'], result['files'], result['orphans_checked']),
                         (0, True, 4, True), result)
        self.write(rubric())
        status, result = self.validate()
        self.assertEqual((status, result['evidence_scope'], result['rules'], result['measurements_run']),
                         (0, 'fixture_gate', 11, False), result)
        self.rejects('STUDIO_QA_KIND', self.verify())

    def test_changed_and_missing_files(self):
        (self.root / 'refs/robot.png').write_bytes(b'referencE')
        self.assertEqual(self.rejects('SHA_MISMATCH', self.verify())['asset'], 'refs/robot.png')
        (self.root / 'refs/robot.png').write_bytes(b'')
        self.rejects('SHA_MISMATCH', self.verify())
        (self.root / 'refs/robot.png').unlink()
        self.rejects('RIG_MISSING_ASSET', self.verify())

    def test_orphan_outputs(self):
        for name in ('out/extra.png', 'out/deep/er/extra.png', 'out/.hidden'):
            with self.subTest(name=name):
                (self.root / name).parent.mkdir(parents=True, exist_ok=True)
                (self.root / name).write_bytes(b'extra')
                error = self.rejects('ORPHAN_OUTPUTS', self.verify())
                self.assertEqual(error['observed'], dict(count=1, first=[name]))
                self.assertEqual(self.validate('--root', str(self.root))[0], 0)
                (self.root / name).unlink()
        self.assertEqual(self.verify()[0], 0)

    def test_symlinks_are_rejected_and_never_skipped(self):
        # is_file() is false for the first two, so a scan that only asks for files would miss them.
        for name, target, directory in (('dangling', 'missing.png', False), ('folder', '../refs', True),
                                        ('loop', 'loop', False), ('file', 'run.png', False),
                                        ('outside', self.root.parent, True)):
            with self.subTest(link=name):
                self.link('out/' + name, target, directory)
                self.assertEqual(self.rejects('SYMLINK_REJECTED', self.verify())['asset'], 'out/' + name)
                (self.root / 'out' / name).unlink()
        (self.root / 'refs/robot.png').rename(self.root / 'refs/real.png')
        self.link('refs/robot.png', 'real.png')
        self.rejects('SYMLINK_REJECTED', self.validate('--root', str(self.root)))
        (self.root / 'refs/robot.png').unlink()
        self.link('refs/robot.png', 'missing.png')
        self.rejects('SYMLINK_REJECTED', self.validate('--root', str(self.root)))

    def test_a_symlinked_folder_is_rejected_in_a_recorded_path_and_as_the_scanned_folder(self):
        (self.root / 'out').rename(self.root / 'real')
        self.link('out', 'real', True)
        self.rejects('SYMLINK_REJECTED', self.validate('--root', str(self.root)))
        self.rejects('SYMLINK_REJECTED', self.verify())
        self.assertEqual(self.validate()[0], 0)

    def test_windows_junctions_count_as_links(self):
        class Junction:
            name = 'junction'
            is_symlink = staticmethod(lambda: False)
            is_junction = staticmethod(lambda: True)

        with mock.patch.object(studio_qa.os, 'scandir', return_value=contextlib.nullcontext([Junction])):
            self.assertEqual(self.rejects('SYMLINK_REJECTED', self.verify())['asset'], 'out/junction')
        with mock.patch.object(Path, 'is_junction', lambda path: path.name == 'refs', create=True):
            self.rejects('SYMLINK_REJECTED', self.validate('--root', str(self.root)))

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'named pipes are unavailable')
    def test_special_files_are_rejected_without_opening_them(self):
        os.mkfifo(self.root / 'out/pipe')
        self.rejects('STUDIO_QA_FILE_TYPE', self.verify())

    def test_hostile_json(self):
        for token in ('NaN', 'Infinity', '-Infinity', '1e999', '-1e999'):
            for value, old in ((ledger(), '"seed": 7'), (rubric(), '"max_clipped_pct": 2')):
                with self.subTest(token=token, kind=value['kind']):
                    self.write(json.dumps(value).replace(old, old.split()[0] + ' ' + token))
                    self.rejects('RIG_NONFINITE', self.validate())
        # The non-finite check covers fields that the schema would reject for another reason.
        self.write(json.dumps(dict(ledger(), extra=0)).replace('"extra": 0', '"extra": [[1e999]]'))
        self.rejects('RIG_NONFINITE', self.validate())
        self.write(json.dumps(ledger()).replace('"seed": 7', '"seed": 8, "seed": 7'))
        self.rejects('RIG_JSON_DUPLICATE', self.validate())
        self.write(json.dumps(ledger()).replace('"seed": 7', '"seed": 1' + '0' * 5000))
        self.rejects('RIG_JSON', self.validate())
        self.write('[' * 100_000)
        self.rejects('RIG_JSON', self.validate())
        self.write('[' * 80 + ']' * 80)
        self.rejects('RIG_JSON_DEPTH', self.validate())
        self.write('{')
        self.rejects('RIG_JSON', self.validate())
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(studio_qa, 'MAX_JSON_BYTES', 100):
            self.write(ledger())
            self.rejects('RIG_LIMIT_JSON', self.validate())

    def test_bad_arguments(self):
        self.rejects('STUDIO_QA_ROOT', self.validate('--outputs', 'out'))
        self.rejects('STUDIO_QA_ROOT', self.validate('--root', str(self.root / 'missing')))
        self.rejects('STUDIO_QA_FOLDER', self.validate('--root', str(self.root), '--outputs', 'missing'))
        for folder in ('../' + self.root.name, '.', ''):
            with self.assertRaises(RigError) as caught:
                studio_qa.validate_file(self.manifest, self.root, folder)
            self.assertEqual(caught.exception.report['code'], 'RIG_PATH')
        self.rejects('RIG_MISSING_ASSET', self.run_cli('validate', '--file', str(self.root / 'none.json')))

    def test_operating_system_errors_hide_the_local_path(self):
        denied = PermissionError(13, 'Permission denied', str(self.root / 'ledger.json'))
        for target in ('studio_qa.os.scandir', 'rig_errors.os.open'):
            with self.subTest(target=target), mock.patch(target, side_effect=denied):
                status, result = self.verify()
                self.assertEqual((status, result['error']['message']),
                                 (2, 'Cannot read the file or folder: Permission denied'))

    def test_scans_and_files_are_bounded(self):
        with mock.patch.dict(studio_qa.LIMITS, scanned_items=2):
            self.rejects('STUDIO_QA_LIMIT', self.verify())
        with mock.patch.dict(studio_qa.LIMITS, file_bytes=5):
            self.rejects('STUDIO_QA_LIMIT', self.verify())

    def test_capabilities_need_only_the_standard_library(self):
        # Importable stand-ins that fail when executed prove that nothing optional is imported.
        optional = ('numpy', 'PIL', 'jsonschema', 'pygltflib', 'trimesh', 'bpy')
        for name in optional:
            (self.root / (name + '.py')).write_text('raise SystemExit("imported " + __name__)\n', encoding='utf-8')
        code = ('import sys\nsys.path[:0] = sys.argv[1:]\nimport studio_qa\n'
                'raise SystemExit(studio_qa.main(["capabilities"]))\n')
        result = subprocess.run([sys.executable, '-c', code, str(self.root), str(ROOT / 'scripts')],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual((0, value), self.run_cli('capabilities'))
        self.assertEqual(value['contracts'], list(KINDS))
        self.assertEqual(set(value['verification_codes']), {'SHA_MISMATCH', 'SYMLINK_REJECTED', 'ORPHAN_OUTPUTS'})
        self.assertFalse(set(value['implemented']) & set(value['not_implemented']))


if __name__ == '__main__':
    unittest.main()
