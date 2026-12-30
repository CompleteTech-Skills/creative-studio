import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from studio_provenance_ledger import record, verify, history
from rig_errors import object_hash


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'reference.png').write_bytes(b'reference')
        (self.root / 'frame.png').write_bytes(b'frame')
        self.ledger = self.root / 'ledger.jsonl'
        self.args = dict(request={'b': 2, 'a': 1}, seed=42,
                         references=[{'path': 'reference.png', 'origin': 'fixture'}],
                         transforms={'scale': 1}, outputs=['frame.png'])

    def test_nonregular_ledger_is_rejected_without_a_writer(self):
        self.ledger.mkdir()
        self._probe_nonregular_ledger()
        if hasattr(os, 'mkfifo'):
            self.ledger.rmdir()
            os.mkfifo(self.ledger)
            self._probe_nonregular_ledger()

    def _probe_nonregular_ledger(self):
        probe = """
import json, sys
from pathlib import Path
from studio_provenance_ledger import history, record, verify

ledger = Path(sys.argv[1])
args = json.loads(sys.argv[2])
for call in (lambda: history(ledger), lambda: record(ledger, ledger.parent, **args)):
    try:
        call()
    except ValueError:
        continue
    raise AssertionError('accepted nonregular ledger')
if verify(ledger, ledger.parent)['status'] != 'INVALID_RECORD':
    raise AssertionError('verified nonregular ledger')
"""
        subprocess.run([sys.executable, '-c', probe, str(self.ledger), json.dumps(self.args)],
                       cwd=Path(__file__).resolve().parents[1] / 'scripts', check=True, timeout=5)

    def test_size_budget_stops_before_hashing_and_preserves_history(self):
        first = record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()

        class Samples(list):
            def __iter__(self):
                for index, sample in enumerate(super().__iter__()):
                    if index >= 16:
                        raise AssertionError('continued past the byte limit')
                    yield sample

        # The first 16 values alone exhaust the limit, even before punctuation.
        samples = Samples(['x' * 65536] * 64)
        for field in ('request', 'transforms', 'review'):
            with self.subTest(field=field):
                metadata = {'samples': samples}
                args = dict(self.args, **{field: metadata})

                def checked_hash(value):
                    if value is metadata or value.get(field) is metadata:
                        self.fail('hashed oversized metadata')
                    return object_hash(value)

                with patch('studio_provenance_ledger.object_hash', checked_hash):
                    with self.assertRaisesRegex(ValueError, 'size limit'):
                        record(self.ledger, self.root, **args)
                self.assertEqual(self.ledger.read_bytes(), original)
                self.assertEqual(history(self.ledger), [first])

    def test_size_budget_counts_escapes_and_digest_at_exact_limit(self):
        args = dict(self.args, transforms={'label': '\U0001f600'}, review={'note': 'é'})
        entry = record(self.ledger, self.root, **args)
        original = self.ledger.read_bytes()
        self.ledger.unlink()
        limit = len(original) - 1  # the line terminator is outside the entry
        with patch('studio_provenance_ledger.MAX_ENTRY', limit - 1):
            with patch('studio_provenance_ledger.object_hash', wraps=object_hash) as hashed:
                with self.assertRaisesRegex(ValueError, 'size limit'):
                    record(self.ledger, self.root, **args)
                hashed.assert_called_once_with(args['request'])
            self.assertFalse(self.ledger.exists())
        with patch('studio_provenance_ledger.MAX_ENTRY', limit):
            self.assertEqual(record(self.ledger, self.root, **args), entry)
            self.assertEqual(self.ledger.read_bytes(), original)
            self.assertEqual(history(self.ledger), [entry])

    def test_asset_changed_during_hashing(self):
        record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()
        sha256 = hashlib.sha256
        replacement = self.root / 'replacement'

        for name, status in (('reference.png', 'SOURCE_MODIFIED'), ('frame.png', 'STALE_ARTIFACT')):
            asset = self.root / name
            content = asset.read_bytes()

            class ChangingDigest:
                def __init__(self, data=b''):
                    self.digest = sha256(data)

                def update(self, data):
                    self.digest.update(data)
                    if data == content:
                        if os.name == 'nt':
                            # Windows normally prevents replacing an open file.
                            asset.write_bytes(b'x')
                        else:
                            replacement.write_bytes(b'x')
                            replacement.replace(asset)

                def hexdigest(self):
                    return self.digest.hexdigest()

            for operation in ('verify', 'record'):
                with self.subTest(name=name, operation=operation):
                    asset.write_bytes(content)
                    self.ledger.write_bytes(original)
                    with patch('hashlib.sha256', ChangingDigest):
                        if operation == 'verify':
                            self.assertEqual(verify(self.ledger, self.root)['status'], status)
                        else:
                            with self.assertRaises(ValueError):
                                record(self.ledger, self.root, **self.args)
                    self.assertEqual(asset.read_bytes(), b'x')
                    self.assertEqual(self.ledger.read_bytes(), original)
            asset.write_bytes(content)

    def test_file_changes_and_missing_files(self):
        record(self.ledger, self.root, **self.args)
        self.assertEqual(verify(self.ledger, self.root)['status'], 'VALID')
        (self.root / 'reference.png').write_bytes(b'Reference')
        self.assertEqual(verify(self.ledger, self.root)['status'], 'SOURCE_MODIFIED')
        (self.root / 'reference.png').write_bytes(b'reference')
        (self.root / 'frame.png').write_bytes(b'Frame')
        self.assertEqual(verify(self.ledger, self.root)['status'], 'STALE_ARTIFACT')
        (self.root / 'frame.png').unlink()
        self.assertEqual(verify(self.ledger, self.root)['status'], 'STALE_ARTIFACT')

    def test_history_persists_and_checks_full_chain(self):
        first = record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()
        self.args['request'] = {'a': 1, 'b': 2}
        self.args['seed'] = 43
        second = record(self.ledger, self.root, **self.args)
        self.assertTrue(self.ledger.read_bytes().startswith(original))
        self.assertEqual(first['request_sha256'], second['request_sha256'])
        self.assertEqual(second['previous_sha256'], first['entry_sha256'])
        self.assertEqual(history(self.ledger), [first, second])
        self.assertEqual(verify(self.ledger, self.root)['status'], 'VALID')
        (self.root / 'reference.png').write_bytes(b'changed')
        self.assertEqual(verify(self.ledger, self.root)['status'], 'SOURCE_MODIFIED')

    def test_failed_publication_preserves_history(self):
        first = record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()
        real_fdopen = os.fdopen

        class PartialWriter:
            def __init__(self, fd, mode):
                self.stream = real_fdopen(fd, mode)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.stream.close()

            def write(self, data):
                self.stream.write(data[:10])
                raise OSError('simulated full disk')

        def fail_writes(fd, mode, **kwargs):
            if mode == 'wb':
                return PartialWriter(fd, mode)
            return real_fdopen(fd, mode, **kwargs)

        with patch('rig_errors.os.fdopen', side_effect=fail_writes):
            with self.assertRaises(OSError):
                record(self.ledger, self.root, **self.args)
        self.assertEqual(self.ledger.read_bytes(), original)
        self.assertEqual(history(self.ledger), [first])
        self.assertEqual(set(self.root.iterdir()), {self.ledger, self.root / 'reference.png', self.root / 'frame.png'})
        record(self.ledger, self.root, **self.args)
        self.assertEqual(len(history(self.ledger)), 2)

    def test_custom_key_order_is_rejected_without_losing_history(self):
        class FoldedKey(str):
            def __lt__(self, other):
                return self.lower() < other.lower()

        first = record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()
        keys = {FoldedKey('a'): 1, FoldedKey('B'): 2}
        for field, container in product(('request', 'transforms', 'review'), (list, tuple)):
            with self.subTest(field=field, container=container):
                self.ledger.write_bytes(original)
                args = dict(self.args, **{field: {'nested': container([keys])}})
                with self.assertRaisesRegex(ValueError, 'plain strings'):
                    record(self.ledger, self.root, **args)
                self.assertEqual(self.ledger.read_bytes(), original)
                self.assertEqual(history(self.ledger), [first])

    def test_metadata_changed_after_hashing_is_rejected_before_publication(self):
        first = record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()

        def change_after_hash(value):
            digest = object_hash(value)
            if value.get('transforms') is self.args['transforms']:
                value['transforms']['scale'] = 2
            return digest

        with patch('studio_provenance_ledger.object_hash', change_after_hash):
            with self.assertRaisesRegex(ValueError, 'entry digest mismatch'):
                record(self.ledger, self.root, **self.args)
        self.assertEqual(self.ledger.read_bytes(), original)
        self.assertEqual(history(self.ledger), [first])

    def test_surrogates_in_metadata_are_rejected_without_losing_history(self):
        first = record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()
        collision = {'\U0001f600': 1, '\ud83d\ude00': 2}
        for field, container, item in product(('request', 'transforms', 'review'),
                                              (list, tuple), (collision, '\ud800')):
            value = {'nested': container([item])}
            with self.subTest(field=field, value=value):
                self.ledger.write_bytes(original)
                args = dict(self.args, **{field: value})
                with self.assertRaises(ValueError):
                    record(self.ledger, self.root, **args)
                self.assertEqual(self.ledger.read_bytes(), original)
                self.assertEqual(history(self.ledger), [first])
                self.assertEqual(verify(self.ledger, self.root)['status'], 'VALID')
        args = dict(self.args, transforms={'\U0001f600': 'valid'})
        second = record(self.ledger, self.root, **args)
        self.assertEqual(history(self.ledger), [first, second])

    def test_ledger_and_hard_link_cannot_be_assets(self):
        record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()
        names = ['ledger.jsonl']
        try:
            os.link(self.ledger, self.root / 'alias.jsonl')
        except (OSError, NotImplementedError):
            pass
        else:
            names.append('alias.jsonl')
        for name in names:
            for kind in ('references', 'outputs'):
                with self.subTest(name=name, kind=kind):
                    args = dict(self.args)
                    args[kind] = [{'path': name, 'origin': 'fixture'}] if kind == 'references' else [name]
                    with self.assertRaises(ValueError):
                        record(self.ledger, self.root, **args)
                    self.assertEqual(self.ledger.read_bytes(), original)
                    self.assertEqual(verify(self.ledger, self.root)['status'], 'VALID')

    def test_invalid_portable_paths_are_invalid_records(self):
        entry = record(self.ledger, self.root, **self.args)
        for kind in ('references', 'outputs'):
            for name in ('../frame.png', '/absolute.png', 'dir\\frame.png'):
                with self.subTest(kind=kind, name=name):
                    modified = json.loads(json.dumps(entry))
                    modified[kind][0]['path'] = name
                    modified['entry_sha256'] = object_hash({k: v for k, v in modified.items() if k != 'entry_sha256'})
                    self.ledger.write_text(json.dumps(modified) + '\n')
                    with self.assertRaises(ValueError):
                        history(self.ledger)
                    self.assertEqual(verify(self.ledger, self.root)['status'], 'INVALID_RECORD')

    def test_prior_revision_and_review_metadata_remain_visible(self):
        self.args['review'] = {'receipt': 'prior review evidence'}
        first = record(self.ledger, self.root, **self.args)
        (self.root / 'reference2.png').write_bytes(b'new reference')
        (self.root / 'frame2.png').write_bytes(b'new frame')
        self.args.update(references=[{'path': 'reference2.png', 'origin': 'generated'}],
                         outputs=['frame2.png'], review={'receipt': 'later evidence'})
        second = record(self.ledger, self.root, **self.args)
        self.assertEqual(history(self.ledger), [first, second])
        self.assertEqual(verify(self.ledger, self.root)['status'], 'VALID')
        (self.root / 'frame.png').write_bytes(b'Frame')
        result = verify(self.ledger, self.root)
        self.assertEqual(result['status'], 'STALE_ARTIFACT')
        self.assertEqual(result['changed']['outputs'], [{'sequence': 1, 'path': 'frame.png'}])

    def test_invalid_records_fail_closed(self):
        self.assertNotEqual(verify(self.ledger, self.root)['status'], 'VALID')
        record(self.ledger, self.root, **self.args)
        original = self.ledger.read_bytes()
        for content in (b'{"seed":NaN}\n', b'{}\n', original[:-1]):
            self.ledger.write_bytes(content)
            self.assertNotEqual(verify(self.ledger, self.root)['status'], 'VALID')
            with self.assertRaises(ValueError):
                history(self.ledger)

    def test_refuses_missing_input_and_bad_origin(self):
        self.args['references'][0]['origin'] = 'unknown'
        with self.assertRaises(ValueError):
            record(self.ledger, self.root, **self.args)
        self.args['references'][0]['origin'] = 'imported'
        (self.root / 'frame.png').unlink()
        with self.assertRaises(ValueError):
            record(self.ledger, self.root, **self.args)
        self.assertFalse(self.ledger.exists())

    def test_unavailable_symlinks_do_not_skip_tampering_check(self):
        for error in (OSError('permission denied'), NotImplementedError()):
            with self.subTest(error=type(error).__name__):
                case = LedgerTests('test_tampering_and_symlink')
                result = unittest.TestResult()
                with patch.object(Path, 'symlink_to', side_effect=error), \
                     patch(__name__ + '.verify', wraps=verify) as checked_verify:
                    case.run(result)
                self.assertEqual(result.testsRun, 1)
                self.assertEqual(result.skipped, [])
                self.assertEqual(result.errors, [])
                self.assertEqual(result.failures, [])
                checked_verify.assert_called_once()

    def test_tampering_and_symlink(self):
        record(self.ledger, self.root, **self.args)
        item = json.loads(self.ledger.read_text())
        item['seed'] = 8
        self.ledger.write_text(json.dumps(item) + '\n')
        self.assertNotEqual(verify(self.ledger, self.root)['status'], 'VALID')
        self.ledger.unlink()
        (self.root / 'reference.png').unlink()
        try:
            (self.root / 'reference.png').symlink_to('missing.png')
        except (OSError, NotImplementedError):
            return
        with self.assertRaises(ValueError):
            record(self.ledger, self.root, **self.args)
