import json
import os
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

        with patch('rig_errors.os.fdopen', side_effect=PartialWriter):
            with self.assertRaises(OSError):
                record(self.ledger, self.root, **self.args)
        self.assertEqual(self.ledger.read_bytes(), original)
        self.assertEqual(history(self.ledger), [first])
        self.assertEqual(set(self.root.iterdir()), {self.ledger, self.root / 'reference.png', self.root / 'frame.png'})
        record(self.ledger, self.root, **self.args)
        self.assertEqual(len(history(self.ledger)), 2)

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
            self.skipTest('symlinks unavailable')
        with self.assertRaises(ValueError):
            record(self.ledger, self.root, **self.args)
