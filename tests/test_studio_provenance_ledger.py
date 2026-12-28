import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from studio_provenance_ledger import record, verify, history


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
