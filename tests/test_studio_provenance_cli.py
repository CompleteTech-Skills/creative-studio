"""CLI tests for read-only provenance verify and trace via studio_qa.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'studio_qa.py'
sys.path.insert(0, str(ROOT / 'scripts'))
import studio_provenance_ledger as ledger_mod


def snapshot_tree(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob('*'))
        if path.is_file()
    }


class StudioProvenanceCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / 'project'
        self.root.mkdir()
        self.ledger = self.base / 'provenance.jsonl'

    def tearDown(self):
        self.tmp.cleanup()

    def write_file(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def run_cli(self, *args):
        result = subprocess.run(
            [sys.executable, str(CLI), *args],
            capture_output=True,
            text=True,
        )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            self.fail(
                f'CLI did not emit JSON: {exc}; '
                f'stdout={result.stdout!r}; stderr={result.stderr!r}'
            )
        return result, payload

    def record_sample_history(self):
        self.write_file('sources/base.txt', b'base-v1')
        self.write_file('sources/other.txt', b'other-v1')
        self.write_file('sources/detail.txt', b'detail-v1')
        self.write_file('exports/hero.bin', b'hero-bytes')
        self.write_file('exports/prop.bin', b'prop-bytes')

        rev1 = ledger_mod.record(
            self.ledger,
            self.root,
            request={'job': 'hero', 'pass': 1},
            seed=101,
            references=[{'path': 'sources/base.txt', 'origin': 'imported'}],
            transforms={'step': 'initial', 'scale': 1},
            outputs=['exports/hero.bin'],
            review={'status': 'fixture', 'note': 'first pass'},
        )
        rev2 = ledger_mod.record(
            self.ledger,
            self.root,
            request={'job': 'prop', 'pass': 1},
            seed=202,
            references=[{'path': 'sources/other.txt', 'origin': 'fixture'}],
            transforms={'step': 'prop'},
            outputs=['exports/prop.bin'],
            review=None,
        )
        rev3 = ledger_mod.record(
            self.ledger,
            self.root,
            request={'job': 'hero', 'pass': 2},
            seed=303,
            references=[
                {'path': 'sources/base.txt', 'origin': 'imported'},
                {'path': 'sources/detail.txt', 'origin': 'generated'},
            ],
            transforms={'step': 'reexport', 'scale': 2},
            outputs=['exports/hero.bin'],
            review={'status': 'reviewed', 'note': 'second pass'},
        )
        return rev1, rev2, rev3

    def test_verify_and_trace_valid_repeated_output_read_only(self):
        rev1, _rev2, rev3 = self.record_sample_history()
        before = snapshot_tree(self.base)

        verify_result, verify_report = self.run_cli(
            'provenance', 'verify', '--ledger', str(self.ledger), '--root', str(self.root)
        )
        self.assertEqual(verify_result.returncode, 0, verify_result.stderr)
        self.assertEqual(verify_report['status'], 'VALID')
        self.assertEqual(verify_report['changed'], {'references': [], 'outputs': []})
        self.assertIn('approval', verify_report['meaning'].lower())

        trace_result, trace_report = self.run_cli(
            'provenance', 'trace',
            '--ledger', str(self.ledger),
            '--root', str(self.root),
            '--output', 'exports/hero.bin',
        )
        self.assertEqual(trace_result.returncode, 0, trace_result.stderr)
        self.assertEqual(trace_report['status'], 'VALID')
        self.assertEqual(trace_report['output'], 'exports/hero.bin')
        self.assertEqual(trace_report['verification']['status'], 'VALID')
        self.assertEqual(trace_report['verification']['changed'], {'references': [], 'outputs': []})

        revisions = trace_report['revisions']
        self.assertEqual([item['sequence'] for item in revisions], [1, 3])
        for actual, expected in zip(revisions, (rev1, rev3)):
            self.assertEqual(actual['sequence'], expected['sequence'])
            self.assertEqual(actual['entry_sha256'], expected['entry_sha256'])
            self.assertEqual(actual['previous_sha256'], expected['previous_sha256'])
            self.assertEqual(actual['request_sha256'], expected['request_sha256'])
            self.assertEqual(actual['seed'], expected['seed'])
            self.assertEqual(actual['references'], expected['references'])
            self.assertEqual(actual['transforms'], expected['transforms'])
            self.assertEqual(actual['review'], expected['review'])
            self.assertEqual(actual['output'], expected['outputs'][0])

        self.assertEqual(snapshot_tree(self.base), before)

    def test_changed_reference_reports_source_modified(self):
        self.record_sample_history()
        self.write_file('sources/base.txt', b'base-v2-changed')
        before = snapshot_tree(self.base)

        verify_result, verify_report = self.run_cli(
            'provenance', 'verify', '--ledger', str(self.ledger), '--root', str(self.root)
        )
        self.assertEqual(verify_result.returncode, 1, verify_result.stderr)
        self.assertEqual(verify_report['status'], 'SOURCE_MODIFIED')
        self.assertEqual(
            verify_report['changed']['references'],
            [
                {'sequence': 1, 'path': 'sources/base.txt'},
                {'sequence': 3, 'path': 'sources/base.txt'},
            ],
        )

        trace_result, trace_report = self.run_cli(
            'provenance', 'trace',
            '--ledger', str(self.ledger),
            '--root', str(self.root),
            '--output', 'exports/hero.bin',
        )
        self.assertEqual(trace_result.returncode, 1, trace_result.stderr)
        self.assertEqual(trace_report['status'], 'SOURCE_MODIFIED')
        self.assertEqual(trace_report['verification']['status'], 'SOURCE_MODIFIED')
        self.assertEqual([item['sequence'] for item in trace_report['revisions']], [1, 3])
        self.assertEqual(snapshot_tree(self.base), before)

    def test_replaced_output_reports_stale_artifact(self):
        self.record_sample_history()
        self.write_file('exports/hero.bin', b'hero-bytes-replaced')
        before = snapshot_tree(self.base)

        verify_result, verify_report = self.run_cli(
            'provenance', 'verify', '--ledger', str(self.ledger), '--root', str(self.root)
        )
        self.assertEqual(verify_result.returncode, 1, verify_result.stderr)
        self.assertEqual(verify_report['status'], 'STALE_ARTIFACT')
        self.assertEqual(
            verify_report['changed']['outputs'],
            [
                {'sequence': 1, 'path': 'exports/hero.bin'},
                {'sequence': 3, 'path': 'exports/hero.bin'},
            ],
        )

        trace_result, trace_report = self.run_cli(
            'provenance', 'trace',
            '--ledger', str(self.ledger),
            '--root', str(self.root),
            '--output', 'exports/hero.bin',
        )
        self.assertEqual(trace_result.returncode, 1, trace_result.stderr)
        self.assertEqual(trace_report['status'], 'STALE_ARTIFACT')
        self.assertEqual(trace_report['verification']['status'], 'STALE_ARTIFACT')
        self.assertEqual([item['sequence'] for item in trace_report['revisions']], [1, 3])
        self.assertEqual(snapshot_tree(self.base), before)

    def test_malformed_record_and_missing_ledger_report_invalid_record(self):
        self.record_sample_history()
        # Tamper with the stored review field so entry_sha256 no longer matches.
        raw_lines = self.ledger.read_text(encoding='ascii').splitlines()
        entry = json.loads(raw_lines[0])
        entry['review'] = {'status': 'tampered'}
        raw_lines[0] = json.dumps(entry, sort_keys=True, separators=(',', ':'))
        self.ledger.write_text('\n'.join(raw_lines) + '\n', encoding='ascii')
        before = snapshot_tree(self.base)

        verify_result, verify_report = self.run_cli(
            'provenance', 'verify', '--ledger', str(self.ledger), '--root', str(self.root)
        )
        self.assertEqual(verify_result.returncode, 1, verify_result.stderr)
        self.assertEqual(verify_report['status'], 'INVALID_RECORD')
        self.assertTrue(verify_report['reason'])

        trace_result, trace_report = self.run_cli(
            'provenance', 'trace',
            '--ledger', str(self.ledger),
            '--root', str(self.root),
            '--output', 'exports/hero.bin',
        )
        self.assertEqual(trace_result.returncode, 1, trace_result.stderr)
        self.assertEqual(trace_report['status'], 'INVALID_RECORD')
        self.assertEqual(trace_report['verification']['status'], 'INVALID_RECORD')
        self.assertEqual(trace_report['revisions'], [])
        self.assertTrue(trace_report['reason'])
        self.assertEqual(snapshot_tree(self.base), before)

        missing_ledger = self.base / 'does-not-exist.jsonl'
        missing_result, missing_report = self.run_cli(
            'provenance', 'verify', '--ledger', str(missing_ledger), '--root', str(self.root)
        )
        self.assertEqual(missing_result.returncode, 1, missing_result.stderr)
        self.assertEqual(missing_report['status'], 'INVALID_RECORD')

    def test_absent_output_path_distinguished_from_stale_and_invalid(self):
        self.record_sample_history()
        self.write_file('exports/hero.bin', b'hero-bytes-stale')
        before = snapshot_tree(self.base)

        trace_result, trace_report = self.run_cli(
            'provenance', 'trace',
            '--ledger', str(self.ledger),
            '--root', str(self.root),
            '--output', 'exports/absent.bin',
        )
        self.assertEqual(trace_result.returncode, 1, trace_result.stderr)
        self.assertEqual(trace_report['status'], 'OUTPUT_NOT_FOUND')
        self.assertEqual(trace_report['revisions'], [])
        self.assertEqual(trace_report['verification']['status'], 'STALE_ARTIFACT')
        self.assertEqual(
            trace_report['verification']['changed']['outputs'],
            [
                {'sequence': 1, 'path': 'exports/hero.bin'},
                {'sequence': 3, 'path': 'exports/hero.bin'},
            ],
        )

        bad_result, bad_report = self.run_cli(
            'provenance', 'trace',
            '--ledger', str(self.ledger),
            '--root', str(self.root),
            '--output', '../escape.bin',
        )
        self.assertEqual(bad_result.returncode, 1, bad_result.stderr)
        self.assertEqual(bad_report['status'], 'INVALID_OUTPUT_PATH')
        self.assertEqual(bad_report['error']['code'], 'RIG_PATH')
        self.assertEqual(snapshot_tree(self.base), before)

    def test_capabilities_lists_provenance_and_preserves_rubric_commands(self):
        result, report = self.run_cli('capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ('capabilities', 'validate', 'atlas', 'provenance'):
            self.assertIn(command, report['commands'])


if __name__ == '__main__':
    unittest.main()
