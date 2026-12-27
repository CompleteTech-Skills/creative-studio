"""Keep recorded scanner exceptions exact, and keep the fixed false positives fixed."""
from datetime import date
import hashlib
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
WAIVERS = ROOT / 'pii-waivers.yaml'
NOTICE = 'examples/production-pilot/audio/original/flite-package-copyright.txt'
FIELDS = ['id', 'category', 'file', 'line', 'evidence_sha256', 'reason', 'owner', 'created', 'expires']
# Simplified from the scanners' own email, home-path and generic-api-key rules.
EMAIL = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
EMAIL_EXCEPTIONS = ('opyright', 'icense', 'LICENSE', '(c)', 'Authors', '://')
HOME_PATH = re.compile(r'/[Uu]sers/[^/\s]+/')
GENERIC_KEY = re.compile(r'''key[\w.-]{0,20}\s*=\s*[\w.=-]{10,150}(?:['"\s;]|$)''', re.IGNORECASE)


def lines(path):
    return (ROOT / path).read_bytes().decode('utf-8').replace('\r\n', '\n').split('\n')


def waivers():
    """Read the flat waiver list without adding a YAML dependency."""
    entries = WAIVERS.read_text(encoding='utf-8').split('waivers:\n', 1)[1].split('  - ')[1:]
    return [dict(row.strip().split(': ', 1) for row in entry.splitlines()) for entry in entries]


def emails(path):
    """Yield each address the scanner reports: the first on a line without an attribution word."""
    for number, line in enumerate(lines(path), 1):
        match = EMAIL.search(line)
        if match and not any(word in line for word in EMAIL_EXCEPTIONS):
            yield number, hashlib.sha256(f'emails\0{match.group().casefold()}'.encode()).hexdigest()


class ScannerExceptions(unittest.TestCase):
    def test_waivers_cover_exactly_the_notice_addresses(self):
        entries = waivers()
        self.assertEqual({entry['file'] for entry in entries}, {NOTICE})
        self.assertEqual([(int(entry['line']), entry['evidence_sha256']) for entry in entries], list(emails(NOTICE)))

    def test_waivers_are_complete_and_expire_within_a_year(self):
        entries = waivers()
        self.assertEqual(len({entry['id'] for entry in entries}), len(entries))
        for entry in entries:
            with self.subTest(entry['id']):
                self.assertEqual(list(entry), FIELDS)
                self.assertEqual(entry['category'], 'emails')
                window = date.fromisoformat(entry['expires']) - date.fromisoformat(entry['created'])
                self.assertTrue(0 < window.days <= 366)

    def test_gitleaks_ignore_names_only_the_audit_line(self):
        entries = [row for row in lines('.gitleaksignore') if row and not row.startswith('#')]
        self.assertEqual(entries, ['docs/audits/2026-10-24/parents-16-18-audit.md:generic-api-key:53'])
        path, _, number = entries[0].rsplit(':', 2)
        # Gitleaks ignores the whole line, so pin its text: a key added there would go unreported.
        digest = hashlib.sha256(lines(path)[int(number) - 1].encode()).hexdigest()
        self.assertEqual(digest, '85f9ec4537a0d043e8d1e7553cceeb1d0c981063979fd0e30d2100ef2bfa361d')

    def test_fixed_sources_do_not_look_like_personal_data_or_keys(self):
        for path in ('scripts/rig_blender_worker.py', 'tests/test_model3d_coordinates.py'):
            with self.subTest(path):
                self.assertEqual(list(emails(path)), [])
        found = [n for n, line in enumerate(lines('docs/audits/2026-10-24/pr-ledger.json'), 1) if HOME_PATH.search(line)]
        self.assertEqual(found, [])
        found = [n for n, line in enumerate(lines('scripts/decomposition_cli.py'), 1) if GENERIC_KEY.search(line)]
        self.assertEqual(found, [])


if __name__ == '__main__':
    unittest.main()
