"""Keep the export guide candid about the unresolved publication window."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch


class SilentVideoPublicationNote(unittest.TestCase):
    def test_guide_can_be_read_with_cp932_default(self):
        original_open = io.open

        def cp932_default(file, mode='r', buffering=-1, encoding=None,
                          errors=None, newline=None, closefd=True, opener=None):
            if encoding in (None, 'locale'):
                encoding = 'cp932'
            return original_open(file, mode, buffering, encoding, errors,
                                 newline, closefd, opener)

        with patch('io.open', side_effect=cp932_default):
            self.test_guide_describes_current_gap_and_metadata_limits()

    def test_guide_describes_current_gap_and_metadata_limits(self):
        guide = (Path(__file__).resolve().parents[1] / 'references' / 'silent-video.md').read_text(encoding='utf-8')
        section = guide.split('### Finished movie publication gap', 1)[1].split('\n## ', 1)[0]
        for phrase in ('no final movie comparison', 'after the last comparison',
                       'memory mapping', 'file clock', '#417'):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, section)
