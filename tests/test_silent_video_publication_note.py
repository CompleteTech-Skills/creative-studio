"""Keep the export guide candid about the unresolved publication window."""
from pathlib import Path
import unittest


class SilentVideoPublicationNote(unittest.TestCase):
    def test_guide_describes_current_gap_and_metadata_limits(self):
        guide = (Path(__file__).resolve().parents[1] / 'references' / 'silent-video.md').read_text()
        section = guide.split('### Finished movie publication gap', 1)[1].split('\n## ', 1)[0]
        for phrase in ('no final movie comparison', 'after the last comparison',
                       'memory mapping', 'file clock', '#417'):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, section)
