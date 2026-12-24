"""Keep SKILL.md's metadata, script table and support sections complete and true to the code."""

from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "SKILL.md").read_text(encoding="utf-8")
FRONTMATTER = re.match(r"---\n(.*?)\n---\n", TEXT, re.DOTALL).group(1)


def section(name):
    match = re.search(rf"^## {re.escape(name)}\n(.*?)(?=^## |\Z)", TEXT, re.DOTALL | re.MULTILINE)
    return match.group(1).strip() if match else ""


def rows(name):
    """Return a section's table cells without the header and separator rows."""
    lines = [line for line in section(name).splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


class SkillQuality(unittest.TestCase):
    def test_description_is_short_and_says_when_to_use_the_skill(self):
        description = re.search(r"^description: (.+)$", FRONTMATTER, re.MULTILINE).group(1)
        self.assertLessEqual(len(description), 200)
        self.assertRegex(description, r"\b[Uu]se\b")
        self.assertIn("Does not install or publish implicitly", description)

    def test_metadata_names_an_author_and_one_to_five_tags(self):
        metadata = re.search(r"^metadata:\n((?:  .+\n?)+)", FRONTMATTER, re.MULTILINE)
        self.assertIsNotNone(metadata)
        self.assertRegex(metadata.group(1), r"(?m)^  author: \S")
        tags = re.search(r"^  tags: \[(.+)\]$", metadata.group(1), re.MULTILINE)
        self.assertIsNotNone(tags)
        self.assertIn(len(tags.group(1).split(",")), range(1, 6))

    def test_support_sections_have_content(self):
        for name in ("Purpose", "Prerequisites", "Available Scripts", "Limitations", "Troubleshooting"):
            with self.subTest(section=name):
                self.assertTrue(section(name))

    def test_listed_scripts_run(self):
        table = rows("Available Scripts")
        self.assertTrue(table)
        for cell, _ in table:
            script = cell.strip("`")
            with self.subTest(script=script):
                self.assertTrue((ROOT / script).is_file())
                result = subprocess.run([sys.executable, str(ROOT / script), "--help"], cwd=ROOT,
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_troubleshooting_errors_exist_in_the_scripts(self):
        table = rows("Troubleshooting")
        self.assertTrue(table)
        source = "\n".join(path.read_text(encoding="utf-8") for path in sorted((ROOT / "scripts").glob("*.py")))
        for error, _, _ in table:
            for message in re.findall(r"`([^`]+)`", error):
                with self.subTest(message=message):
                    self.assertIn(message, source)


if __name__ == "__main__":
    unittest.main()
