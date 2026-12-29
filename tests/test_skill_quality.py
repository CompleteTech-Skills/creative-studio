"""Keep SKILL.md's metadata, script table and support sections complete and true to the code."""

from pathlib import Path
import re
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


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


def run_without(package, code):
    """Run code from scripts/ in a fresh interpreter in which `package` cannot be imported."""
    blocker = (
        "import importlib.abc, sys\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        f"        if name.split('.')[0] == {package!r}:\n"
        f"            raise ModuleNotFoundError(\"No module named '{package}'\", name={package!r})\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n")
    return subprocess.run([sys.executable, "-c", blocker + code], cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


def troubleshooting_row(code):
    matches = [row for row in rows("Troubleshooting") if f"`{code}`" in row[0]]
    return matches[0] if len(matches) == 1 else None


class SkillQuality(unittest.TestCase):
    def test_description_is_short_and_says_when_to_use_the_skill(self):
        description = re.search(r"^description: (.+)$", FRONTMATTER, re.MULTILINE).group(1)
        self.assertLessEqual(len(description), 150)
        self.assertRegex(description[:57], r"\b[Uu]se\b.*\b2D\b.*\b3D\b")
        self.assertIn("Does not install or publish implicitly", description)

    def test_description_covers_supported_uses(self):
        description = re.search(r"^description: (.+)$", FRONTMATTER, re.MULTILINE).group(1)
        for use in ("import", "decompose", "rig", "animate", "review", "Codex pets",
                    "pictograms", "stimuli", "cursors", "craft grids"):
            with self.subTest(use=use):
                self.assertIn(use, description)

    def test_optional_run_script_examples_match_working_cli_commands(self):
        examples = section("Available Scripts").partition("### Examples")[2]
        self.assertIn("If your harness provides `run_script`", examples)
        for script, args in (("scripts/doctor.py", []), ("scripts/hatch.py", ["styles", "--search", "ink"])):
            with self.subTest(script=script):
                self.assertIn(f'run_script("{script}", {json.dumps(args)})', examples)
                self.assertIn("`python " + " ".join([script, *args]) + "`", examples)
                result = subprocess.run([sys.executable, script, *args], cwd=ROOT,
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
                self.assertTrue(result.stdout.strip())

    def test_setup_guidance_covers_dependency_diagnostics(self):
        prerequisites = section("Prerequisites")
        self.assertIn("Python 3.10+", prerequisites)
        self.assertIn("Python 3.11+", prerequisites)
        self.assertIn("requirements-rig.txt", prerequisites)
        self.assertIn("python scripts/hatch.py rig doctor", prerequisites)
        self.assertIn("python scripts/doctor.py", section("Available Scripts"))
        self.assertIn("No module named 'PIL'", section("Troubleshooting"))
        result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/doctor.py")],
                                cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertIn("Pillow is missing", result.stdout)

    def test_only_scene_editor_may_lack_numpy(self):
        def check(script, stderr, code=1):
            result = subprocess.CompletedProcess([], code, stdout="", stderr=stderr)
            with patch(__name__ + ".rows", return_value=[[f"`{script}`", ""]]), \
                 patch(__name__ + ".subprocess.run", return_value=result):
                SkillQuality("test_listed_scripts_run").test_listed_scripts_run()

        missing_numpy = "Traceback (most recent call last):\nModuleNotFoundError: No module named 'numpy'\n"
        check("scripts/scene3d_edit.py", missing_numpy)
        for script, stderr in (("scripts/hatch.py", missing_numpy),
                               ("scripts/production.py", missing_numpy),
                               ("scripts/model3d.py", missing_numpy),
                               ("scripts/scene3d_edit.py", "ModuleNotFoundError: No module named 'other'\n"),
                               ("scripts/scene3d_edit.py", "ValueError: numpy\n")):
            with self.subTest(script=script, stderr=stderr):
                with self.assertRaises(AssertionError):
                    check(script, stderr)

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

    def test_entry_point_stays_within_budget_and_preserves_moved_operational_guidance(self):
        size = len(TEXT.encode("utf-16-le")) // 2
        self.assertLess(size, 15_000)
        recovery = section("Recovery and operational scope")
        self.assertIn("](references/portability-and-operations.md)", recovery)
        guide = (ROOT / "references/portability-and-operations.md").read_text(encoding="utf-8")
        for expected in (
            "keep a single manifest owner",
            "Never shut down or terminate WSL",
            "live integration are different outcomes",
            "Removing files cannot remove image payloads already embedded in a conversation",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, guide)

    def test_merged_reference_links_and_condensed_guides_stay_intact(self):
        for marker in ("<<<<<<<", "=======", ">>>>>>>"):
            self.assertNotIn(marker, TEXT)
        size = len(TEXT.encode("utf-16-le")) // 2
        self.assertLess(size, 15_000)
        reference_map = section("Reference map")
        for expected in (
            "](references/vfx2d-bubbles.md)",
            "](references/decomposition-analysis.md)",
            "](references/decomposition-integration-validation.md)",
            "](references/vector-rig2d-contracts.md)",
            "scripts/vector_rig2d.py validate --file",
            "](references/portability-and-operations.md)",
            "delegation, cleanup",
            "](references/rig-2d-bridge.md)",
            "](references/silent-video.md)",
        ):
            with self.subTest(reference_map=expected):
                self.assertIn(expected, reference_map)
        foundations = section("3D document foundations")
        for expected in ("](references/3d-animation-poses.md)", "](references/model3d/ply.md)"):
            with self.subTest(foundations=expected):
                self.assertIn(expected, foundations)
        for guide, snippets in (
            ("references/rig-workflow.md", (
                "Canonical coordinates are right-handed, +Y up, +Z forward, meters, XYZW quaternions and seconds.",
                "Never fabricate visual approval from successful numerical tests.",
            )),
            ("references/state-selection.md", (
                "Never build or generate the Complete Character Studio as one atlas.",
                "Expanded profiles are custom exports; they do not extend Codex's fixed nine rows.",
            )),
            ("references/style-selection.md", (
                "pet_request.json.resolved_style",
                "do not restyle it or label it generated because a preset was requested.",
            )),
            ("references/cast-production.md", (
                "Browser timing is a preview; offline masters are authoritative.",
                "metrics and synthetic receipts cannot stand in for production artwork review.",
            )),
        ):
            content = (ROOT / guide).read_text(encoding="utf-8")
            for snippet in snippets:
                with self.subTest(guide=guide, snippet=snippet):
                    self.assertIn(snippet, content)

    def test_entry_point_does_not_grow_past_main_and_keeps_execution_guidance(self):
        # Main's entry point at integration was 14,978 bytes.
        self.assertLessEqual(len(TEXT.encode("utf-8")), 14_978)
        execution = section("Execute and preserve evidence")
        self.assertIn("](references/workflow.md#execution-and-evidence-checklist)", execution)
        guide = (ROOT / "references/workflow.md").read_text(encoding="utf-8")
        for detail in ("Keep inferred brand guidance separate, attributed and subordinate",
                       "Keep the existing claim/token until its output is ingested",
                       "never disable validation globally", "warning-specific notes",
                       "exact output locations separately from integration status"):
            with self.subTest(detail=detail):
                self.assertIn(detail, guide)

    def test_listed_scripts_run(self):
        table = rows("Available Scripts")
        self.assertTrue(table)
        for cell, _ in table:
            script = cell.strip("`")
            with self.subTest(script=script):
                self.assertTrue((ROOT / script).is_file())
                result = subprocess.run([sys.executable, str(ROOT / script), "--help"], cwd=ROOT,
                                        capture_output=True, text=True, timeout=60)
                # The delivery environment omits the scene editor's optional NumPy dependency.
                missing_numpy = (script == "scripts/scene3d_edit.py" and result.returncode != 0
                                 and result.stderr.rstrip().endswith(
                                     "ModuleNotFoundError: No module named 'numpy'"))
                if not missing_numpy:
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_numpy_error_matches_the_troubleshooting_row(self):
        with tempfile.TemporaryDirectory() as run_dir:
            result = run_without("numpy", "import hatch\nsys.argv = ['hatch.py', 'rig', 'import', "
                                 f"'--model', 'm.glb', '--run-dir', {run_dir!r}]\nhatch.main()")
        self.assertEqual(result.returncode, 1, result.stderr)
        error = json.loads(result.stdout)["error"]
        row = troubleshooting_row(error["code"])
        self.assertIsNotNone(row, f"{error['code']} is not in the Troubleshooting table")
        self.assertIn(error["message"], row[0])
        self.assertIn("NumPy", row[1])

    def test_missing_jsonschema_error_matches_the_troubleshooting_row(self):
        result = run_without("jsonschema", "import json, rig_contracts\n"
                             "try:\n    rig_contracts.validate_contract({}, 'rig')\n"
                             "except rig_contracts.RigError as exc:\n    print(json.dumps(exc.report))")
        self.assertEqual(result.returncode, 0, result.stderr)
        error = json.loads(result.stdout)
        row = troubleshooting_row(error["code"])
        self.assertIsNotNone(row, f"{error['code']} is not in the Troubleshooting table")
        self.assertIn("jsonschema", row[1])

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
