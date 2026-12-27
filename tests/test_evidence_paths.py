"""Exercise the CLI against synthetic commits in an isolated Git repository."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "check_evidence_paths.py"
RECEIPT = "tests/results/synthetic/receipt.log"
ACCOUNT = "synthetic-operator"
LINUX = "/home/" + ACCOUNT + "/artifact"
MACOS = "/Users/" + ACCOUNT + "/artifact"
ROOT_PATH = "/root" + "/" + "synthetic-artifact"
WINDOWS = "\\".join(("C:", "Users", ACCOUNT, "artifact"))


class EvidencePathGuard(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.repo = Path(temp_dir.name)
        self.git("init", "-q")
        self.git("config", "user.name", "Synthetic Test")
        self.git("config", "user.email", "synthetic@example.invalid")
        self.git("config", "core.autocrlf", "false")
        self.write(RECEIPT, f"historical {LINUX}\nresult: unchanged\n")
        self.base = self.commit("Historical receipt")

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.repo, check=True, capture_output=True, text=True,
        ).stdout.strip()

    def write(self, relative_path, content):
        path = self.repo / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())

    def commit(self, message):
        self.git("add", "--all")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def scan(self, *args, repo=None):
        return subprocess.run(
            [sys.executable, str(CHECK), *args], cwd=repo or self.repo,
            capture_output=True, text=True, check=False,
        )

    def test_rejects_added_local_paths_across_committed_files(self):
        escaped_windows = WINDOWS.replace("\\", "\\\\")
        variants = [LINUX, MACOS, ROOT_PATH, WINDOWS, escaped_windows, "file://" + LINUX]
        self.write("new evidence.log", "\n".join(f"++ {path}" for path in variants))
        self.write("docs/other.txt", f"receipt: {ROOT_PATH}\n")
        result = self.scan(self.base, self.commit("Add synthetic paths"))

        self.assertEqual(result.returncode, 1)
        for line_number in range(1, len(variants) + 1):
            self.assertIn(f"new evidence.log:{line_number}:", result.stderr)
        self.assertIn("docs/other.txt:1:", result.stderr)
        self.assertIn("<local-work-dir>/", result.stderr)
        self.assertNotIn("synthetic-", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_audit_fixtures_pass_added_line_guard(self):
        source = Path(__file__).with_name("test_repo_evidence_integrity.py")
        self.write("tests/" + source.name, source.read_text(encoding="utf-8"))
        result = self.scan(self.base, self.commit("Add evidence audit fixtures"))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unrelated_edit_in_historical_receipt_passes(self):
        self.write(RECEIPT, f"historical {LINUX}\nresult: updated\n")
        head = self.commit("Update unrelated line")
        result = self.scan(self.base, head)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")

    def test_uses_merge_base_on_diverged_branches(self):
        self.write(RECEIPT, "result: unchanged\n")
        target = self.commit("Remove synthetic path on target")
        self.git("checkout", "--detach", self.base)
        self.write("new.txt", "<local-work-dir>/artifact\nexamples" + MACOS + "\n")
        head = self.commit("Add allowed paths on proposed branch")

        self.assertEqual(self.scan(target, head).returncode, 0)

    def test_omits_sensitive_filename(self):
        self.write("home/" + ACCOUNT + "/new.txt", ROOT_PATH)
        result = self.scan(self.base, self.commit("Add a synthetic filename"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("changed file:1:", result.stderr)
        self.assertNotIn(ACCOUNT, result.stderr)

    def test_missing_commit_returns_error_without_echoing_input(self):
        result = self.scan("synthetic-missing-ref", "HEAD")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("synthetic-missing-ref", result.stderr)

    def test_tracked_scan_reports_old_lines_of_each_path_form(self):
        self.write(RECEIPT, f"kept\n{LINUX}\n")
        self.write("docs/mac.md", f"`{MACOS}`\n")
        self.write("windows.json", '{"path": "' + WINDOWS.replace("\\", "\\\\") + '"}\n')
        self.write("home/" + ACCOUNT + "/log.txt", ROOT_PATH)
        self.commit("Add synthetic paths")
        self.write("unrelated.txt", "clean\n")
        result = self.scan("--tracked", self.commit("Leave the old lines alone"))

        self.assertEqual(result.returncode, 1)
        for location in (RECEIPT + ":2:", "docs/mac.md:1:", "windows.json:1:", "tracked file:1:"):
            self.assertIn(location, result.stderr)
        self.assertEqual(result.stderr.count("absolute local path"), 4)
        self.assertNotIn("synthetic-", result.stderr)

    def test_tracked_scan_accepts_known_text_but_not_beside_a_local_path(self):
        self.git("config", "grep.column", "true")
        reviewer = "/root" + "/persistence"
        native = "/root" + "/native_texture_integrity/review_texture"
        blender = "/home" + "/blender/git/blender-v450/blender.git/source/creator/symbols_unix.map"
        flag = "build link flags:  -Wl,--version-script="
        allowed = [
            f'"id": "assistant:{reviewer}"', f"Reviewer: `{native}`", f"{flag}'{blender}'",
            '"executed_by": "assistant:' + "/root" + '/final_validation_current"',
            "<cache-dir>/tool", "<local-work-dir>/tool", "examples" + LINUX, "~/.cache/tool", "home/page",
        ]
        self.write(RECEIPT, "\n".join(allowed) + "\n")
        self.write("picture.bin", "\0" + LINUX)
        result = self.scan("--tracked", self.commit("Add allowed text"))
        self.assertEqual((result.returncode, result.stderr), (0, ""))

        rejected = [
            f"Reviewer: `{native}` {LINUX}", f"Reviewer: `{ROOT_PATH}`",
            f'"id": "assistant:{ROOT_PATH}"', f'"id": "assistant:{reviewer}/work"',
            f'"path": "assistant:{reviewer}"', f"map='{blender}'",
            f"{flag}'{blender}/work'", f"{flag}'{blender.split('blender-v450')[0]}work'",
        ]
        self.write(RECEIPT, "\n".join(rejected))
        result = self.scan("--tracked", self.commit("Add local paths"))
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr.count("absolute local path"), len(rejected))

    def test_tracked_scan_needs_one_commit(self):
        self.assertEqual(self.scan("--tracked", "synthetic-missing-ref").returncode, 2)
        self.assertEqual(self.scan("--tracked", "HEAD", self.base).returncode, 2)
        self.assertEqual(self.scan(self.base).returncode, 2)

    def assert_clean_checkout(self, root):
        if not (root / ".git").exists():
            self.skipTest("Tracked evidence scan requires a Git checkout")
        result = self.scan("--tracked", "HEAD", repo=root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def test_this_repository_has_no_local_paths(self):
        self.assert_clean_checkout(ROOT)

    def test_archive_inside_another_checkout_skips_only_the_repository_scan(self):
        archive = self.repo / "archive"
        archive.mkdir()
        with self.assertRaises(unittest.SkipTest):
            self.assert_clean_checkout(archive)

    def test_scan_runs_in_normal_shallow_and_linked_checkouts(self):
        with tempfile.TemporaryDirectory() as directory:
            shallow = Path(directory) / "shallow"
            linked = Path(directory) / "linked"
            self.git("clone", "--depth=1", self.repo.as_uri(), str(shallow))
            self.git("worktree", "add", "--detach", str(linked), "HEAD")
            for root in (self.repo, shallow, linked):
                with self.subTest(root=root.name), self.assertRaisesRegex(AssertionError, RECEIPT):
                    self.assert_clean_checkout(root)

    def test_checkout_failure_shows_all_locations_and_advice(self):
        names = [f"record-{i}.txt" for i in range(30)]
        for name in names:
            self.write(name, f"result\n{LINUX}\n")
        self.commit("Add many findings")
        with self.assertRaises(AssertionError) as failure:
            self.assert_clean_checkout(self.repo)
        message = str(failure.exception)
        for name in names:
            self.assertIn(f"{name}:2:", message)
        self.assertIn("Use <local-work-dir>/ or a repository-relative path.", message)
        self.assertNotIn(ACCOUNT, message)
