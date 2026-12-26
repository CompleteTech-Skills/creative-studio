"""Exercise the guard against synthetic files and commits in an isolated Git repository."""

import binascii
from contextlib import chdir, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile


CHECK = Path(__file__).resolve().parents[1] / "scripts" / "check_evidence_paths.py"
sys.path.insert(0, str(CHECK.parent))
import check_evidence_paths as guard


SYNTHETIC_NAMES = (b"faux-folder", b"mocked-build-evidence-cache")
RECEIPT = "tests/results/synthetic/receipt.log"
ACCOUNT = "synthetic-operator"
LINUX = "/home/" + ACCOUNT + "/artifact"
MACOS = "/Users/" + ACCOUNT + "/artifact"
ROOT = "/root" + "/" + "synthetic-artifact"
WINDOWS = "\\".join(("C:", "Users", ACCOUNT, "artifact"))
ROOT_DIR = CHECK.parent.parent
RESULTS = ROOT_DIR / "tests" / "results"
SANITIZATION = RESULTS / "evidence-path-sanitization-1185.json"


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

    def scan(self, base, head="HEAD"):
        return subprocess.run(
            [sys.executable, str(CHECK), base, head], cwd=self.repo,
            capture_output=True, text=True, check=False,
        )

    def scan_tracked(self, directory=None):
        digests = {name[:1]: {len(name): hashlib.sha256(name).digest()} for name in SYNTHETIC_NAMES}
        errors = io.StringIO()
        with chdir(self.repo if directory is None else directory), redirect_stderr(errors):
            with patch.object(guard, "FOLDER_DIGESTS", digests), patch.object(sys, "argv", [str(CHECK), "--tracked"]):
                status = guard.main()
        return status, errors.getvalue()

    def test_rejects_added_local_paths_across_committed_files(self):
        escaped_windows = WINDOWS.replace("\\", "\\\\")
        variants = [LINUX, MACOS, ROOT, WINDOWS, escaped_windows, "file://" + LINUX]
        self.write("new evidence.log", "\n".join(f"++ {path}" for path in variants))
        self.write("docs/other.txt", f"receipt: {ROOT}\n")
        result = self.scan(self.base, self.commit("Add synthetic paths"))

        self.assertEqual(result.returncode, 1)
        for line_number in range(1, len(variants) + 1):
            self.assertIn(f"new evidence.log:{line_number}:", result.stderr)
        self.assertIn("docs/other.txt:1:", result.stderr)
        self.assertIn("<local-work-dir>/", result.stderr)
        self.assertNotIn("synthetic-", result.stderr)
        self.assertEqual(result.stdout, "")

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
        self.write("home/" + ACCOUNT + "/new.txt", ROOT)
        result = self.scan(self.base, self.commit("Add a synthetic filename"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("changed file:1:", result.stderr)
        self.assertNotIn(ACCOUNT, result.stderr)

    def test_tracked_scan_rejects_names_without_disclosing_them(self):
        self.write("blob.bin", "clean")
        self.git("add", "blob.bin")
        for name in SYNTHETIC_NAMES:
            with self.subTest(length=len(name)):
                path = self.repo / "blob.bin"
                path.write_bytes(b"\x00prefix" + name + b"suffix")
                status, errors = self.scan_tracked()
                self.assertEqual(status, 1, errors)
                self.assertNotIn(name.decode(), errors)

    def test_fixtures_do_not_encode_restricted_names_in_hex(self):
        source = Path(__file__).read_bytes()
        for literal in re.findall(rb"""(?i)["']((?:[0-9a-f]{2})+)["']""", source):
            self.assertFalse(guard.contains_folder(binascii.unhexlify(literal)),
                             "Fixture source contains an encoded restricted name.")

    def test_tracked_scan_checks_compressed_members(self):
        name = SYNTHETIC_NAMES[0]
        with zipfile.ZipFile(self.repo / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", b"path/" + name)
        self.git("add", "evidence.zip")
        self.assertNotIn(name, (self.repo / "evidence.zip").read_bytes())
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name.decode(), errors)

    def test_tracked_scan_checks_zip_after_zero_padding(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "padded.zip"
        path.write_bytes(bytes(512))
        with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", b"path/" + name)
        self.git("add", path.name)
        self.assertNotIn(name, path.read_bytes())
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name.decode(), errors)

    def test_tracked_scan_checks_zip_after_nonempty_tar(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.tar"
        with tarfile.open(path, "w") as archive:
            archive.addfile(tarfile.TarInfo("metadata.txt"))
        with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", b"path/" + name)
        self.git("add", path.name)
        self.assertNotIn(name, path.read_bytes())
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name.decode(), errors)

    def test_tracked_scan_checks_all_zips_in_tar(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.tar"
        with tarfile.open(path, "w") as archive:
            for filename, content in (("first.zip", b"path/" + name), ("last.zip", b"clean")):
                payload = io.BytesIO()
                with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as nested:
                    nested.writestr("receipt.txt", content)
                member = tarfile.TarInfo(filename)
                member.size = payload.tell()
                payload.seek(0)
                archive.addfile(member, payload)

        self.git("add", path.name)
        self.assertNotIn(name, path.read_bytes())
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name.decode(), errors)

    def test_tracked_scan_checks_compressed_tar_link_targets(self):
        name = SYNTHETIC_NAMES[0].decode()
        for link_type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            with self.subTest(link_type=link_type):
                with tarfile.open(self.repo / "evidence.tar.gz", "w:gz") as archive:
                    link = tarfile.TarInfo("receipt.txt")
                    link.type = link_type
                    link.linkname = f"{name}/missing.txt"
                    archive.addfile(link)
                self.git("add", "evidence.tar.gz")
                status, errors = self.scan_tracked()
                self.assertEqual(status, 1, errors)
                self.assertNotIn(name, errors)

    def test_tracked_scan_uses_symlink_target_text_for_dangling_link(self):
        self.git("config", "core.symlinks", "true")
        link = self.repo / "receipt-link"
        try:
            link.symlink_to("missing.txt")
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"Symlink creation unavailable: {exc}")
        self.git("add", "receipt-link")
        self.assertEqual(self.scan_tracked(), (0, ""))

        name = SYNTHETIC_NAMES[0].decode()
        link.unlink()
        link.symlink_to(f"{name}/missing.txt")
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name, errors)

    def test_tracked_scan_checks_plain_file_symlink_checkout(self):
        self.git("config", "core.symlinks", "false")
        name = SYNTHETIC_NAMES[0].decode()
        target = f"{name}/missing.txt"
        self.write("receipt-link", target)
        oid = self.git("hash-object", "-w", "receipt-link")
        self.git("update-index", "--add", "--cacheinfo", f"120000,{oid},receipt-link")
        self.git("checkout-index", "--force", "receipt-link")
        self.assertFalse((self.repo / "receipt-link").is_symlink())
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name, errors)

    def test_tracked_scan_checks_whole_checkout_from_subdirectory(self):
        self.write("root-receipt.txt", SYNTHETIC_NAMES[0].decode())
        self.git("add", "root-receipt.txt")
        status, errors = self.scan_tracked(self.repo / "tests")
        self.assertEqual(status, 1, errors)

    def test_tracked_scan_checks_submodule_name_without_opening_it(self):
        name = SYNTHETIC_NAMES[0].decode()
        self.git("update-index", "--add", "--cacheinfo", f"160000,{self.base},clean-module")
        self.assertEqual(self.scan_tracked(), (0, ""))
        self.git("update-index", "--add", "--cacheinfo", f"160000,{self.base},{name}")
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name, errors)

    def test_tracked_scan_accepts_clean_repository(self):
        result = subprocess.run([sys.executable, str(CHECK), "--tracked"], cwd=self.repo,
                                capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_commit_returns_error_without_echoing_input(self):
        result = self.scan("synthetic-missing-ref")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("synthetic-missing-ref", result.stderr)


class SanitizedEvidenceBindings(unittest.TestCase):
    def setUp(self):
        receipt = self.load_json(SANITIZATION)
        self.base = receipt["base_commit"]
        self.receipt_files = {item["path"]: item for item in receipt["files"]}

    def load_json(self, path):
        return json.loads(path.read_bytes())

    def assert_binding(self, record, path, digest, original):
        relative = path.relative_to(ROOT_DIR).as_posix()
        data = path.read_bytes()
        actual_digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(digest, actual_digest, relative)
        self.assertEqual(record["sanitization_receipt"], SANITIZATION.relative_to(ROOT_DIR).as_posix())
        entry = self.receipt_files[relative]
        self.assertEqual((entry["after_sha256"], entry["after_bytes"]), (actual_digest, len(data)))
        self.assertEqual(original, {"commit": self.base, "sha256": entry["before_sha256"]})

    def test_sanitization_receipt_matches_git_snapshots(self):
        if not (ROOT_DIR / ".git").exists():
            self.skipTest("Receipt verification requires Git history")

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=ROOT_DIR)

        if git("rev-parse", "--is-shallow-repository").strip() == b"true":
            self.skipTest("Receipt verification requires full history")

        # Later changes to source files must not invalidate historical evidence.
        receipt_path = SANITIZATION.relative_to(ROOT_DIR).as_posix()
        revision = git("log", "-1", "--format=%H", "--", receipt_path).decode().strip()
        for entry in self.load_json(SANITIZATION)["files"]:
            for side, commit in (("before", self.base), ("after", revision)):
                with self.subTest(path=entry["path"], side=side):
                    data = git("cat-file", "blob", f"{commit}:{entry['path']}")
                    self.assertEqual(
                        (entry[f"{side}_bytes"], entry[f"{side}_sha256"]),
                        (len(data), hashlib.sha256(data).hexdigest()),
                    )

    def test_relocation_record_verifies_each_retained_file(self):
        path = RESULTS / "scene3d-service-20261024/final-integration-823/independent/native-evidence-relocation.json"
        record = self.load_json(path)
        for entry in record["files"]:
            with self.subTest(path=entry["relocated"]):
                evidence = ROOT_DIR / entry["relocated"]
                if entry["relocated"].endswith("/blender-reopen/blender.json"):
                    self.assert_binding(record, evidence, entry["sha256"], entry.get("original_evidence"))
                else:
                    self.assertEqual(entry["sha256"], hashlib.sha256(evidence.read_bytes()).hexdigest())

    def test_historical_physics_index_binds_every_archived_file(self):
        folder = RESULTS / "physics-backends-20261024"
        index = folder / "historical-index.json"
        record = self.load_json(index)
        archive = folder / "historical-acf0531"
        self.assertEqual(ROOT_DIR / record["archive_prefix"], archive)
        self.assertEqual(set(record["files"]), {
            path.relative_to(archive).as_posix() for path in archive.rglob("*") if path.is_file()
        })
        for name, entry in record["files"].items():
            with self.subTest(path=name):
                path = archive / name
                data = path.read_bytes()
                self.assertEqual(entry["bytes"], len(data))
                self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
                change = self.receipt_files.get(path.relative_to(ROOT_DIR).as_posix())
                if change:
                    self.assertEqual(entry["original_evidence"], {
                        "commit": self.base, "sha256": change["before_sha256"], "bytes": change["before_bytes"],
                    })
                    self.assertEqual((entry["sha256"], entry["bytes"]),
                                     (change["after_sha256"], change["after_bytes"]))
                else:
                    self.assertNotIn("original_evidence", entry)
        self.assertIs(record["original_bytes_unchanged"], False)
        self.assertEqual(record["sanitization_receipt"], SANITIZATION.relative_to(ROOT_DIR).as_posix())
        for path in (index, folder / "README.md"):
            with self.subTest(path=path.name):
                entry = self.receipt_files[path.relative_to(ROOT_DIR).as_posix()]
                data = path.read_bytes()
                self.assertEqual((entry["after_sha256"], entry["after_bytes"]),
                                 (hashlib.sha256(data).hexdigest(), len(data)))

    def test_pybullet_acceptance_binds_adjacent_manifest(self):
        physics = RESULTS / "physics-backends-20261024"
        for folder in (physics, physics / "historical-acf0531"):
            with self.subTest(folder=folder.name):
                demo = folder / "pybullet-demo"
                record = self.load_json(demo / "acceptance.json")
                self.assert_binding(record, demo / "cache/cache.json", record["cache_manifest_sha256"],
                                    record.get("original_cache_manifest"))

    def test_physics_validation_binds_retained_logs(self):
        physics = RESULTS / "physics-backends-20261024"
        index = self.load_json(physics / "historical-index.json")
        original = ROOT_DIR / index["original_prefix"]
        self.assertEqual(original, physics)
        for folder in (original, ROOT_DIR / index["archive_prefix"]):
            record = self.load_json(folder / "validation.json")
            results = record["results"]
            self.assertEqual(len(results), 19)
            self.assertCountEqual((item["name"] for item in results),
                                  (path.stem for path in folder.glob("*.log")))
            for item in results:
                name = item["name"]
                with self.subTest(folder=folder.name, log=name):
                    relative = (ROOT_DIR / item["log"]).relative_to(original)
                    log = folder / relative
                    self.assertEqual(log, folder / f"{name}.log")
                    data = log.read_bytes()
                    self.assertEqual(item["bytes"], len(data))
                    if name in ("blender-probe", "pybullet-probe"):
                        self.assert_binding(record, log, item["sha256"], item.get("original_log"))
                    else:
                        self.assertEqual(item["sha256"], hashlib.sha256(data).hexdigest())

    def test_scene_receipt_binds_retained_review_records(self):
        scene = RESULTS / "scene3d-service-20261024/final-integration-823"
        record = self.load_json(scene / "receipt.json")
        relocation = self.load_json(scene / "independent/native-evidence-relocation.json")
        relocated = {item["original"]: item["relocated"] for item in relocation["files"]}
        self.assertEqual(len(record["stored_evidence"]), 27)
        for name, entry in record["stored_evidence"].items():
            with self.subTest(name=name):
                original = (scene / name).relative_to(ROOT_DIR).as_posix()
                relative = relocated.get(original, original)
                path = ROOT_DIR / relative
                self.assertEqual(entry["bytes"], path.stat().st_size)
                if relative in self.receipt_files:
                    self.assert_binding(record, path, entry["sha256"], entry.get("original_evidence"))
                else:
                    self.assertEqual(entry["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_native_texture_verification_binds_retained_input_inventory(self):
        texture = RESULTS / "native-texture-integrity-20261024"
        inventory = texture / "png-corrected-frozen-inputs.json"
        for name in ("png-corrected-verification.json", "verification.json"):
            with self.subTest(name=name):
                record = self.load_json(texture / name)
                entry = record["artifacts"][inventory.relative_to(ROOT_DIR).as_posix()]
                self.assert_binding(record, inventory, entry["sha256"], entry.get("original_evidence"))
        artifact = texture / "png-corrected-verification.json"
        record = self.load_json(texture / "verification.json")
        entry = record["artifacts"][artifact.relative_to(ROOT_DIR).as_posix()]
        self.assert_binding(record, artifact, entry["sha256"], entry.get("original_evidence"))
        self.assertEqual(entry["bytes"], artifact.stat().st_size)

    def test_physics_provenance_binds_retained_crlf_summary(self):
        folder = RESULTS / "physics-contracts-20261024/provenance-integration"
        record = self.load_json(folder / "verification.json")
        self.assert_binding(record, folder / record["crlf_summary"], record["crlf_summary_sha256"],
                            record.get("original_crlf_summary"))
