"""Exercise the guard against synthetic files and commits in an isolated Git repository."""

import binascii
import bz2
from contextlib import chdir, redirect_stderr
import gzip
import hashlib
import io
from itertools import product
import json
import lzma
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
XZ_BZIP2_COMPRESSORS = (("xz", lzma.compress), ("bzip2", bz2.compress))
RECEIPT = "tests/results/synthetic/receipt.log"
ACCOUNT = "synthetic-operator"
LINUX = "/home/" + ACCOUNT + "/artifact"
MACOS = "/Users/" + ACCOUNT + "/artifact"
ROOT_PATH = "/root" + "/" + "synthetic-artifact"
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

    def scan(self, *args, repo=None):
        return subprocess.run(
            [sys.executable, str(CHECK), *args], cwd=repo or self.repo,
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

    def assert_archive_rejected(self, path, name):
        self.git("add", path.name)
        self.assertNotIn(name, path.read_bytes())
        status, errors = self.scan_tracked()
        self.assertEqual(status, 1, errors)
        self.assertNotIn(name.decode(), errors)

    def test_tracked_scan_checks_compressed_members(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", b"path/" + name)
        self.assert_archive_rejected(path, name)

    def test_local_path_reports_hide_restricted_filenames(self):
        name = SYNTHETIC_NAMES[0]
        self.write(name.decode() + "/receipt.txt", LINUX)
        head = self.commit("Add a synthetic receipt")
        errors = io.StringIO()
        digests = {name[:1]: {len(name): hashlib.sha256(name).digest()}}
        with chdir(self.repo), redirect_stderr(errors), patch.object(guard, "FOLDER_DIGESTS", digests):
            for args in ((self.base, head), ("--tracked", head)):
                with patch.object(sys, "argv", [str(CHECK), *args]):
                    self.assertEqual(guard.main(), 1)
        self.assertIn("changed file:1:", errors.getvalue())
        self.assertIn("tracked file:1:", errors.getvalue())
        self.assertNotIn(name.decode(), errors.getvalue())

    def test_tracked_scan_checks_zip_payload_with_directory_name(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("record/", name)
        self.assert_archive_rejected(path, name)

    def test_tracked_scan_checks_all_gzip_members_and_combined_stream(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.gz"
        payloads = []
        for content in (name, b"clean"):
            payload = io.BytesIO()
            with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("receipt.txt", content)
            payloads.append(payload.getvalue())
        for parts in (payloads, (name[:5], name[5:])):
            with self.subTest(size=len(parts[0])):
                path.write_bytes(b"".join(gzip.compress(part) for part in parts))
                self.assert_archive_rejected(path, name)

    def test_nested_member_in_gap_between_tars(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w") as archive:
            archive.addfile(tarfile.TarInfo("clean.txt"))
        middle = gzip.compress(name * 100).ljust(512, b"\0")
        for codec, compress in (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            with self.subTest(codec=codec):
                clean = compress(payload.getvalue())
                path.write_bytes(clean + compress(middle) + clean)
                self.assert_archive_rejected(path, name)

    def test_nested_member_in_tar_file_padding(self):
        path = self.repo / "evidence.gz"
        name = SYNTHETIC_NAMES[0]
        member = tarfile.TarInfo("clean.txt")
        member.size = 1
        header_and_data = member.tobuf() + b"x"
        padding = gzip.compress(name * 100).ljust(511, b"\0")
        path.write_bytes(gzip.compress(header_and_data) + gzip.compress(padding) + gzip.compress(bytes(1024)))
        self.assert_archive_rejected(path, name)

    def test_nested_member_inside_prefixed_tar_file(self):
        path = self.repo / "evidence.gz"
        name = SYNTHETIC_NAMES[0]
        for codec, compress in (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            with self.subTest(codec=codec):
                receipt = compress(name * 100)
                prefix = b"plain note"
                member = tarfile.TarInfo("receipt")
                member.size = len(prefix) + len(receipt)
                parts = (member.tobuf() + prefix, receipt, bytes(1536 - member.size))
                path.write_bytes(b"".join(gzip.compress(part) for part in parts))
                self.assert_archive_rejected(path, name)

    def test_nested_member_run_before_note(self):
        path = self.repo / "evidence.xz"
        name = SYNTHETIC_NAMES[0]
        for codec, compress in (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            for prefix in (b"", b"leading note"):
                with self.subTest(codec=codec, prefix=prefix):
                    parts = (prefix, compress(name[:5]), compress(name[5:]), b"plain note")
                    path.write_bytes(b"".join(lzma.compress(part) for part in parts))
                    self.assert_archive_rejected(path, name)

    def test_nested_member_split_after_note(self):
        path = self.repo / "evidence.xz"
        for codec, compress in (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            for truncated in (False, True):
                with self.subTest(codec=codec, truncated=truncated):
                    receipt = compress(b"clean receipt")
                    if truncated:
                        receipt = receipt[:-1]
                    split = len(receipt) // 2
                    parts = (b"plain note", receipt[:split], receipt[split:], b"end note")
                    path.write_bytes(b"".join(lzma.compress(part) for part in parts))
                    self.git("add", path.name)
                    expected = (2, "Tracked evidence scan could not complete.\n") if truncated else (0, "")
                    self.assertEqual(self.scan_tracked(), expected)

    def test_nested_member_tar_after_bzip2(self):
        path = self.repo / "evidence.xz"
        tar = tarfile.TarInfo("BZh1-notes.txt").tobuf() + bytes(1024)
        path.write_bytes(lzma.compress(bz2.compress(b"clean")) + lzma.compress(tar))
        self.git("add", path.name)
        self.assertEqual(self.scan_tracked(), (0, ""))

    def test_nested_member_split_tar_filename(self):
        path = self.repo / "evidence.gz"
        data = tarfile.TarInfo("prefixBZh1-notes.txt").tobuf() + bytes(1024)
        path.write_bytes(gzip.compress(data[:6]) + gzip.compress(data[6:]))
        self.git("add", path.name)
        self.assertEqual(self.scan_tracked(), (0, ""))

    def test_nested_member_split_zip_entry(self):
        path = self.repo / "evidence.gz"
        name = SYNTHETIC_NAMES[0]
        for restricted in (False, True):
            payload = io.BytesIO()
            with zipfile.ZipFile(payload, "w", zipfile.ZIP_BZIP2) as archive:
                archive.writestr("prefixBZh1-notes.txt", name * 100 if restricted else b"clean")
            data = payload.getvalue()
            self.assertNotIn(name, data)
            for split in (data.index(b"BZh9"), data.index(b"BZh1"), data.rindex(b"BZh1")):
                with self.subTest(restricted=restricted, split=split):
                    parts = (data[:split], data[split:-10], data[-10:])
                    path.write_bytes(b"".join(gzip.compress(part) for part in parts))
                    self.git("add", path.name)
                    expected = (1, "Tracked file contains a restricted folder name.\n") if restricted else (0, "")
                    self.assertEqual(self.scan_tracked(), expected)

    def test_nested_member_split_zip_independent_stream(self):
        path = self.repo / "evidence.gz"
        name = SYNTHETIC_NAMES[0]
        nested = io.BytesIO()
        with zipfile.ZipFile(nested, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", name * 100)
        locations = ("before", "gap", "prefixed gap", "stored", "extra", "comment", "after")
        for location, receipt in product(locations, (bz2.compress(name * 100), nested.getvalue())):
            with self.subTest(location=location, magic=receipt[:2]):
                payload = io.BytesIO()
                with zipfile.ZipFile(payload, "w") as archive:
                    archive.writestr("first", b"clean", zipfile.ZIP_BZIP2)
                    if location in ("gap", "prefixed gap"):
                        # Preserve the gap when ZipFile seeks to write the next entry.
                        payload.write(receipt)
                        archive.start_dir = payload.tell()
                    if location == "comment":
                        archive.getinfo("first").comment = receipt
                    second = zipfile.ZipInfo("second")
                    if location == "extra":
                        second.extra = b"XY" + len(receipt).to_bytes(2, "little") + receipt
                    archive.writestr(second, b"note" + (receipt if location == "stored" else b""))
                data = payload.getvalue()
                split = data.index(b"BZh9")
                parts = [data[:split], data[split:]]
                if location == "before":
                    parts.insert(0, receipt)
                elif location == "after":
                    parts.append(receipt)
                else:
                    pos = data.index(receipt)
                    middle = [receipt]
                    if location == "prefixed gap":
                        parts.insert(0, b"prefix")
                        middle = [receipt[:-10], receipt[-10:]]
                    parts[-1:] = [data[split:pos], *middle, data[pos + len(receipt):]]
                self.assertNotIn(name, b"".join(parts))
                path.write_bytes(b"".join(gzip.compress(part) for part in parts))
                self.assertNotIn(name, path.read_bytes())
                self.git("add", path.name)
                self.assertEqual(self.scan_tracked(), (1, "Tracked file contains a restricted folder name.\n"))

    def test_tracked_scan_ignores_isolated_zip_ends(self):
        path = self.repo / "evidence.bin"
        signature = zipfile.stringEndArchive + b"A" * 18
        note = b"x" * 70000
        cases = (
            ("long suffix", signature + note),
            ("two signatures", b"prefix" + signature + note + signature),
            ("no room for filename", zipfile.stringFileHeader + b"A" * 30 + signature + note),
            ("zero size", zipfile.stringEndArchive + bytes(12) + b"A" * 6),
        )
        for codec, compress in (("raw", bytes), ("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            for case, data in cases:
                with self.subTest(codec=codec, case=case):
                    path.write_bytes(compress(data))
                    self.git("add", path.name)
                    self.assertEqual(self.scan_tracked(), (0, ""))

    def test_tracked_scan_reports_damaged_zip_before_long_suffix(self):
        path = self.repo / "evidence.bin"
        data = self.receipt_zip(b"clean")
        directory = data.index(zipfile.stringCentralDir)
        end = data.index(zipfile.stringEndArchive)
        zero_size = data[:end + 12] + bytes(4) + data[end + 16:]
        cases = (
            ("missing local header", data[directory:]),
            ("missing directory", data[:directory] + data[end:]),
            ("zero directory size", zero_size),
            ("zero size and missing local header", zero_size[directory:]),
        )
        for codec, compress in (("raw", bytes), ("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            for case, payload in cases:
                with self.subTest(codec=codec, case=case):
                    path.write_bytes(compress(payload + b"x" * 70000))
                    self.git("add", path.name)
                    self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_tracked_scan_ignores_incidental_zip_end_in_metadata(self):
        path = self.repo / "evidence.bin"
        signature = zipfile.stringEndArchive + b"A" * 18
        for location in ("entry comment", "extra", "archive comment"):
            payload = io.BytesIO()
            with zipfile.ZipFile(payload, "w") as archive:
                entry = zipfile.ZipInfo("note.txt")
                if location == "entry comment":
                    entry.comment = signature
                elif location == "extra":
                    entry.extra = b"XY" + len(signature).to_bytes(2, "little") + signature
                else:
                    archive.comment = signature
                archive.writestr(entry, b"clean")
            data = payload.getvalue()
            for codec, compress in (("raw", bytes), ("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
                with self.subTest(location=location, codec=codec):
                    path.write_bytes(compress(data))
                    self.git("add", path.name)
                    self.assertEqual(self.scan_tracked(), (0, ""))

    def test_tracked_scan_limits_incidental_zip_ends_to_archive_comment(self):
        path = self.repo / "evidence.zip"
        signature = zipfile.stringEndArchive + b"A" * 18
        comment = signature * (zipfile.ZIP_MAX_COMMENT // len(signature))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("first", b"clean")
            archive.comment = comment.rjust(zipfile.ZIP_MAX_COMMENT, b"x")
        self.git("add", path.name)
        self.assertEqual(self.scan_tracked(), (0, ""))
        with path.open("ab") as output:
            output.write(signature)
        self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_tracked_scan_checks_zip_directory_in_entry_comment(self):
        path = self.repo / "evidence.zip"
        name = SYNTHETIC_NAMES[0]
        nested = self.receipt_zip(name * 100)
        with patch.object(zipfile, "ZIP64_LIMIT", 1):
            nested64 = self.receipt_zip(name * 100)
        directory = nested[nested.index(zipfile.stringCentralDir):]
        for content, expected in (
            (nested, (1, "Tracked file contains a restricted folder name.\n")),
            (nested64, (1, "Tracked file contains a restricted folder name.\n")),
            (directory, (2, "Tracked evidence scan could not complete.\n")),
        ):
            with self.subTest(size=len(content)):
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr("first", b"clean")
                    archive.getinfo("first").comment = content + zipfile.stringEndArchive + b"A" * 18
                self.assertNotIn(name, path.read_bytes())
                self.git("add", path.name)
                self.assertEqual(self.scan_tracked(), expected)

    def test_nested_member_zip_expansion_counts_each_archive_once(self):
        path = self.repo / "evidence.xz"
        nested = io.BytesIO()
        with zipfile.ZipFile(nested, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", bytes(600))
        receipt = nested.getvalue()
        # A gap ZIP shares the enclosing scan's budget. A stored ZIP is
        # already inspected as a child with its own expansion limit.
        cases = (
            (False, 400, (0, "")),
            (False, 500, (2, "Tracked evidence scan could not complete.\n")),
            (True, 500, (0, "")),
        )
        for stored, size, expected in cases:
            with self.subTest(stored=stored, size=size):
                payload = io.BytesIO()
                with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("first", bytes(size))
                    if stored:
                        archive.writestr("second", receipt, zipfile.ZIP_STORED)
                    else:
                        payload.write(receipt)
                        archive.start_dir = payload.tell()
                data = payload.getvalue()
                end = data.index(receipt) + len(receipt)
                for parts in ((data[:end], data[end:], b"note"), (data + b"note",)):
                    with self.subTest(members=len(parts)), patch.object(guard, "MAX_EXPANDED", 1024):
                        path.write_bytes(b"".join(lzma.compress(part) for part in parts))
                        self.git("add", path.name)
                        self.assertEqual(self.scan_tracked(), expected)

    def test_nested_member_zip_before_long_note(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        note = b"x" * 70000  # Longer than ZipFile's backward search window.
        for prefix in (b"", gzip.compress(b"clean"), tarfile.TarInfo("clean").tobuf() + bytes(1024)):
            payload = io.BytesIO(prefix)
            with zipfile.ZipFile(payload, "a", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("receipt.txt", name * 100)
            data = payload.getvalue()
            self.assertNotIn(name, data)
            cases = (
                (data, note),
                (data[:-10], data[-10:], note),
                (data + note,),
                (data[:-10], data[-10:] + note),
            )
            for (codec, compress), parts in product((("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS), cases):
                with self.subTest(codec=codec, prefix=len(prefix), sizes=list(map(len, parts))):
                    path.write_bytes(b"".join(compress(part) for part in parts))
                    self.assert_archive_rejected(path, name)

    def test_nested_member_zip_directory_needs_local_header(self):
        path = self.repo / "evidence.bz2"
        name = SYNTHETIC_NAMES[0]
        for restricted in (False, True):
            payload = io.BytesIO()
            with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("receipt.txt", name * 100 if restricted else b"clean")
            data = payload.getvalue()
            self.assertNotIn(name, data)
            directory = bz2.compress(data[archive.start_dir:])
            with self.subTest(restricted=restricted):
                path.write_bytes(bz2.compress(data[:archive.start_dir]) + directory)
                if restricted:
                    self.assert_archive_rejected(path, name)
                else:
                    self.git("add", path.name)
                    self.assertEqual(self.scan_tracked(), (0, ""))
                path.write_bytes(directory)
                self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def receipt_zip(self, content):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("note.txt", content)
            # Incompressible comment keeps the end record literal in LZMA2.
            archive.comment = hashlib.shake_256(b"comment").digest(256)
        return payload.getvalue()

    def test_nested_member_literal_zip_end_in_compressed_stream(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        for restricted in (False, True):
            data = self.receipt_zip(name * 100 if restricted else b"clean")
            split = data.rindex(zipfile.stringEndArchive)
            self.assertNotIn(name, data)
            for codec, compress in (("xz", lzma.compress), ("gzip", lambda part: gzip.compress(part, compresslevel=0))):
                tail = compress(data[split:])
                self.assertIn(data[split:], tail)
                wrapped = compress(data[:split]) + tail
                member = tarfile.TarInfo("receipt")
                member.size = len(wrapped)
                cases = (
                    ("direct", wrapped),
                    ("after note", bz2.compress(b"note") + bz2.compress(wrapped)),
                    ("tar", member.tobuf() + wrapped + bytes(-len(wrapped) % 512 + 1024)),
                    ("before ZIP", wrapped + self.receipt_zip(b"clean")),
                    ("after ZIP", bz2.compress(self.receipt_zip(b"clean")) + bz2.compress(wrapped)),
                )
                for case, content in cases:
                    with self.subTest(codec=codec, case=case, restricted=restricted):
                        self.assertNotIn(name, content)
                        path.write_bytes(content)
                        self.git("add", path.name)
                        expected = (1, "Tracked file contains a restricted folder name.\n") if restricted else (0, "")
                        self.assertEqual(self.scan_tracked(), expected)

    def test_nested_member_zip_after_compressed_stream(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        clean = self.receipt_zip(b"clean")
        restricted = self.receipt_zip(name * 100)
        split = clean.rindex(zipfile.stringEndArchive)
        for codec, compress in XZ_BZIP2_COMPRESSORS:
            with self.subTest(codec=codec):
                wrapped = compress(clean[:split]) + compress(clean[split:])
                path.write_bytes(wrapped + restricted)
                self.assert_archive_rejected(path, name)
                path.write_bytes(wrapped + clean)
                self.assertEqual(self.scan_tracked(), (0, ""))
                for tail in (b"unexpected data", b"junk" + clean, clean[split:]):
                    path.write_bytes(wrapped + tail)
                    self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))
                # A valid ZIP cannot claim a failed stream outside its entries.
                path.write_bytes(bz2.compress(clean) + bz2.compress(wrapped[:-1]))
                self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_nested_member_count_exceeds_recursion_limit(self):
        path = self.repo / "evidence.xz"
        pair = lzma.compress(gzip.compress(b"clean")) + lzma.compress(bz2.compress(b"clean"))
        path.write_bytes(pair * (sys.getrecursionlimit() // 2 + 1))
        self.git("add", path.name)
        self.assertEqual(self.scan_tracked(), (0, ""))

    def test_nested_member_expansion_limit_survives_outer_boundaries(self):
        path = self.repo / "evidence.xz"
        for codec, compress in (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            with self.subTest(codec=codec):
                member = lzma.compress(compress(bytes(700)))
                path.write_bytes(member + member)
                self.git("add", path.name)
                with patch.object(guard, "MAX_EXPANDED", 1024):
                    self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_nested_member_between_gzip_and_trailing_zip(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("receipt.txt", b"clean")
        parts = (gzip.compress(b"clean"), b"plain note", gzip.compress(name * 100), payload.getvalue())
        for codec, compress in (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            with self.subTest(codec=codec):
                path.write_bytes(b"".join(compress(part) for part in parts))
                self.assert_archive_rejected(path, name)

    def test_tracked_scan_limits_total_gzip_expansion(self):
        path = self.repo / "evidence.gz"
        path.write_bytes(gzip.compress(bytes(700)) + gzip.compress(bytes(700)))
        self.git("add", path.name)
        with patch.object(guard, "MAX_EXPANDED", 1024):
            self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_tracked_scan_accepts_tar_with_bzip_like_first_name(self):
        path = self.repo / "evidence.tar"
        for filename in ("BZh-notes.txt", "BZh1-notes.txt"):
            with self.subTest(filename=filename):
                with tarfile.open(path, "w") as archive:
                    archive.addfile(tarfile.TarInfo(filename))
                self.git("add", path.name)
                self.assertEqual(self.scan_tracked(), (0, ""))
        path.write_bytes(b"BZh-notes are ordinary text")
        self.assertEqual(self.scan_tracked(), (0, ""))

    def test_tracked_scan_nested_stream_split_across_members(self):
        path = self.repo / "evidence.bin"
        compressors = (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS)
        for outer_name, outer in compressors:
            for inner_name, inner in compressors:
                for truncated in (False, True):
                    with self.subTest(outer=outer_name, inner=inner_name, truncated=truncated):
                        nested = inner(b"clean receipt")
                        if truncated:
                            nested = nested[:-1]
                        split = len(nested) // 2
                        path.write_bytes(outer(nested[:split]) + outer(nested[split:]))
                        self.git("add", path.name)
                        expected = (2, "Tracked evidence scan could not complete.\n") if truncated else (0, "")
                        self.assertEqual(self.scan_tracked(), expected)

    def test_tracked_scan_checks_independent_nested_stream_after_prefix(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        compressors = (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS)
        for outer_name, outer in compressors:
            for inner_name, inner in compressors:
                with self.subTest(outer=outer_name, inner=inner_name):
                    path.write_bytes(outer(b"clean prefix") + outer(inner(name * 100)))
                    self.assert_archive_rejected(path, name)

    def test_clean_split_tar_and_independent_archive(self):
        path = self.repo / "evidence.bin"
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w") as archive:
            member = tarfile.TarInfo("receipt.txt")
            member.size = 11
            archive.addfile(member, io.BytesIO(b"clean input"))
        data = payload.getvalue()
        for codec, compress in XZ_BZIP2_COMPRESSORS:
            for extra in (b"", bz2.compress(SYNTHETIC_NAMES[0] * 100)):
                with self.subTest(codec=codec, extra=bool(extra)):
                    parts = [data[:517], data[517:]] + ([extra] if extra else [])
                    path.write_bytes(b"".join(compress(part) for part in parts))
                    self.git("add", path.name)
                    expected = (1, "Tracked file contains a restricted folder name.\n") if extra else (0, "")
                    self.assertEqual(self.scan_tracked(), expected)

    def test_independent_nested_stream_in_both_orders(self):
        path = self.repo / "evidence.bin"
        compressors = (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS)
        for outer_name, outer in compressors:
            for inner_name, inner in compressors:
                for reverse in (False, True):
                    for truncated in (False, True):
                        with self.subTest(outer=outer_name, inner=inner_name, reverse=reverse, truncated=truncated):
                            nested = inner(b"clean receipt")
                            if truncated:
                                nested = nested[:-1]
                            parts = [nested, b"plain note"]
                            if reverse:
                                parts.reverse()
                            path.write_bytes(b"".join(outer(part) for part in parts))
                            self.git("add", path.name)
                            expected = (2, "Tracked evidence scan could not complete.\n") if truncated else (0, "")
                            self.assertEqual(self.scan_tracked(), expected)

    def test_tracked_scan_checks_xz_bzip2_tar_members(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        for codec, compress in XZ_BZIP2_COMPRESSORS:
            for content, expected in (
                (b"clean", (0, "")),
                (name, (1, "Tracked file contains a restricted folder name.\n")),
            ):
                with self.subTest(codec=codec, status=expected[0]):
                    nested = io.BytesIO()
                    with zipfile.ZipFile(nested, "w", zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr("receipt.txt", content)
                    receipt = nested.getvalue()
                    self.assertNotIn(name, receipt)

                    payload = io.BytesIO()
                    with tarfile.open(fileobj=payload, mode="w") as archive:
                        member = tarfile.TarInfo("receipt.zip")
                        member.size = len(receipt)
                        archive.addfile(member, io.BytesIO(receipt))
                    compressed = compress(payload.getvalue())
                    self.assertNotIn(name, compressed)
                    path.write_bytes(compressed)
                    self.git("add", path.name)
                    self.assertEqual(self.scan_tracked(), expected)

    def test_tracked_scan_checks_xz_bzip2_concatenated_and_combined_streams(self):
        path = self.repo / "evidence.bin"
        name = SYNTHETIC_NAMES[0]
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w") as archive:
            member = tarfile.TarInfo("receipt.txt")
            member.size = len(name)
            archive.addfile(member, io.BytesIO(name))
        tar_data = payload.getvalue()
        split = tar_data.index(name) + len(name) // 2
        cases = (
            ("later stream", (b"clean", tar_data)),
            ("split TAR", (tar_data[:split], tar_data[split:])),
            ("nested gzip stream", (b"clean prefix", gzip.compress(name, mtime=0), b"clean suffix")),
            ("buffered output", (bytes(70 * 1024) + name,)),
        )
        for codec, compress in XZ_BZIP2_COMPRESSORS:
            for case, parts in cases:
                with self.subTest(codec=codec, case=case):
                    path.write_bytes(b"".join(compress(part) for part in parts))
                    self.assertNotIn(name, path.read_bytes())
                    self.git("add", path.name)
                    self.assertEqual(
                        self.scan_tracked(),
                        (1, "Tracked file contains a restricted folder name.\n"),
                    )

    def test_tracked_scan_checks_xz_bzip2_stream_padding(self):
        path = self.repo / "evidence.bin"
        clean = lzma.compress(b"clean receipt")
        name = SYNTHETIC_NAMES[0]
        cases = (
            ("independent zero", gzip.compress(clean + bytes(4)) + gzip.compress(b"\0note"), (0, "")),
            ("gzip padding", gzip.compress(gzip.compress(b"clean") + bytes(4)) + gzip.compress(b"\0note"), (0, "")),
            ("split padding", gzip.compress(clean + bytes(2)) + gzip.compress(bytes(2) + clean), (0, "")),
            ("valid padding", clean + bytes(4) + clean + bytes(8), (0, "")),
            (
                "stream after padding",
                clean + bytes(4) + lzma.compress(name) + bytes(8),
                (1, "Tracked file contains a restricted folder name.\n"),
            ),
            ("invalid padding", clean + bytes(5), (2, "Tracked evidence scan could not complete.\n")),
        )
        for case, data, expected in cases:
            with self.subTest(case=case):
                path.write_bytes(data)
                self.git("add", path.name)
                self.assertEqual(self.scan_tracked(), expected)

    def test_nested_member_xz_stream_padding(self):
        path = self.repo / "evidence.bin"
        clean = lzma.compress(b"clean receipt")
        large = lzma.compress(bytes(700))
        name = SYNTHETIC_NAMES[0]
        restricted = lzma.compress(name * 50)
        self.assertNotIn(name, restricted)
        incomplete = (2, "Tracked evidence scan could not complete.\n")
        cases = (
            ("independent zero", (clean, b"\0", clean), (0, "")),
            (
                "independent zero after valid padding",
                (clean + bytes(4), b"\0", restricted),
                (1, "Tracked file contains a restricted folder name.\n"),
            ),
            ("no boundary before second stream", (clean, b"\0" + clean), incomplete),
            ("misaligned first stream", (clean + b"\0", clean), incomplete),
            ("aligned padding shares expansion limit", (large, bytes(4), large), incomplete),
        )
        for codec, compress in (("gzip", gzip.compress), *XZ_BZIP2_COMPRESSORS):
            for case, parts, expected in cases:
                with self.subTest(codec=codec, case=case), patch.object(guard, "MAX_EXPANDED", 1024):
                    path.write_bytes(b"".join(compress(part) for part in parts))
                    self.assertNotIn(name, path.read_bytes())
                    self.git("add", path.name)
                    self.assertEqual(self.scan_tracked(), expected)

    def test_tracked_scan_reports_malformed_xz_bzip2_privately(self):
        path = self.repo / "evidence.bin"
        for codec, compress in XZ_BZIP2_COMPRESSORS:
            valid = compress(b"clean receipt")
            corrupt = bytearray(valid)
            corrupt[6:12] = b"\xff" * 6
            cases = (
                ("corrupt stream", corrupt),
                ("truncated stream", valid[:-1]),
                ("truncated later stream", valid + valid[:-1]),
            )
            for case, data in cases:
                with self.subTest(codec=codec, case=case):
                    path.write_bytes(data)
                    self.git("add", path.name)
                    self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_tracked_scan_limits_xz_bzip2_expansion_per_wrapper(self):
        path = self.repo / "evidence.bin"
        cases = (
            ((1024,), (0, "")),
            ((512, 512), (0, "")),
            ((1025,), (2, "Tracked evidence scan could not complete.\n")),
            ((700, 700), (2, "Tracked evidence scan could not complete.\n")),
        )
        for codec, compress in XZ_BZIP2_COMPRESSORS:
            for sizes, expected in cases:
                with self.subTest(codec=codec, sizes=sizes):
                    path.write_bytes(b"".join(compress(bytes(size)) for size in sizes))
                    self.git("add", path.name)
                    with patch.object(guard, "MAX_EXPANDED", 1024):
                        self.assertEqual(self.scan_tracked(), expected)

    def test_tracked_scan_limits_xz_bzip2_nesting(self):
        path = self.repo / "evidence.bin"
        for codec, compress in XZ_BZIP2_COMPRESSORS:
            with self.subTest(codec=codec):
                payload = b"clean receipt"
                for _ in range(8):
                    payload = compress(payload)
                path.write_bytes(payload)
                self.git("add", path.name)
                self.assertEqual(self.scan_tracked(), (0, ""))

                path.write_bytes(compress(payload))
                self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_tracked_scan_checks_zip_after_gzip(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.gz"
        path.write_bytes(gzip.compress(b"clean"))
        with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", name)
        self.assert_archive_rejected(path, name)

    def test_tracked_scan_checks_concatenated_tars(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.tar"
        with path.open("wb") as output:
            for data in (b"clean", gzip.compress(name)):
                with tarfile.open(fileobj=output, mode="w") as archive:
                    member = tarfile.TarInfo("receipt")
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
        self.assert_archive_rejected(path, name)

    def test_tracked_scan_reports_invalid_deflate_privately(self):
        path = self.repo / "evidence.gz"
        data = bytearray(gzip.compress(b"clean", mtime=0))
        data[10] = 0xff  # Reserved DEFLATE block type.
        path.write_bytes(data)
        self.git("add", path.name)
        self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))

    def test_tracked_scan_checks_zip_after_zero_padding(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "padded.zip"
        path.write_bytes(bytes(512))
        with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", b"path/" + name)
        self.assert_archive_rejected(path, name)

    def test_tracked_scan_checks_zip_after_nonempty_tar(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.tar"
        with tarfile.open(path, "w") as archive:
            archive.addfile(tarfile.TarInfo("metadata.txt"))
        with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.txt", b"path/" + name)
        self.assert_archive_rejected(path, name)

    def test_tracked_scan_checks_concatenated_zips(self):
        name = SYNTHETIC_NAMES[0]
        path = self.repo / "evidence.zip"
        with path.open("wb") as output:
            for data in (name, b"clean"):
                with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("receipt.txt", data)
        self.assert_archive_rejected(path, name)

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

        self.assert_archive_rejected(path, name)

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

    def test_tracked_scan_refuses_replaced_regular_file_and_parent(self):
        self.write("records/receipt.txt", "clean")
        self.git("add", "records/receipt.txt")
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / "receipt.txt"
            target.write_bytes(SYNTHETIC_NAMES[0])
            receipt = self.repo / "records/receipt.txt"
            receipt.unlink()
            for path, destination in ((receipt, target), (receipt.parent, target.parent)):
                with self.subTest(component=path.name):
                    if path.is_dir():
                        path.rmdir()
                    try:
                        path.symlink_to(destination, target_is_directory=destination.is_dir())
                    except (NotImplementedError, OSError):
                        self.skipTest("Symlink creation unavailable")
                    self.assertEqual(self.scan_tracked(), (2, "Tracked evidence scan could not complete.\n"))
                    path.unlink()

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

    def test_tracked_scan_rejects_invalid_commit_arguments(self):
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
        self.assert_clean_checkout(ROOT_DIR)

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


class SanitizedEvidenceBindings(unittest.TestCase):
    def setUp(self):
        receipt = self.load_json(SANITIZATION)
        self.base = receipt["base_commit"]
        self.receipt_files = {item["path"]: item for item in receipt["files"]}
        self.assertEqual(len(self.receipt_files), len(receipt["files"]))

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
        receipt_path = SANITIZATION.relative_to(ROOT_DIR).as_posix()
        receipt = self.load_json(SANITIZATION)
        retained = [entry for entry in receipt["files"] if entry["path"].startswith("tests/results/")]
        self.assertTrue(retained)
        for entry in retained:
            with self.subTest(path=entry["path"], side="retained"):
                data = (ROOT_DIR / entry["path"]).read_bytes()
                self.assertEqual(
                    (entry["after_bytes"], entry["after_sha256"]),
                    (len(data), hashlib.sha256(data).hexdigest()),
                )

        if not (ROOT_DIR / ".git").exists():
            return

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=ROOT_DIR)

        if git("rev-parse", "--is-shallow-repository").strip() == b"true":
            return

        # Later changes to source files must not invalidate historical evidence.
        revision = git("log", "-1", "--format=%H", "--", receipt_path).decode().strip()
        changed = git("diff", "--name-only", "-z", receipt["main_commit"], revision).decode().split("\0")
        self.assertCountEqual(changed[:-1], [*self.receipt_files, receipt_path])
        for entry in receipt["files"]:
            before = entry.get("before_commit", self.base)
            for side, commit in (("before", before), ("after", revision)):
                with self.subTest(path=entry["path"], side=side):
                    data = git("cat-file", "blob", f"{commit}:{entry['path']}")
                    self.assertEqual(
                        (entry[f"{side}_bytes"], entry[f"{side}_sha256"]),
                        (len(data), hashlib.sha256(data).hexdigest()),
                    )

        scrub_path = "tests/results/local-path-scrub-20261225/receipt.json"
        scrub = self.load_json(ROOT_DIR / scrub_path)
        prior = git("cat-file", "blob", f"{scrub['original_receipt_commit']}:{scrub_path}")
        self.assertEqual(hashlib.sha256(prior).hexdigest(), self.receipt_files[scrub_path]["before_sha256"])
        for old, new in zip(json.loads(prior)["changed_files"], scrub["changed_files"], strict=True):
            self.assertEqual((old["path"], old["before"]), (new["path"], new["before"]))

    def test_sanitization_receipt_checks_retained_evidence_without_skip_when_shallow(self):
        receipt_rel = "tests/results/evidence-path-sanitization-1185.json"
        scrub_rel = "tests/results/local-path-scrub-20261225/receipt.json"
        evidence_rel = "tests/results/sample.json"
        source_rel = "docs/source.txt"

        def record(data):
            return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

        def write(root, rel, data):
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        def run_snapshot_check(root):
            result = unittest.TestResult()
            with patch.object(sys.modules[__name__], "ROOT_DIR", root), \
                    patch.object(sys.modules[__name__], "SANITIZATION", root / receipt_rel):
                SanitizedEvidenceBindings("test_sanitization_receipt_matches_git_snapshots").run(result)
            return result

        with tempfile.TemporaryDirectory() as directory:
            base_dir = Path(directory)
            origin = base_dir / "origin"
            origin.mkdir()

            def git(cwd, *args):
                return subprocess.run(
                    ["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                ).stdout.strip()

            git(origin, "init", "-q")
            git(origin, "config", "user.name", "Synthetic Test")
            git(origin, "config", "user.email", "synthetic@example.invalid")
            git(origin, "config", "core.autocrlf", "false")

            source_before = b"source before\n"
            evidence_before = b'{"status": "before"}\n'
            write(origin, source_rel, source_before)
            write(origin, evidence_rel, evidence_before)
            git(origin, "add", "--all")
            git(origin, "commit", "-qm", "Base state")
            base_commit = git(origin, "rev-parse", "HEAD")

            scrub_before = json.dumps({
                "changed_files": [
                    {"path": evidence_rel, "before": record(evidence_before), "after": record(evidence_before)},
                ],
            }).encode()
            write(origin, scrub_rel, scrub_before)
            git(origin, "add", "--all")
            git(origin, "commit", "-qm", "Main state")
            main_commit = git(origin, "rev-parse", "HEAD")

            source_after = b"source after\n"
            evidence_after = b'{"status": "after"}\n'
            scrub_after = json.dumps({
                "original_receipt_commit": main_commit,
                "sanitization_receipt": receipt_rel,
                "changed_files": [
                    {"path": evidence_rel, "before": record(evidence_before), "after": record(evidence_after)},
                ],
            }).encode()
            receipt_data = {
                "base_commit": base_commit,
                "main_commit": main_commit,
                "files": [
                    {
                        "path": source_rel,
                        "before_bytes": len(source_before),
                        "before_sha256": hashlib.sha256(source_before).hexdigest(),
                        "after_bytes": len(source_after),
                        "after_sha256": hashlib.sha256(source_after).hexdigest(),
                    },
                    {
                        "path": scrub_rel,
                        "before_commit": main_commit,
                        "before_bytes": len(scrub_before),
                        "before_sha256": hashlib.sha256(scrub_before).hexdigest(),
                        "after_bytes": len(scrub_after),
                        "after_sha256": hashlib.sha256(scrub_after).hexdigest(),
                    },
                    {
                        "path": evidence_rel,
                        "before_bytes": len(evidence_before),
                        "before_sha256": hashlib.sha256(evidence_before).hexdigest(),
                        "after_bytes": len(evidence_after),
                        "after_sha256": hashlib.sha256(evidence_after).hexdigest(),
                    },
                ],
            }
            receipt_bytes = json.dumps(receipt_data).encode()
            write(origin, source_rel, source_after)
            write(origin, evidence_rel, evidence_after)
            write(origin, scrub_rel, scrub_after)
            write(origin, receipt_rel, receipt_bytes)
            git(origin, "add", "--all")
            git(origin, "commit", "-qm", "Sanitize synthetic evidence")

            # A later source edit must not invalidate either full or shallow verification.
            write(origin, source_rel, b"source later\n")
            git(origin, "add", "--all")
            git(origin, "commit", "-qm", "Later source edit")

            shallow = base_dir / "shallow"
            linked = base_dir / "linked"
            archive = base_dir / "archive"
            git(origin, "clone", "--depth=1", "-c", "core.autocrlf=false", origin.as_uri(), str(shallow))
            self.assertEqual(git(shallow, "rev-parse", "--is-shallow-repository"), "true")
            git(origin, "worktree", "add", "--detach", str(linked), "HEAD")
            for rel in (source_rel, evidence_rel, scrub_rel, receipt_rel):
                write(archive, rel, (origin / rel).read_bytes())

            for checkout in (origin, linked, shallow, archive):
                with self.subTest(checkout=checkout.name, mode="valid"):
                    result = run_snapshot_check(checkout)
                    self.assertEqual(result.skipped, [])
                    self.assertEqual(result.errors, [])
                    self.assertEqual(result.failures, [])
                    self.assertTrue(result.wasSuccessful())

            # Full checkouts must still verify Git history blobs.
            tampered_receipt = json.loads(receipt_bytes)
            tampered_receipt["files"][0]["before_sha256"] = "0" * 64
            write(origin, receipt_rel, json.dumps(tampered_receipt).encode())
            full_tampered = run_snapshot_check(origin)
            self.assertEqual(full_tampered.skipped, [])
            self.assertFalse(full_tampered.wasSuccessful())
            write(origin, receipt_rel, receipt_bytes)

            # Shallow and non-Git checkouts must still reject modified retained evidence.
            for checkout in (shallow, archive):
                with self.subTest(checkout=checkout.name, mode="tampered-evidence"):
                    write(checkout, evidence_rel, b'{"status": "tampered"}\n')
                    tampered = run_snapshot_check(checkout)
                    self.assertEqual(tampered.skipped, [])
                    self.assertFalse(tampered.wasSuccessful())

    def test_scrub_receipts_agree_on_all_shared_evidence(self):
        path = RESULTS / "local-path-scrub-20261225/receipt.json"
        scrub = self.load_json(path)
        self.assertEqual(scrub["sanitization_receipt"], SANITIZATION.relative_to(ROOT_DIR).as_posix())
        for entry in scrub["changed_files"]:
            name = entry["path"]
            if name in self.receipt_files:
                change = self.receipt_files[name]
                for side in ("before", "after"):
                    with self.subTest(path=name, side=side):
                        self.assertEqual(entry[side], {
                            "bytes": change[side + "_bytes"], "sha256": change[side + "_sha256"],
                        })

    def test_all_sanitized_cache_manifests_bind_their_files(self):
        manifests = [ROOT_DIR / name for name in self.receipt_files if name.endswith("/cache.json")]
        self.assertEqual(len(manifests), 10)
        for manifest in manifests:
            for item in self.load_json(manifest)["files"]:
                with self.subTest(cache=manifest.parent.name, member=item["path"]):
                    path = manifest.parent / item["path"]
                    data = path.read_bytes()
                    self.assertEqual((item["bytes"], item["sha256"]), (len(data), hashlib.sha256(data).hexdigest()))

    def test_relocation_record_verifies_each_retained_file(self):
        path = RESULTS / "scene3d-service-20261024/final-integration-823/independent/native-evidence-relocation.json"
        record = self.load_json(path)
        for entry in record["files"]:
            with self.subTest(path=entry["relocated"]):
                evidence = ROOT_DIR / entry["relocated"]
                if entry["relocated"] in self.receipt_files:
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
                self.assertEqual(entry["bytes"], inventory.stat().st_size)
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
