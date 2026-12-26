#!/usr/bin/env python3
"""Reject absolute local paths added since the merge base of two commits."""

import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile
import zipfile
import re
import subprocess
import sys


LOCAL_PATH = re.compile(
    rb"(?<![\w./\\-])(?:file://)?/(?:home/[^\s/\\<>\"'`]+/"
    rb"|Users/[^\s/\\<>\"'`]+/|root/)"
    rb"|(?<![\w])[A-Z]:[/\\]+Users[/\\]+[^/\\\r\n<>\"'`]+[/\\]",
    re.IGNORECASE,
)
HUNK_START = re.compile(rb"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
SAFE_FILENAME = re.compile(rb"[A-Za-z0-9._ /-]+")


def git_output(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).strip()


def added_lines(patch):
    filename = None
    line_number = None
    for line in patch:
        if line.startswith(b"diff --git "):
            filename = None
            line_number = None
        elif hunk := HUNK_START.match(line):
            line_number = int(hunk[1])
        elif line_number is None and line.startswith(b"+++ b/"):
            # Git adds a tab after unquoted names containing spaces.
            filename = line[6:].rstrip(b"\r\n").removesuffix(b"\t")
        elif line_number is not None and line.startswith(b"+"):
            yield filename, line_number, line[1:]
            line_number += 1
        elif line_number is not None and line.startswith(b" "):
            line_number += 1


def report_paths(merge_base, head):
    matches = 0
    with subprocess.Popen(
        [
            "git", "diff", "--no-color", "--no-ext-diff", "--no-textconv",
            "--no-relative", "--src-prefix=a/", "--dst-prefix=b/",
            "--find-renames", "--unified=0", merge_base, head, "--",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as diff:
        for filename, line_number, line in added_lines(diff.stdout):
            if not LOCAL_PATH.search(line):
                continue
            matches += 1
            location = "changed file"
            if filename and SAFE_FILENAME.fullmatch(filename) and not LOCAL_PATH.search(b"/" + filename):
                location = filename.decode("ascii")
            print(f"{location}:{line_number}: absolute local path", file=sys.stderr)
        if diff.wait():
            raise subprocess.CalledProcessError(diff.returncode, "git diff")
    return matches


# Only digests and lengths are retained, not the private folder names.
FOLDER_DIGESTS = {
    11: bytes.fromhex("b84efcb73651c0135fd2ad18183624aad31d47c3b33e512cef92e49b3c76d0e5"),
    27: bytes.fromhex("5447f13945469931622309522f015e00f3a12fad277c27672bab3bbdfabddb4d"),
}
MAX_EXPANDED = 128 * 1024 * 1024


def contains_folder(data):
    # Both names begin with the same ASCII byte. Search all offsets, including
    # embedded binary strings, without storing or emitting either name.
    start = 0
    while (start := data.find(b"h", start)) != -1:
        for length, digest in FOLDER_DIGESTS.items():
            if hashlib.sha256(data[start:start + length]).digest() == digest:
                return True
        start += 1
    return False


def scan_bytes(data, depth=0):
    if contains_folder(data):
        return True
    if depth > 8 or len(data) > MAX_EXPANDED:
        raise ValueError("archive limit")
    stream = io.BytesIO(data)
    if zipfile.is_zipfile(stream):
        with zipfile.ZipFile(stream) as archive:
            total = 0
            for member in archive.infolist():
                if contains_folder(member.filename.encode("utf-8")):
                    return True
                total += member.file_size
                if total > MAX_EXPANDED:
                    raise ValueError("archive limit")
                if not member.is_dir() and scan_bytes(archive.read(member), depth + 1):
                    return True
    elif data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=stream) as archive:
            expanded = archive.read(MAX_EXPANDED + 1)
        if scan_bytes(expanded, depth + 1):
            return True
    else:
        try:
            archive = tarfile.open(fileobj=stream, mode="r:")
        except tarfile.TarError:
            return False
        with archive:
            total = 0
            for member in archive:
                if contains_folder(member.name.encode("utf-8")):
                    return True
                total += member.size
                if total > MAX_EXPANDED:
                    raise ValueError("archive limit")
                if member.isfile() and scan_bytes(archive.extractfile(member).read(), depth + 1):
                    return True
    return False


def report_tracked():
    paths = subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0")
    matches = 0
    for raw in paths:
        if not raw:
            continue
        path = Path(raw.decode(sys.getfilesystemencoding(), errors="surrogateescape"))
        if scan_bytes(raw) or scan_bytes(path.read_bytes()):
            # Never echo a path: it could itself contain a private name.
            print("Tracked file contains a restricted folder name.", file=sys.stderr)
            matches += 1
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracked", action="store_true", help="scan tracked working-tree files")
    parser.add_argument("base", nargs="?", help="target branch commit")
    parser.add_argument("head", nargs="?", help="proposed branch commit")
    args = parser.parse_args()

    if args.tracked:
        if args.base or args.head:
            parser.error("--tracked does not take commit arguments")
        try:
            return 1 if report_tracked() else 0
        except (OSError, ValueError, EOFError, zipfile.BadZipFile, tarfile.TarError, subprocess.CalledProcessError):
            print("Tracked evidence scan could not complete.", file=sys.stderr)
            return 2
    if not args.base or not args.head:
        parser.error("base and head are required")

    try:
        base = git_output("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}")
        head = git_output("rev-parse", "--verify", "--end-of-options", args.head + "^{commit}")
        merge_base = git_output("merge-base", base, head)
        matches = report_paths(merge_base, head)
    except (OSError, subprocess.CalledProcessError):
        print("Evidence path check could not compare the Git commits.", file=sys.stderr)
        return 2

    if matches:
        print("Use <local-work-dir>/ or a repository-relative path.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
