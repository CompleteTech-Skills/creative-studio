#!/usr/bin/env python3
"""Check added lines for local paths or tracked files for restricted folder names."""

import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import zipfile

from atomic_publish import pinned_directory_fd
from portable_paths import existing_relative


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


# The leading byte limits the number of substrings to hash.
FOLDER_DIGESTS = {
    b"h": {
        11: bytes.fromhex("b84efcb73651c0135fd2ad18183624aad31d47c3b33e512cef92e49b3c76d0e5"),
        27: bytes.fromhex("5447f13945469931622309522f015e00f3a12fad277c27672bab3bbdfabddb4d"),
    },
}
MAX_EXPANDED = 128 * 1024 * 1024


def contains_folder(data):
    for prefix, digests in FOLDER_DIGESTS.items():
        start = 0
        while (start := data.find(prefix, start)) != -1:
            for length, digest in digests.items():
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
    if data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=stream) as archive:
            expanded = archive.read(MAX_EXPANDED + 1)
        return scan_bytes(expanded, depth + 1)

    # ZIP detection searches backwards and can select just the last ZIP in a TAR.
    try:
        archive = tarfile.open(fileobj=stream, mode="r:")
    except tarfile.TarError:
        pass
    else:
        with archive:
            total = 0
            for member in archive:
                if contains_folder(member.name.encode("utf-8")):
                    return True
                if (member.issym() or member.islnk()) and contains_folder(os.fsencode(member.linkname)):
                    return True
                total += member.size
                if total > MAX_EXPANDED:
                    raise ValueError("archive limit")
                if member.isfile() and scan_bytes(archive.extractfile(member).read(), depth + 1):
                    return True
            # A zero-filled prefix also looks like an empty TAR.
            if archive.members:
                return False

    stream.seek(0)
    is_zip = zipfile.is_zipfile(stream)
    stream.seek(0)
    if is_zip:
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
    return False


def read_tracked_payload(path, mode, *, dir_fd=None):
    before = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    if mode == b"120000" and stat.S_ISLNK(before.st_mode):
        return os.fsencode(os.readlink(path, dir_fd=dir_fd))

    # Git can check out symlinks as plain files containing their target text.
    if (not stat.S_ISREG(before.st_mode)
            or getattr(before, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("expected a regular file")
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(os.open(path, flags, dir_fd=dir_fd), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened):
            raise ValueError("tracked file changed before opening")
        return stream.read(MAX_EXPANDED + 1)


def tracked_payload(root, path, mode):
    if os.name == "nt":
        from atomic_windows import pinned_directory

        existing_relative(path.as_posix())
        with pinned_directory(root / path.parent):
            return read_tracked_payload(root / path, mode)
    with pinned_directory_fd(root / path.parent) as directory:
        return read_tracked_payload(path.name, mode, dir_fd=directory)


def report_tracked():
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], stderr=subprocess.DEVNULL)
    root = Path(os.fsdecode(top.removesuffix(b"\n"))).resolve(strict=True)
    entries = git_output("-C", root, "ls-files", "--stage", "-z").split(b"\0")
    matches = 0
    for entry in entries:
        if not entry:
            continue
        metadata, raw = entry.split(b"\t", 1)
        mode, _, stage = metadata.split()
        name = os.fsdecode(raw)
        path = Path(name)
        if stage != b"0" or path.as_posix() != name or path.anchor or ".." in path.parts:
            raise ValueError("invalid tracked entry")
        found = contains_folder(raw)
        if not found and mode in (b"100644", b"100755", b"120000"):
            payload = tracked_payload(root, path, mode)
            if len(payload) > MAX_EXPANDED:
                raise ValueError("file limit")
            found = contains_folder(payload) if mode == b"120000" else scan_bytes(payload)
        if found:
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
