#!/usr/bin/env python3
"""Check local paths in Git history or restricted folder names in the checkout."""

import argparse
import bz2
import hashlib
import io
import lzma
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import zipfile
import zlib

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
# Text that looks like a local path but is not one. Only the whole-tree scan
# accepts it: reviewer IDs under a role label, and Blender's own build path.
REVIEWER_FIELDS = {
    b'"executed_by": "assistant:': b"/root" + b'/final_validation_current"',
    b'"id": "assistant:': b"/root" + b'/persistence"',
    b"Reviewer: `": b"/root" + b"/native_texture_integrity/review_texture`",
}
BUILD_FLAG = b"build link flags:  -Wl,--version-script='"
BLENDER_BUILD = b"/home/" + b"blender/git/blender-v450/blender.git/source/creator/symbols_unix.map'"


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


def report(filename, line_number, fallback):
    location = fallback
    if (filename and SAFE_FILENAME.fullmatch(filename) and not LOCAL_PATH.search(b"/" + filename)
            and not contains_folder(filename)):
        location = filename.decode("ascii")
    print(f"{location}:{line_number}: absolute local path", file=sys.stderr)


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
            report(filename, line_number, "changed file")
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
MAX_ARCHIVE_DEPTH = 8
XZ_DECODER_MEMORY = 128 * 1024 * 1024
COMPRESSED_CHUNK_SIZE = 64 * 1024
XZ_PADDING = re.compile(rb"\0*")


class ArchiveLimitError(Exception):
    """A hard limit that splitting the input into separate wrappers cannot reset."""


def contains_folder(data):
    for prefix, digests in FOLDER_DIGESTS.items():
        start = 0
        while (start := data.find(prefix, start)) != -1:
            for length, digest in digests.items():
                if hashlib.sha256(data[start:start + length]).digest() == digest:
                    return True
            start += 1
    return False


RETRYABLE_SCAN_ERRORS = (
    OSError, ValueError, EOFError, RuntimeError, zlib.error,
    lzma.LZMAError, zipfile.BadZipFile, tarfile.TarError,
)


def scan_decoded_parts(parts, depth):
    # Joining supports content split across streams. Retry only at a complete
    # wrapper boundary, keeping siblings at the same depth and stack level.
    while True:
        consumed = []
        try:
            if scan_bytes(b"".join(parts), depth, consumed=consumed):
                return True
            break
        except RETRYABLE_SCAN_ERRORS:
            for end in range(1, len(parts)):
                prefix = b"".join(parts[:end])
                prefix_consumed = []
                try:
                    found = scan_bytes(prefix, depth, consumed=prefix_consumed)
                except RETRYABLE_SCAN_ERRORS:
                    continue
                if prefix_consumed == [(0, len(prefix))]:
                    if found:
                        return True
                    parts = parts[end:]
                    break
            else:
                raise

    # TAR can skip invalid blocks between headers. Only skip fragments
    # starting inside a range that the joined scan actually processed.
    if len(parts) > 1:
        ranges = iter(consumed)
        current = next(ranges, None)
        offset = 0
        for part in parts:
            while current and current[1] <= offset:
                current = next(ranges, None)
            if current is None or offset < current[0]:
                if scan_bytes(part, depth):
                    return True
            offset += len(part)
    return False


def scan_gzip(data, depth):
    parts = []
    remaining = MAX_EXPANDED
    offset = 0
    while data.startswith(b"\x1f\x8b", offset):
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        part = io.BytesIO()
        # Bound the suffix copied into unused_data for each short member.
        while not decoder.eof:
            chunk = data[offset:offset + 65536]
            if not chunk:
                raise ValueError("incomplete gzip member")
            offset += len(chunk)
            expanded = decoder.decompress(chunk, remaining + 1)
            remaining -= len(expanded)
            if remaining < 0:
                raise ArchiveLimitError("archive limit")
            part.write(expanded)
        if part.tell():
            parts.append(part.getvalue())
        offset -= len(decoder.unused_data)
        while data.startswith(b"\0", offset):
            offset += 1
    if offset < len(data) and not zipfile.is_zipfile(io.BytesIO(data[offset:])):
        raise ValueError("unexpected trailing gzip data")
    # A trailing ZIP can have arbitrary bytes before its first local header.
    return scan_decoded_parts(parts, depth), offset


def scan_compressed(data, depth, make_decoder, *, xz_padding=False):
    if depth > MAX_ARCHIVE_DEPTH:
        raise ArchiveLimitError("archive limit")
    parts = []
    remaining = MAX_EXPANDED
    offset = 0
    while offset < len(data):
        decoder = make_decoder()
        part = io.BytesIO()
        while not decoder.eof:
            chunk = b""
            if decoder.needs_input:
                chunk = data[offset:offset + COMPRESSED_CHUNK_SIZE]
                if not chunk:
                    raise ValueError("incomplete compressed stream")
                offset += len(chunk)
            expanded = decoder.decompress(chunk, min(COMPRESSED_CHUNK_SIZE, remaining + 1))
            remaining -= len(expanded)
            if remaining < 0:
                raise ArchiveLimitError("archive limit")
            part.write(expanded)
        if part.tell():
            parts.append(part.getvalue())
        offset -= len(decoder.unused_data)
        del decoder
        if xz_padding:
            # The XZ format permits multiples of four zero bytes between or
            # after streams. Any other remaining data must start a new stream.
            end = XZ_PADDING.match(data, offset).end()
            if (end - offset) % 4:
                raise ValueError("invalid XZ padding")
            offset = end
    return scan_decoded_parts(parts, depth)


def scan_bytes(data, depth=0, *, consumed=None):
    if contains_folder(data):
        return True
    if depth > MAX_ARCHIVE_DEPTH or len(data) > MAX_EXPANDED:
        raise ArchiveLimitError("archive limit")
    stream = io.BytesIO(data)
    # ZIP detection searches backwards and can select just the last ZIP in a TAR.
    try:
        archive = tarfile.open(fileobj=stream, mode="r:")
    except tarfile.TarError:
        is_tar = False
    else:
        is_tar = True
        with archive:
            # A concatenated TAR can have additional members past the padding.
            archive.ignore_zeros = True
            total = 0
            for member in archive:
                if contains_folder(os.fsencode(member.name)):
                    return True
                if (member.issym() or member.islnk()) and contains_folder(os.fsencode(member.linkname)):
                    return True
                if consumed is not None:
                    # Block padding is skipped by tarfile, not read as file data.
                    end = min(archive.offset, member.offset_data + member.size)
                    consumed.append((member.offset, end))
                total += member.size
                if total > MAX_EXPANDED:
                    raise ArchiveLimitError("archive limit")
                if member.isfile() and scan_bytes(archive.extractfile(member).read(), depth + 1):
                    return True

    # A ZIP can follow a TAR or another ZIP. ZipFile opens the last one,
    # so probe the prefix before its first local header as well.
    stream.seek(0)
    total = 0
    while zipfile.is_zipfile(stream):
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            start = archive.start_dir
            for member in archive.infolist():
                start = min(start, member.header_offset)
                if contains_folder(member.filename.encode("utf-8")):
                    return True
                total += member.file_size
                if total > MAX_EXPANDED:
                    raise ArchiveLimitError("archive limit")
                if member.file_size and scan_bytes(archive.read(member), depth + 1):
                    return True
        if start == 0:
            break
        if start < 0 or start >= stream.seek(0, io.SEEK_END):
            raise ValueError("invalid ZIP offset")
        stream.truncate(start)
        stream.seek(0)

    covered = len(data)
    if not is_tar and data.startswith(b"\xfd7zXZ\x00"):
        result = scan_compressed(
            data, depth + 1,
            lambda: lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=XZ_DECODER_MEMORY),
            xz_padding=True,
        )
    elif not is_tar and len(data) >= 4 and data[:3] == b"BZh" and data[3:4] in b"123456789":
        result = scan_compressed(data, depth + 1, bz2.BZ2Decompressor)
    elif data.startswith(b"\x1f\x8b"):
        result, covered = scan_gzip(data, depth + 1)
    else:
        return False
    if consumed is not None:
        consumed.append((0, covered))
    return result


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


def is_known_text(line, start):
    prefix = line[:start].lstrip()
    if prefix == BUILD_FLAG:
        return line[start:].rstrip() == BLENDER_BUILD
    if prefix.startswith(b'"stdout": "Blender 4.5.3 LTS') and prefix.endswith(rb"\n\t" + BUILD_FLAG):
        return line.startswith(BLENDER_BUILD + rb"\n\tbuild system:", start)
    reviewer = REVIEWER_FIELDS.get(prefix)
    return reviewer is not None and line.startswith(reviewer, start)


def report_tracked_text(commit):
    # git grep finds candidate lines and skips binary files. It ends with 1
    # when there are none.
    grep = subprocess.run(
        [
            "git", "grep", "-I", "-i", "-n", "-z", "--no-column", "--no-color", "--full-name",
            "-E", "-e", r"(home|users|root)[/\\]", commit, "--", ":/",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    if grep.returncode not in (0, 1):
        raise subprocess.CalledProcessError(grep.returncode, "git grep")
    matches = 0
    for record in grep.stdout.split(b"\n"):
        fields = record.split(b"\0", 2)
        if len(fields) != 3:
            continue
        location, line_number, line = fields
        if all(is_known_text(line, match.start()) for match in LOCAL_PATH.finditer(line)):
            continue
        matches += 1
        report(location.removeprefix(commit + b":"), int(line_number), "tracked file")
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", help="target branch commit")
    parser.add_argument("head", nargs="?", help="proposed branch commit")
    parser.add_argument("--tracked", nargs="?", const=True, metavar="COMMIT",
                        help="scan checkout for restricted names, or commit text for local paths")
    args = parser.parse_args()
    if args.tracked is None and args.head is None:
        parser.error("give a base and a head commit, or --tracked [COMMIT]")
    if args.tracked is not None and args.base is not None:
        parser.error("--tracked takes no base or head commit")

    if args.tracked is True:
        try:
            return 1 if report_tracked() else 0
        except (ArchiveLimitError, *RETRYABLE_SCAN_ERRORS, subprocess.CalledProcessError):
            print("Tracked evidence scan could not complete.", file=sys.stderr)
            return 2

    try:
        if args.tracked is not None:
            commit = git_output("rev-parse", "--verify", "--end-of-options", args.tracked + "^{commit}")
            return finish(report_tracked_text(commit))
        base = git_output("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}")
        head = git_output("rev-parse", "--verify", "--end-of-options", args.head + "^{commit}")
        merge_base = git_output("merge-base", base, head)
        return finish(report_paths(merge_base, head))
    except (OSError, subprocess.CalledProcessError):
        print("Evidence path check could not read the Git commits.", file=sys.stderr)
        return 2


def finish(matches):
    if matches:
        print("Use <local-work-dir>/ or a repository-relative path.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
