#!/usr/bin/env python3
"""Check local paths in Git history or restricted folder names in the checkout."""

import argparse
from bisect import bisect_left
import bz2
import hashlib
from heapq import heapify, heappop, heappush
import io
import lzma
import os
from pathlib import Path
import re
import stat
import struct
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
ZERO_PADDING = re.compile(rb"\0*")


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


SCAN_ERRORS = (
    OSError, ValueError, EOFError, RuntimeError, zlib.error,
    lzma.LZMAError, zipfile.BadZipFile, tarfile.TarError,
)


def scan_decoded_parts(parts, depth):
    # Keep the joined view for split names and streams, and retain the
    # boundaries where an independent archive can begin.
    starts = []
    offset = 0
    for part in parts:
        starts.append(offset)
        offset += len(part)
    return scan_bytes(b"".join(parts), depth, starts=starts)


def padding_end(data, offset, starts, magic, alignment):
    end = ZERO_PADDING.match(data, offset).end()
    aligned = (end - offset) % alignment == 0
    if data.startswith(magic, end):
        if aligned:
            return end  # Consecutive streams share one expansion limit.
        # Zeros can belong to an independent member only if the next
        # stream starts at a boundary where it will be scanned separately.
        index = bisect_left(starts, end)
        if index == len(starts) or starts[index] != end:
            raise ValueError("invalid XZ padding")
    # Stop at valid padding before any zeros owned by the next member.
    for index in range(bisect_left(starts, offset), len(starts)):
        boundary = starts[index]
        if boundary > end:
            break
        if (boundary - offset) % alignment == 0:
            return boundary
    if not aligned:
        raise ValueError("invalid XZ padding")
    return end


def scan_gzip(data, depth, offset, starts):
    parts = []
    remaining = MAX_EXPANDED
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
        offset = padding_end(data, offset, starts, b"\x1f\x8b", 1)
    return scan_decoded_parts(parts, depth), offset


XZ_MAGIC = b"\xfd7zXZ\x00"
BZIP2_MAGIC = re.compile(rb"BZh[1-9]")


def has_tar_header(data, offset):
    # At nonzero offsets tarfile treats an invalid header as EOF.
    try:
        tarfile.TarInfo.frombuf(data[offset:offset + tarfile.BLOCKSIZE], tarfile.ENCODING, "surrogateescape")
    except tarfile.TarError:
        return False
    return True


def scan_compressed(data, depth, offset, boundaries, starts, *, xz):
    if depth > MAX_ARCHIVE_DEPTH:
        raise ArchiveLimitError("archive limit")
    parts = []
    remaining = MAX_EXPANDED
    while offset < len(data):
        if xz:
            decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=XZ_DECODER_MEMORY)
        else:
            decoder = bz2.BZ2Decompressor()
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
        # Always keep consecutive streams under one expansion limit, even
        # when their headers coincide with outer member boundaries.
        if xz:
            offset = padding_end(data, offset, starts, XZ_MAGIC, 4)
            if not data.startswith(XZ_MAGIC, offset):
                break
        elif not BZIP2_MAGIC.match(data, offset) or (offset in boundaries and has_tar_header(data, offset)):
            break
    return scan_decoded_parts(parts, depth), offset


def claim_range(starts, pending, start, end):
    """Remove covered boundaries and return offsets relative to the entry."""
    covered = starts[bisect_left(starts, start):bisect_left(starts, end)]
    pending.difference_update(covered)
    return [0] + [pos - start for pos in covered if pos > start]


def has_zip_directory(data, pos, record):
    # The directory immediately precedes the end record, regardless of
    # any prefix. Let ZipFile resolve ZIP64 sizes and offsets itself.
    locator = pos - zipfile.sizeEndCentDir64Locator
    if locator >= 0 and data.startswith(zipfile.stringEndArchive64Locator, locator):
        return True
    size = record[zipfile._ECD_SIZE]
    if size == 0:
        return (record[zipfile._ECD_ENTRIES_THIS_DISK] == record[zipfile._ECD_ENTRIES_TOTAL] == 0
                and record[zipfile._ECD_OFFSET] <= pos)
    return size <= pos and data.startswith(zipfile.stringCentralDir, pos - size)


def first_zip_header_end(data, stop):
    """Find the earliest complete local or central header and filename."""
    earliest = stop + 1
    for magic, layout, name_index in (
        (zipfile.stringFileHeader, zipfile.structFileHeader, zipfile._FH_FILENAME_LENGTH),
        (zipfile.stringCentralDir, zipfile.structCentralDir, zipfile._CD_FILENAME_LENGTH),
    ):
        size = struct.calcsize(layout)
        pos = 0
        while (pos := data.find(magic, pos, earliest)) != -1 and pos + size < earliest:
            length = struct.unpack_from(layout, data, pos)[name_index]
            if length:
                earliest = min(earliest, pos + size + length)
            pos += len(magic)
    return earliest


def in_zip_range(ranges, pos):
    # Probes move backwards. Discard ranges we have passed, checking the
    # greatest end first so overlapping ranges need no special handling.
    while ranges and pos < ranges[0][1]:
        heappop(ranges)
    return bool(ranges) and pos < -ranges[0][0]


def scan_zip(data, depth, starts, pending, scanned, trailing):
    stream = io.BytesIO(data)
    # Stored compression blocks can expose a literal end record even
    # though its directory is only available in the decoded data.
    covered = [(-end, start) for start, end in scanned]
    heapify(covered)
    metadata = []
    header_end = None
    unconfirmed = None
    total = 0

    def claim(start, end, metadata_end=None):
        if start <= previous:
            heappush(covered, (-end, start))
        # Extra fields and comments can contain real archives. Only
        # ignore signatures there when they lack a plausible directory.
        if metadata_end is not None and end < metadata_end and end <= previous:
            heappush(metadata, (-metadata_end, end))
        return claim_range(starts, pending, start, end)

    # Walk end records backwards so enclosing ZIPs claim their entries
    # first. A long suffix in the same member can put any earlier record
    # outside ZipFile's search window, even without a second ZIP.
    previous = data.rfind(zipfile.stringEndArchive)
    while previous != -1:
        pos = previous
        previous = data.rfind(zipfile.stringEndArchive, 0, pos)
        end = pos + zipfile.sizeEndCentDir
        if end > len(data):
            continue
        # An archive comment is encountered before its enclosing ZIP.
        # Defer errors only as far as the longest possible comment.
        if unconfirmed is not None and unconfirmed >= end + zipfile.ZIP_MAX_COMMENT:
            raise zipfile.BadZipFile("missing central directory")
        if in_zip_range(covered, pos):
            continue
        record = struct.unpack_from(zipfile.structEndArchive, data, pos)
        if not has_zip_directory(data, pos, record):
            if unconfirmed is None and not in_zip_range(metadata, pos):
                # A stray end signature alone does not imply a damaged ZIP.
                # Probes move backwards, so one header search suffices.
                if header_end is None:
                    header_end = first_zip_header_end(data, pos)
                if header_end <= pos:
                    unconfirmed = pos
            continue
        # Keep all local headers through the fixed end record. Comments
        # and trailing bytes remain available in the original data.
        stream.truncate(end)
        with zipfile.ZipFile(stream) as archive:
            start = directory = archive.start_dir
            for member in archive.infolist():
                start = min(start, member.header_offset)
                if contains_folder(member.filename.encode("utf-8")):
                    return True
                total += member.file_size
                if total > MAX_EXPANDED:
                    raise ArchiveLimitError("archive limit")
                # ZipFile validates the local header. Keep extra fields,
                # comments and gaps available for independent streams.
                with archive.open(member) as entry:
                    local = struct.unpack_from(zipfile.structFileHeader, data, member.header_offset)
                    name_end = member.header_offset + zipfile.sizeFileHeader + local[zipfile._FH_FILENAME_LENGTH]
                    payload = name_end + local[zipfile._FH_EXTRA_FIELD_LENGTH]
                    claim(member.header_offset, name_end, payload)
                    inside = claim(payload, payload + member.compress_size)
                    # Only stored data preserves outer byte offsets.
                    child_starts = inside if member.compress_type == zipfile.ZIP_STORED else (0,)
                    if member.file_size and scan_bytes(entry.read(), depth + 1, starts=child_starts):
                        return True
                # The central header repeats the filename. Use its on-disk
                # length since a Unicode extra field can change the name
                # returned by ZipFile. Leave comments and gaps pending.
                header = struct.unpack_from(zipfile.structCentralDir, data, directory)
                name_end = directory + zipfile.sizeCentralDir + header[zipfile._CD_FILENAME_LENGTH]
                next_header = name_end + len(member.extra) + len(member.comment)
                claim(directory, name_end, next_header)
                directory = next_header
        if start < 0 or start >= end:
            raise ValueError("invalid ZIP offset")
        # If this end record and comment cover the rightmost stray
        # signature, they also cover every intervening stray signature.
        if unconfirmed is not None and unconfirmed < end + record[zipfile._ECD_COMMENT_SIZE]:
            unconfirmed = None
        trailing.pop(start, None)

    if unconfirmed is not None:
        raise zipfile.BadZipFile("missing central directory")
    return False


def scan_bytes(data, depth=0, *, starts=(0,)):
    if contains_folder(data):
        return True
    if depth > MAX_ARCHIVE_DEPTH or len(data) > MAX_EXPANDED:
        raise ArchiveLimitError("archive limit")
    boundaries = set(starts)
    pending = boundaries.copy()
    scanned = []
    failed = set()
    trailing = {}
    stream = io.BytesIO(data)
    covered = 0
    for offset in starts:
        if offset < covered or offset not in pending:
            continue
        if has_tar_header(data, offset):
            stream.seek(offset)
            archive = tarfile.open(fileobj=stream, mode="r:")
            with archive:
                archive.ignore_zeros = True
                total = 0
                for member in archive:
                    if contains_folder(os.fsencode(member.name)):
                        return True
                    if (member.issym() or member.islnk()) and contains_folder(os.fsencode(member.linkname)):
                        return True
                    total += member.size
                    if total > MAX_EXPANDED:
                        raise ArchiveLimitError("archive limit")
                    # Delegate starts inside file data to the extracted file.
                    # Gaps and block padding still need independent checks.
                    claim_range(starts, pending, member.offset, member.offset_data)
                    if member.isfile():
                        start = member.offset_data
                        end = min(archive.offset, start + member.size)
                        scanned.append((start, end))
                        child_starts = claim_range(starts, pending, start, end)
                        if scan_bytes(archive.extractfile(member).read(), depth + 1, starts=child_starts):
                            return True
            continue

        try:
            if data.startswith(XZ_MAGIC, offset) or BZIP2_MAGIC.match(data, offset):
                found, covered = scan_compressed(
                    data, depth + 1, offset, boundaries, starts, xz=data.startswith(XZ_MAGIC, offset),
                )
            elif data.startswith(b"\x1f\x8b", offset):
                found, covered = scan_gzip(data, depth + 1, offset, starts)
            else:
                continue
        except SCAN_ERRORS:
            # A split ZIP can put a filename or compressed entry at a
            # member boundary. Only a validated ZIP can claim that start.
            if not offset or data.find(zipfile.stringFileHeader, 0, offset) < 0:
                raise
            failed.add(offset)
            continue
        if found or (offset == 0 and covered == len(data)):
            return found
        scanned.append((offset, covered))
        if covered < len(data) and covered not in boundaries:
            # Outside a member boundary, a separate ZIP must begin
            # exactly where the compressed run ended.
            trailing[covered] = offset
    if scan_zip(data, depth, starts, pending, scanned, trailing):
        return True
    if not pending.isdisjoint(failed) or not pending.isdisjoint(trailing.values()):
        raise ValueError("invalid compressed stream")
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
        except (ArchiveLimitError, *SCAN_ERRORS, subprocess.CalledProcessError):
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
