#!/usr/bin/env python3
"""Reject absolute local paths in added lines, or in every tracked text file."""

import argparse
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
    if filename and SAFE_FILENAME.fullmatch(filename) and not LOCAL_PATH.search(b"/" + filename):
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


def is_known_text(line, start):
    prefix = line[:start].lstrip()
    if prefix == BUILD_FLAG:
        return line[start:].rstrip() == BLENDER_BUILD
    if prefix.startswith(b'"stdout": "Blender 4.5.3 LTS') and prefix.endswith(rb"\n\t" + BUILD_FLAG):
        return line.startswith(BLENDER_BUILD + rb"\n\tbuild system:", start)
    reviewer = REVIEWER_FIELDS.get(prefix)
    return reviewer is not None and line.startswith(reviewer, start)


def report_tracked(commit):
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
    parser.add_argument("--tracked", metavar="COMMIT", help="scan every text file of one commit")
    args = parser.parse_args()
    if args.tracked is None and args.head is None:
        parser.error("give a base and a head commit, or --tracked COMMIT")
    if args.tracked is not None and args.base is not None:
        parser.error("--tracked takes no base or head commit")

    try:
        if args.tracked is not None:
            commit = git_output("rev-parse", "--verify", "--end-of-options", args.tracked + "^{commit}")
            return finish(report_tracked(commit))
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
