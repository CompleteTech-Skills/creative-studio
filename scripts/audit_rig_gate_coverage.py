#!/usr/bin/env python3
"""Audit test-file coverage across the rig gates and explicit workflow runs.

This is a read-only, standard-library audit. It parses the literal GROUPS
assignment as syntax rather than importing the gate runner or any tests.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import json
from pathlib import Path
import re
import sys

PREFIXES = ("test_rig_", "test_model3d_", "test_render3d_", "test_animation3d_")
DISCOVER = re.compile(r"(?:unittest\s+discover|defaultTestLoader\.discover)\b")
PATTERN = re.compile(
    r"(?:-p\s+(?:'([^']+)'|\"([^\"]+)\"|([^\s|]+))|"
    r"pattern\s*=\s*'([^']+)'|pattern\s*=\s*\"([^\"]+)\")"
)
MODULE = re.compile(r"(?:unittest\s+-v\s+|loadTestsFromName\(['\"])(test_[A-Za-z0-9_]+)")


def _groups(path: Path) -> dict[str, list[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "GROUPS" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict) or not all(
                isinstance(k, str) and isinstance(v, list) and all(isinstance(x, str) for x in v)
                for k, v in value.items()
            ):
                raise ValueError("GROUPS must be a literal mapping of gate names to filename lists")
            return value
    raise ValueError(f"literal GROUPS assignment not found in {path}")


def _compatibility(filename: str) -> bool:
    return not filename.startswith(PREFIXES)


def _workflow_coverage(root: Path, files: list[str]) -> tuple[dict[str, list[str]], list[dict[str, str]]]:
    covered: dict[str, set[str]] = {}
    ambiguous: list[dict[str, str]] = []
    for workflow in sorted((root / ".github" / "workflows").glob("*.yml")):
        source = workflow.read_text(encoding="utf-8")
        # Only inspect test-runner lines, avoiding artifact paths and comments.
        for line_number, line in enumerate(source.splitlines(), 1):
            if "unittest" not in line and "loadTestsFromName" not in line:
                continue
            patterns = [next(group for group in match if group) for match in PATTERN.findall(line)]
            modules = MODULE.findall(line)
            # Optional suites are intentionally outside the top-level test
            # inventory audited here. Their literal selectors are clear, not
            # ambiguous coverage of top-level files.
            if "tests/optional" in line or "tests\\optional" in line:
                continue
            if patterns:
                for pattern in patterns:
                    # Optional suites are a separate inventory, not top-level
                    # test files. Do not claim them as coverage of this list.
                    if "/" in pattern or "\\" in pattern:
                        continue
                    matches = [name for name in files if fnmatch.fnmatchcase(name, pattern)]
                    if not matches:
                        ambiguous.append({"workflow": workflow.name, "line": str(line_number),
                                          "selection": pattern,
                                          "reason": "static pattern matches no top-level test file"})
                        continue
                    for name in matches:
                        covered.setdefault(name, set()).add(workflow.name)
            elif modules:
                for module in modules:
                    name = module + ".py"
                    if name in files:
                        covered.setdefault(name, set()).add(workflow.name)
                    else:
                        ambiguous.append({"workflow": workflow.name, "line": str(line_number),
                                          "selection": module,
                                          "reason": "explicit module is not a top-level test file"})
            elif DISCOVER.search(line):
                ambiguous.append({"workflow": workflow.name, "line": str(line_number),
                                  "selection": line.strip(),
                                  "reason": "test discovery has no literal pattern on this line"})
    return {name: sorted(workflows) for name, workflows in sorted(covered.items())}, ambiguous


def audit(root: Path) -> tuple[dict, int]:
    """Return a JSON-ready report and status (1 when confirmed gaps exist)."""
    root = Path(root)
    groups = _groups(root / "scripts" / "test_rig_gate.py")
    test_dir = root / "tests"
    files = sorted(path.name for path in test_dir.glob("test_*.py") if path.is_file())
    listed = {name for names in groups.values() for name in names}
    missing = sorted(name for name in listed if name not in files)
    duplicates = {
        gate: sorted({name for name in names if names.count(name) > 1})
        for gate, names in sorted(groups.items())
        if len(names) != len(set(names))
    }
    compatibility = {name for name in files if _compatibility(name)}
    # A compatibility file can also intentionally appear in a 3D gate.
    gate_covered = set(listed) | compatibility
    workflow_covered, ambiguous = _workflow_coverage(root, files)
    prefixed = {name for name in files if name.startswith(PREFIXES)}
    unassigned = sorted(name for name in prefixed if name not in gate_covered and name not in workflow_covered)
    report = {
        "gate_files": {gate: sorted(names) for gate, names in sorted(groups.items())},
        "compatibility_files": sorted(compatibility),
        "workflow_files": workflow_covered,
        "missing_listed_files": missing,
        "unassigned_prefixed_tests": unassigned,
        "duplicate_entries_within_gate": duplicates,
        "ambiguous_workflow_selections": ambiguous,
    }
    return report, int(bool(missing or unassigned or duplicates))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="repository root (defaults to this script's repository)")
    args = parser.parse_args(argv)
    try:
        report, status = audit(args.root)
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"audit error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
