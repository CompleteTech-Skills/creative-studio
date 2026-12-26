#!/usr/bin/env python3
"""Run one named release gate; inherited failures stay visible.

Each test file in tests/ says where it runs, so a new test changes no shared list:

    RIG_GATE = 'animation-ik'                   one of the GATES below
    RIG_GATE = 'workflow:physics-backends.yml'  no gate; that workflow runs the file

A 3D test file (THREE_D_PREFIXES) has to say so, unless its name matches
WORKFLOW_PATTERNS. Every other test file runs in the compatibility gate, and also
in a gate that it names. Before any gate runs, the declarations of all files are
checked, without importing them. --list prints the files of a gate.
"""
import argparse
import ast
from fnmatch import fnmatchcase
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
GATES = ('schema-math', 'skinning', 'animation-ik', 'interoperability', 'operations-archive')
# The compatibility environment has no 3D packages, so these files never run there.
THREE_D_PREFIXES = ('test_rig_', 'test_model3d_', 'test_render3d_', 'test_animation3d_')
# These workflows run every test file that matches the pattern, now and later, so
# the files need no declaration. One that names a gate runs in both places.
WORKFLOW_PATTERNS = {'test_model3d_*.py': 'model3d-contracts.yml', '*lookdev*py': 'lookdev-pbr.yml'}


class GateError(ValueError):
    """The test files and the gates do not fit together."""


def declared(path):
    """Return the RIG_GATE text of a test file, or None, without importing the file."""
    source = path.read_bytes()
    if b'RIG_GATE' not in source:
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise GateError(f'cannot read RIG_GATE: {exc}') from exc
    stored = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
              and node.id == 'RIG_GATE' and isinstance(node.ctx, ast.Store)]
    if not stored:
        return None
    values = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and len(node.targets) == 1 and node.targets[0] is stored[0]]
    if len(stored) != 1 or not values or not (
            isinstance(values[0], ast.Constant) and isinstance(values[0].value, str)):
        raise GateError("set RIG_GATE once, at the top level, to plain text: RIG_GATE = 'animation-ik'")
    return values[0].value


def workflow_runs(text, name):
    """Tell whether a workflow runs the whole file tests/<name> with unittest."""
    lines = [re.sub(r'(^|\s)#.*', '', line) for line in text.replace('\\\n', ' ').splitlines()]
    script = '\n'.join(lines)
    # Inline Python: discover("tests", pattern) with the file name in quotes.
    if (re.search(r"""defaultTestLoader\.discover\(\s*['"]tests['"]""", script)
            and re.search(rf"""(['"]){re.escape(name)}\1""", script)):
        return True
    for line in lines:
        words = re.findall(r"""[^\s'"]+""", line)
        if 'unittest' not in words:
            continue
        options = dict(zip(words, words[1:]))
        if 'discover' in words:
            if options.get('-s') == 'tests' and fnmatchcase(name, options.get('-p', 'test*.py')):
                return True
        elif name.removesuffix('.py') in words:
            return True
    return False


def collect(root=ROOT):
    """Return {gate: file names} and {file name: workflow}, or raise GateError with every problem."""
    names = sorted(path.name for path in (root / 'tests').iterdir()
                   if path.name.startswith('test_') and path.name.endswith('.py'))
    gates = {gate: [] for gate in ('compatibility', *GATES)}
    elsewhere, problems = {}, []
    for name in names:
        three_d = name.startswith(THREE_D_PREFIXES)
        try:
            gate = declared(root / 'tests' / name)
            if gate is None and three_d:
                gate = next((f'workflow:{workflow}' for pattern, workflow in WORKFLOW_PATTERNS.items()
                             if fnmatchcase(name, pattern)), None)
                if gate is None:
                    raise GateError("names no gate. Add a line such as RIG_GATE = 'animation-ik'; "
                                    f'the gates are {", ".join(GATES)}')
            if three_d and gate.startswith('workflow:'):
                workflow = gate.removeprefix('workflow:')
                path = root / '.github/workflows' / workflow
                if not re.fullmatch(r'[\w.-]+\.ya?ml', workflow) or not path.is_file():
                    raise GateError(f'names a workflow that does not exist: {workflow!r}')
                if not workflow_runs(path.read_text(encoding='utf-8'), name):
                    raise GateError(f'is left to {workflow}, but nothing there runs it with unittest')
                elsewhere[name] = workflow
            elif gate in GATES:
                gates[gate].append(name)
            elif gate is not None:
                raise GateError(f'names an unknown gate {gate!r}; the gates are {", ".join(GATES)}')
            if not three_d:
                gates['compatibility'].append(name)
        except GateError as exc:
            problems.append(f'tests/{name}: {exc}')
    if problems:
        raise GateError('\n'.join(problems))
    return gates, elsewhere


def load(names, tests=ROOT / 'tests'):
    """Load the files in the given order; a file without a single test is an error."""
    suite = unittest.TestSuite()
    for name in names:
        found = unittest.defaultTestLoader.discover(str(tests), pattern=name)
        if not found.countTestCases():
            raise GateError(f'tests/{name}: contains no tests')
        suite.addTests(found)
    return suite


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gate', choices=['compatibility', *GATES])
    parser.add_argument('--list', action='store_true', help='print the test files of the gate and stop')
    args = parser.parse_args()
    try:
        names = collect()[0][args.gate]
        if not names:
            raise GateError(f'gate {args.gate} has no test files')
        if args.list:
            print('\n'.join(names))
            return 0
        sys.path.insert(0, str(ROOT / 'tests'))
        sys.path.insert(0, str(ROOT / 'scripts'))
        suite = load(names)
    except GateError as exc:
        print(f'The test files do not fit the gates:\n{exc}', file=sys.stderr)
        return 1
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
