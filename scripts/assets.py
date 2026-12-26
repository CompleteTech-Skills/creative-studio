#!/usr/bin/env python3
"""Work with a local asset library: exact versions, tags, collections and storage.

Results are JSON on standard output and failures are JSON on standard error.
Exit status: 0 done, 1 the operation failed, 2 the request was refused.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys

from asset_library import read_source_bytes
from asset_library_operations import (MAX_REQUEST_BYTES, OPERATIONS, AssetOperations, capabilities,
                                      create_library, fail, host_reason, local_path, public_report)
from rig_errors import RigError, decode_json

GROUPS = {
    'library': 'Create or check a library.', 'metadata': 'Read or change notes and favorites.',
    'tags': 'Change tags.', 'collections': 'Read or replace collections.',
    'version': 'Compare and select versions.', 'storage': 'Inspect and repair storage.',
}
# Fields without a flag, such as a manifest, come from the --request file.
FLAGS = {
    'asset_id': ('--asset', dict(metavar='ID', help='Asset ID.')),
    'limit': ('--limit', dict(type=int, metavar='N', help='Print at most N references.')),
    'expected_revision': ('--expected-revision', dict(type=int, metavar='N', help=(
        'The revision you last read. The change is refused if the library has a newer one.'))),
    'note': ('--note', dict(metavar='TEXT', help='New note; it replaces the old one.')),
    'favorite': ('--favorite', dict(action=argparse.BooleanOptionalAction, help='Set or clear the favorite mark.')),
    'tags': ('--tag', dict(action='append', metavar='TAG', help='A tag; repeat the flag for more.')),
    'collections': ('--collection', dict(action='append', metavar='ID', help=(
        'A collection ID; repeat the flag for more. An empty list needs a request file.'))),
    'reason': ('--reason', dict(metavar='TEXT', help='Why this version is selected.')),
    'plan_sha256': ('--plan-sha256', dict(metavar='DIGEST', help='The plan_sha256 that a dry run printed.')),
}
REFERENCE = {'id': ('--asset', 'ID', 'Asset ID.'), 'version': ('--version', 'X.Y.Z', 'Exact version.'),
             'sha256': ('--sha256', 'DIGEST', 'Manifest SHA-256 of that version.')}
REFUSED = {'LIBRARY_OPERATIONS_' + code for code in ('REQUEST', 'APPLY', 'PATH')} | {'LIBRARY_VERSION_CONSUMER'}


class Parser(argparse.ArgumentParser):
    def __init__(self, **options):
        # An abbreviated --apply would be easy to give by accident.
        super().__init__(allow_abbrev=False, **options)

    def error(self, message):
        fail('REQUEST', message)


def _command(commands, name, operation, summary, fields=(), changes=False, library=True):
    child = commands.add_parser(name, help=summary, description=summary)
    child.set_defaults(operation=operation)
    if library:
        child.add_argument('--library', required=True, metavar='FOLDER', help='The library folder.')
    for field in fields:
        if field == 'reference':
            for flag, metavar, text in REFERENCE.values():
                child.add_argument(flag, metavar=metavar, help=text)
        elif field in FLAGS:
            flag, options = FLAGS[field]
            child.add_argument(flag, dest=field, default=None, **options)
    if fields:
        child.add_argument('--request', metavar='FILE',
                           help='JSON object with any of these fields: ' + ', '.join(fields) + '.')
    child.add_argument('--output', metavar='FILE', help='Also write the result to this new file.')
    if changes:
        choice = child.add_mutually_exclusive_group()
        choice.add_argument('--apply', action='store_true', help='Make the change.')
        choice.add_argument('--dry-run', action='store_true', help='Check the change and print it without making it.')


def parser():
    root = Parser(prog='assets', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = root.add_subparsers(dest='command', required=True, metavar='COMMAND')
    _command(commands, 'capabilities', 'capabilities', 'List the operations; opens no library.', library=False)
    groups = {}
    for name, summary in GROUPS.items():
        group = commands.add_parser(name, help=summary, description=summary)
        groups[name] = group.add_subparsers(dest='action', required=True, metavar='ACTION')
    _command(groups['library'], 'create', 'library.create', 'Create a new private library folder.', changes=True)
    for operation, item in OPERATIONS.items():
        group, _, action = operation.rpartition('.')
        _command(groups[group] if group else commands, action, operation, item.summary,
                 (*item.required, *item.optional), item.changes)
    return root


def _request(args):
    """Join the flags and the request file; naming one field twice is refused."""
    item = OPERATIONS[args.operation]
    fields = (*item.required, *item.optional)
    given = {field: getattr(args, field) for field in fields if getattr(args, field, None) is not None}
    if 'reference' in fields:
        reference = {name: getattr(args, flag[2:]) for name, (flag, _, _) in REFERENCE.items()}
        named = [name for name, value in reference.items() if value is not None]
        if named and len(named) < len(reference):
            fail('REQUEST', 'An exact version needs --asset, --version and --sha256 together.')
        if named:
            given['reference'] = reference
    if getattr(args, 'request', None) is None:
        return given
    path = local_path(args.request)
    try:
        value = decode_json(read_source_bytes(path, MAX_REQUEST_BYTES))
    except RigError as exc:
        fail('REQUEST', 'The request file cannot be used: ' + public_report(exc)['message'])
    if not isinstance(value, dict):
        fail('REQUEST', 'The request file must hold a JSON object.')
    if value.keys() & given.keys():
        fail('REQUEST', 'A field is given both by a flag and in the request file.',
             observed=sorted(value.keys() & given.keys()))
    return {**value, **given}


def _reserve(args):
    """Create the report file before the operation, so its name cannot fail later."""
    target = local_path(args.output)
    if getattr(args, 'library', None) is not None:
        # An unknown file among the library's records makes it unreadable.
        root = local_path(args.library)
        if root.exists() and any(parent.samefile(root) for parent in target.parents):
            fail('PATH', 'The output file must be outside the library.')
    try:
        return target, target.open('xb')
    except OSError as exc:
        fail('PATH', 'The output file must be new and writable: ' + host_reason(exc) + '.')


def _execute(args):
    options = dict(apply=getattr(args, 'apply', False), dry_run=getattr(args, 'dry_run', False))
    if args.operation == 'capabilities':
        return dict(ok=True, schema_version=1, operation='capabilities', applied=False, result=capabilities())
    if args.operation == 'library.create':
        return dict(ok=True, **create_library(args.library, **options))
    request = _request(args)
    return dict(ok=True, **AssetOperations(args.library).execute(args.operation, request, **options))


def run(argv=None):
    """Run one command and return its JSON document."""
    args = parser().parse_args(argv)
    if args.output is None:
        return _execute(args)
    target, stream = _reserve(args)
    document = None
    try:
        with stream:
            document = _execute(args)
            stream.write(json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8') + b'\n')
    except BaseException as exc:
        try:
            target.unlink()
        except OSError:
            pass
        if document is not None and isinstance(exc, Exception):
            fail('REPORT', 'The operation finished, but its output file could not be written: '
                 + host_reason(exc) + '.', observed=document, correction='Do not repeat the operation.')
        raise
    return document


def main(argv=None):
    try:
        document = run(argv)
    except RigError as exc:
        report = public_report(exc)
    except (OSError, sqlite3.Error) as exc:
        report = RigError('LIBRARY_OPERATIONS_IO', 'The library or a file cannot be used: '
                          + host_reason(exc) + '.', stage='asset-operations').report
    else:
        print(json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    print(json.dumps(dict(ok=False, error=report), indent=2), file=sys.stderr)
    return 2 if report['code'] in REFUSED else 1


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    raise SystemExit(main())
