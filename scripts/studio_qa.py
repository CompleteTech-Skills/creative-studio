"""List the studio QA contracts and validate rubrics and provenance ledgers (read-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, portable_name, require
from studio_qa_contracts import (ASSURANCE, EVIDENCE_SCOPES, KINDS, LEDGER, LIMITS, ORIGIN_LABELS, RUBRIC, SEVERITIES,
                                 VERIFICATION_CODES, VERSION, recorded_files, rule_catalog, validate_contract)


def capabilities():
    """Describe the contracts; the result is the same on every machine."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), rules=rule_catalog(),
                evidence_scopes=list(EVIDENCE_SCOPES), severities=list(SEVERITIES), origin_labels=list(ORIGIN_LABELS),
                verification_codes=VERIFICATION_CODES, assurance=ASSURANCE, limits=LIMITS,
                implemented=['strict-contract-validation', 'hash-chain-validation',
                             'hash-bound-payload-verification', 'orphan-output-scan'],
                not_implemented=['image-measurement', 'mesh-measurement', 'ledger-recording',
                                 'stale-review-detection', 'ledger-signing'],
                network_calls=False)


def _fail(code, asset, **details):
    raise RigError(code, VERIFICATION_CODES[code], asset=asset, stage='studio-qa', **details)


def _reject_links(root, name):
    """Refuse a link in any component, before a lookup that would follow or skip it."""
    path = root
    for part in PurePosixPath(portable_name(name)).parts:
        path /= part
        if path.is_symlink() or getattr(path, 'is_junction', bool)():
            _fail('SYMLINK_REJECTED', name)
    return path


def scan_files(root, folder):
    """List every regular file under root/folder as a root-relative path, refusing links."""
    top = _reject_links(root, folder)
    require(top.is_dir(), 'STUDIO_QA_FOLDER', 'Choose an existing folder.', asset=folder, stage='studio-qa')
    files, pending, seen = [], [(top, folder)], 0
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as items:
            for item in items:
                name = prefix + '/' + item.name
                seen += 1
                require(seen <= LIMITS['scanned_items'], 'STUDIO_QA_LIMIT', 'The folder has too many items.',
                        asset=folder, stage='studio-qa', expected=LIMITS['scanned_items'])
                # Test for a link first. is_file() is false for a dangling link and for a link to a
                # folder, so a file test alone would skip both without a word.
                if item.is_symlink() or getattr(item, 'is_junction', bool)():
                    _fail('SYMLINK_REJECTED', name)
                if item.is_dir(follow_symlinks=False):
                    pending.append((Path(item.path), name))
                else:
                    require(item.is_file(follow_symlinks=False), 'STUDIO_QA_FILE_TYPE',
                            'The folder contains something other than files and folders.', asset=name,
                            stage='studio-qa')
                    files.append(name)
    return sorted(files)


def verify_files(value, root, outputs=None):
    """Compare the newest record of every path with the bytes under root."""
    files = recorded_files(value)
    if outputs is not None:
        require(value['kind'] == LEDGER, 'STUDIO_QA_KIND', 'Only a provenance ledger records outputs.',
                stage='studio-qa')
        orphans = [name for name in scan_files(root, outputs) if name not in files]
        if orphans:
            _fail('ORPHAN_OUTPUTS', outputs, expected=0, observed=dict(count=len(orphans), first=orphans[:20]))
    for name, expected in files.items():
        _reject_links(root, name)
        digest = hashlib.sha256()
        with open_payload(root, name) as (stream, info):
            remaining = info.st_size
            require(remaining <= LIMITS['file_bytes'], 'STUDIO_QA_LIMIT', 'The file is too large.', asset=name,
                    stage='studio-qa', expected=LIMITS['file_bytes'], observed=remaining)
            # Stop at the opened size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            _fail('SHA_MISMATCH', name, expected=expected, observed=digest.hexdigest())
    return len(files)


def validate_file(path, root=None, outputs=None):
    """Validate one document and, when a root is given, the files it records."""
    path = Path(path)
    require(root is not None or outputs is None, 'STUDIO_QA_ROOT', '--outputs needs --root.', stage='studio-qa')
    if root is not None:
        root = Path(root).resolve()
        require(root.is_dir(), 'STUDIO_QA_ROOT', 'Choose an existing project directory.', stage='studio-qa')
    with open_payload(path.parent.resolve(), path.name) as (stream, _):
        # decode_json rejects NaN and Infinity, numbers that overflow to infinity, and duplicate keys.
        value = validate_contract(decode_json(stream.read(MAX_JSON_BYTES + 1)))
    result = dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                  contract_valid=True)
    if value['kind'] == RUBRIC:
        result.update(evidence_scope=value['evidence_scope'], rules=len(value['rules']), measurements_run=False)
    else:
        result.update(chain_valid=True, entries=len(value['entries']),
                      head_sha256=value['entries'][-1]['entry_sha256'], assurance=ASSURANCE)
    files = None if root is None else verify_files(value, root, outputs)
    return dict(result, payloads_verified=files is not None, files=files, orphans_checked=outputs is not None,
                network_calls=False)


def _report(exc):
    """An operating-system message can hold an absolute path, so keep only its reason."""
    cause = exc if isinstance(exc, OSError) else exc.__cause__
    if not isinstance(cause, OSError):
        return exc.report
    message = 'Cannot read the file or folder: ' + (cause.strerror or type(cause).__name__)
    return dict(getattr(exc, 'report', dict(code='STUDIO_QA_IO')), message=message)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List contracts, rules and verification codes.')
    validate = commands.add_parser('validate', help='Validate one rubric or provenance ledger.')
    validate.add_argument('--file', required=True, help='Rubric or ledger JSON document.')
    validate.add_argument('--root', help='Also check the recorded files under this project directory.')
    validate.add_argument('--outputs', help='With --root: a folder in it that may hold only recorded files.')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root, args.outputs)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        print(json.dumps(dict(ok=False, error=_report(exc)), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
