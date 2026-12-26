"""Describe the optical glass catalog and lens prescription contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from optics_contracts import (AIR, CATALOG, CONVENTIONS, FORMULAS, KINDS, LIMITS, LINES_NM, PRESCRIPTION,
                              RESERVED_MEDIA, STAGE, SURFACE_TYPES, TOLERANCES, VERSION, back_focal_length_m,
                              check_prescription, file_references, standard_catalog, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require

MAX_RECORD_BYTES = LIMITS['record_bytes']


def capabilities():
    """Report the contracts, names and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                standard_glasses=[glass['id'] for glass in standard_catalog()['glasses']], formulas=list(FORMULAS),
                surface_types=list(SURFACE_TYPES), spectral_lines_nm=LINES_NM, incident_medium=AIR,
                reserved_media=list(RESERVED_MEDIA), limits=LIMITS, tolerances=TOLERANCES,
                implemented=['strict-contract-validation', 'hash-bound-file-verification', 'linked-catalog-checks',
                             'standard-glasses', 'refractive-index', 'surface-shape', 'paraxial-focus'],
                not_implemented=['ray-tracing', 'aberrations', 'lens-meshes', 'diagrams', 'caustics',
                                 'blender-materials'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'OPTICS_IO'
        if isinstance(exc, RigError) and code.startswith('OPTICS_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('OPTICS_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _decode(payload, where):
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _read_record(folder, name):
    where = '--file'
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'OPTICS_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset=where, expected=MAX_RECORD_BYTES)
    return _decode(payload, where)


def _verify_file(root, item, where, keep=False):
    """Check the exact bytes of one declared file; return them if keep is set."""
    digest, remaining, kept = hashlib.sha256(), item['bytes'], []
    with _open(root, item['path'], where) as (stream, info):
        require(info.st_size == remaining, 'OPTICS_SIZE', 'File size does not match its declaration.', stage=STAGE,
                asset=where, expected=remaining, observed=info.st_size)
        # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
        while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
            remaining -= len(chunk)
            digest.update(chunk)
            if keep:
                kept.append(chunk)
    require(digest.hexdigest() == item['sha256'], 'OPTICS_HASH', 'File content does not match its declared SHA-256.',
            stage=STAGE, asset=where)
    return b''.join(kept)


def _verify(root, value, checked):
    """Check every file of a valid record and of the catalog it links to; return that catalog or None."""
    catalog = None
    for where, item in file_references(value):
        # The catalog is always read, because its content is needed. Any other file with the same declaration
        # is checked once.
        link, declared = where == '/glass_catalog', tuple(item[name] for name in ('path', 'sha256', 'bytes'))
        if link or declared not in checked:
            payload = _verify_file(root, item, where, link)
            checked.add(declared)
        if link:
            catalog = _decode(payload, where)
            require(isinstance(catalog, dict) and catalog.get('kind') == CATALOG, 'OPTICS_KIND',
                    'This file holds another kind of record.', stage=STAGE, asset=where, expected=CATALOG)
            try:
                _verify(root, validate_contract(catalog), checked)
            except RigError as exc:
                # Put the place of the catalog in front of the place inside it.
                report = exc.report
                raise RigError(report['code'], report['message'], stage=STAGE,
                               asset=f"{where}#{report['asset'] or ''}", expected=report['expected'],
                               observed=report['observed']) from None
    return catalog


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'OPTICS_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def _load(path, root):
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value, checked = validate_contract(_read_record(folder, path.name)), set()
    catalog = _verify(root, value, checked)
    if value['kind'] == CATALOG:
        catalog = value
    elif catalog is None:
        catalog = standard_catalog()  # validate_contract has already checked the prescription against it.
    else:
        check_prescription(value, catalog)
    return value, catalog, len(checked)


def load(path, root=None):
    """Return one checked record and its glass catalog; for a catalog, both are the same record."""
    return _load(path, root)[:2]


def validate_file(path, root=None):
    """Validate one record, the catalog it links to and the exact bytes of every file they declare under root."""
    value, catalog, files = _load(path, root)
    result = dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                  contract_valid=True, files_verified=True, files=files, payload_contents_checked=False,
                  rays_traced=False, network_calls=False)
    if value['kind'] == PRESCRIPTION:
        wave = next(line['wavelength_nm'] for line in value['spectral_lines'] if line['id'] == value['primary_line'])
        tilted = any(surface['tilt_x_deg'] for surface in value['surfaces'])
        result['paraxial_back_focal_length_m'] = None if tilted else back_focal_length_m(value, catalog, wave)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Glass catalog or lens prescription JSON record.')
    validate.add_argument('--root', help='Folder that every referenced path starts from (default: folder of --file).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
