"""Standard-library helpers shared by the 2D vector rig and clip contracts."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import unicodedata

from rig_contracts import obj
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, portable_name

EASING_MODES = ('hold', 'linear', 'cubic-bezier')
_END = r'(?![\s\S])'


def schema_records(file_bytes):
    """Return the shared identifier, version and file record schemas."""
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + _END)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + _END)
    character = r'[^/\\:<>"|?*\x00-\x1f\x7f\ud800-\udfff'
    component = character + ']*' + character + r' .]'
    path = dict(type='string', minLength=1, maxLength=1024,
                pattern='^(?!~)' + component + '(?:/' + component + ')*' + _END)
    file = obj(dict(path=path, sha256=dict(type='string', pattern='^[0-9a-f]{64}' + _END),
                    bytes=dict(type='integer', minimum=1, maximum=file_bytes)))
    return identifier, version, file


def extension_schema(identifier, file_ref, arr):
    """Build the compatible extension list schema using contract-local builders."""
    return arr(obj(dict(namespace=identifier, payload=file_ref)), 0, 32)


def check_structure(value, schema, *, code, stage, pointer):
    """Validate with strict JSON integers and redacted, contract-compatible errors."""
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError(code.replace('_SCHEMA', '_DEPENDENCY'), 'Install jsonschema from requirements-delivery.txt or '
                       'requirements-rig.txt for contract validation.', stage=stage) from exc
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    try:
        error = next(validators.extend(Draft202012Validator, type_checker=strict)(schema).iter_errors(value), None)
    except ValueError as exc:
        raise RigError(code, 'A number is far outside its allowed range.', stage=stage) from exc
    if error is None:
        return
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message, expected = error.message, None
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', list(error.schema['properties'])
    raise RigError(code, message, stage=stage, expected=expected, asset=pointer(error.absolute_path))


def check_files(references, check):
    """Check portable NFC paths, case aliases and identical file records."""
    files, aliases = {}, {}
    for asset, item in references:
        path = item['path']
        try:
            portable = portable_name(path, profile='scene3d') == unicodedata.normalize('NFC', path)
        except RigError:
            portable = False
        check(portable and aliases.setdefault(path.casefold(), path) == path, 'PATH',
              'Paths must be portable, use Unicode NFC and not differ only by letter case.', asset)
        check(files.setdefault(path, item) == item, 'HASH_CONFLICT',
              'Conflicting records for the same path.', asset)


def read_bytes(path, *, stage, code, option=None, max_bytes=MAX_JSON_BYTES, os_module=os,
               open_payload_fn=open_payload):
    """Read a bounded regular file while keeping local paths out of errors."""
    reason = f'Give {option} the path of a regular file, not a folder or a symbolic link.' if option else \
        'Give --file the path of a regular file, not a folder or a symbolic link.'
    try:
        info = os_module.lstat(path)
        path = Path(path)
        folder = Path(os_module.path.realpath(path.parent, strict=True))
        if stat.S_ISREG(info.st_mode) and folder.is_dir():
            with open_payload_fn(folder, path.name) as (stream, _):
                return stream.read(max_bytes + 1)
    except (OSError, RuntimeError, ValueError) as exc:
        failure = exc if isinstance(exc, OSError) else exc.__cause__
        if isinstance(failure, OSError) and failure.strerror:
            reason = f'{option}: {failure.strerror}' if option else failure.strerror
    message = ('Cannot read the document. ' + reason) if option else ('Cannot read the document: ' + reason)
    raise RigError(code, message, stage=stage)


def decode_document(path, *, stage, file_code, option=None, redact_duplicate=False, max_bytes=MAX_JSON_BYTES,
                    os_module=os, open_payload_fn=open_payload):
    payload = read_bytes(path, stage=stage, code=file_code, option=option, max_bytes=max_bytes,
                         os_module=os_module, open_payload_fn=open_payload_fn)
    try:
        return decode_json(payload)
    except RigError as exc:
        if option is None and not (redact_duplicate and exc.report['code'] == 'RIG_JSON_DUPLICATE'):
            raise
        duplicate = redact_duplicate and exc.report['code'] == 'RIG_JSON_DUPLICATE'
        message = 'A JSON object repeats a key.' if duplicate else exc.report['message']
        prefix = f'{option}: ' if option is not None else ''
        raise RigError(exc.report['code'], f'{prefix}{message}', stage=stage) from exc
