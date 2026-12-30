"""Offline validation boundary for FreeCAD inspection replies.

Inspection data is accepted only as bounded JSON tied to the captured source
digest. It is protocol data, not evidence that FreeCAD opened a document.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from opencad_contracts import LIMITS
from rig_errors import RigError, decode_json, require, sha256_and_size

MAX_REPLY_BYTES = 1024 * 1024
SUPPORTED_TYPES = frozenset({'App::Part', 'PartDesign::Body', 'Part::Feature'})
PARAMETER_TYPES = frozenset({'VarSet', 'Spreadsheet'})


class FreeCADError(RigError):
    """Shared diagnostic with a convenient code property for callers."""

    @property
    def code(self):
        return self.report['code']


def _require(condition, code, message, **details):
    if not condition:
        raise FreeCADError(code, message, stage='opencad-freecad', **details)


def find_freecadcmd():
    """Find a locally installed FreeCAD command without invoking a shell."""
    for name in ('freecadcmd', 'FreeCADCmd', 'freecadcmd.exe', 'FreeCADCmd.exe'):
        found = shutil.which(name)
        if found:
            return found
    return None


def validate_inspection_bytes(payload, source_sha256, overrides=None):
    """Validate bounded worker JSON against a captured source identity."""
    _require(isinstance(payload, (bytes, bytearray)), 'OPENCAD_FREECAD_PROTOCOL',
             'Inspection reply must be bytes.')
    if overrides is None:
        overrides = {}
    _require(isinstance(source_sha256, str) and len(source_sha256) == 64
             and all(ch in '0123456789abcdef' for ch in source_sha256),
             'OPENCAD_FREECAD_SOURCE', 'Captured source SHA-256 is invalid.')
    try:
        value = decode_json(bytes(payload), max_bytes=MAX_REPLY_BYTES, strict_container_depth=True)
    except RigError as exc:
        raise FreeCADError(exc.report['code'], str(exc), stage='opencad-freecad') from exc
    _require(isinstance(value, dict) and set(value) == {
        'protocol_version', 'source_sha256', 'tool', 'objects', 'parameters'},
        'OPENCAD_FREECAD_PROTOCOL', 'Inspection reply fields are invalid.')
    _require(type(value['protocol_version']) is int and value['protocol_version'] == 1,
             'OPENCAD_FREECAD_PROTOCOL', 'Unsupported inspection protocol version.')
    _require(value['source_sha256'] == source_sha256, 'OPENCAD_FREECAD_SOURCE',
             'Inspection reply does not match the captured source digest.')
    tool = value['tool']
    _require(isinstance(tool, dict) and set(tool) == {'name', 'version'}
             and tool.get('name') == 'FreeCAD' and isinstance(tool.get('version'), str)
             and 0 < len(tool['version']) <= 128,
             'OPENCAD_FREECAD_PROTOCOL', 'FreeCAD tool identity is invalid.')
    objects = value['objects']
    params = value['parameters']
    _require(isinstance(objects, list) and len(objects) <= LIMITS['parts'],
             'OPENCAD_LIMIT', 'Inspection object count exceeds the part limit.')
    _require(isinstance(params, list) and len(params) <= LIMITS['parameters'],
             'OPENCAD_LIMIT', 'Inspection parameter count exceeds the parameter limit.')
    ids = set()
    parents = {}
    for item in objects:
        _require(isinstance(item, dict) and set(item) == {'id', 'type', 'parent_id'},
                 'OPENCAD_FREECAD_PROTOCOL', 'Inspection object fields are invalid.')
        ident = item['id']
        _require(isinstance(ident, str) and 1 <= len(ident) <= 128
                 and ident[0] in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
                 and all(ch in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._:-'
                         for ch in ident),
                 'OPENCAD_FREECAD_OBJECT', 'Object identifier is invalid.')
        _require(ident not in ids, 'OPENCAD_FREECAD_OBJECT', 'Object identifiers must be unique.', asset=ident)
        _require(isinstance(item['type'], str) and item['type'] in SUPPORTED_TYPES, 'OPENCAD_FREECAD_OBJECT',
                 'Object type is not supported.', asset=ident)
        parent = item['parent_id']
        _require(parent is None or isinstance(parent, str), 'OPENCAD_FREECAD_OBJECT',
                 'Parent identifier must be a string or null.', asset=ident)
        ids.add(ident)
        parents[ident] = parent
    for ident, parent in parents.items():
        _require(parent is None or parent in ids, 'OPENCAD_FREECAD_PARENT',
                 'Object parent does not exist.', asset=ident)
        _require(parent != ident, 'OPENCAD_FREECAD_PARENT', 'Object hierarchy cannot contain cycles.', asset=ident)
        visited = {ident}
        cursor = parent
        while cursor is not None:
            _require(cursor not in visited, 'OPENCAD_FREECAD_PARENT',
                     'Object hierarchy cannot contain cycles.', asset=ident)
            visited.add(cursor)
            cursor = parents[cursor]
    declarations = []
    aliases = {}
    for item in params:
        _require(isinstance(item, dict) and set(item) == {'scope', 'name', 'value', 'source_type'},
                 'OPENCAD_FREECAD_PROTOCOL', 'Parameter fields are invalid.')
        scope, name, kind, number = item['scope'], item['name'], item['source_type'], item['value']
        _require(isinstance(scope, str) and scope in ids and isinstance(name, str) and 1 <= len(name) <= 128,
                 'OPENCAD_FREECAD_PARAMETER', 'Parameter scope or name is invalid.')
        _require(isinstance(kind, str) and kind in PARAMETER_TYPES, 'OPENCAD_FREECAD_PARAMETER',
                 'Parameter source type is unsupported.')
        _require(isinstance(number, (int, float)) and not isinstance(number, bool)
                 and math.isfinite(number) and abs(number) <= 1e9,
                 'OPENCAD_FREECAD_PARAMETER', 'Declared parameter value must be finite and bounded.')
        alias = (scope, name)
        _require(alias not in aliases, 'OPENCAD_FREECAD_PARAMETER',
                 'Duplicate scoped parameter declaration.', asset=name)
        aliases[alias] = item
        declarations.append(item)
    _require(isinstance(overrides, dict) and len(overrides) <= LIMITS['parameters'],
             'OPENCAD_FREECAD_PARAMETER', 'Overrides must be a bounded object.')
    for key, number in overrides.items():
        _require(isinstance(key, str) and isinstance(number, (int, float)) and not isinstance(number, bool)
                 and math.isfinite(number) and abs(number) <= 1e9,
                 'OPENCAD_FREECAD_PARAMETER', 'Overrides must be finite bounded numbers.')
        scoped_matches = [alias for alias in aliases if key == alias[0] + '.' + alias[1]]
        if scoped_matches:
            _require(len(scoped_matches) == 1, 'OPENCAD_FREECAD_PARAMETER',
                     'Scoped override alias is ambiguous.', asset=key)
        elif '.' in key:
            _require(False, 'OPENCAD_FREECAD_PARAMETER',
                     'Override must name a declared scoped parameter.', asset=key)
        else:
            matches = [item for item in declarations if item['name'] == key]
            _require(len(matches) == 1, 'OPENCAD_FREECAD_PARAMETER',
                     'Override alias must resolve to exactly one declared parameter.', asset=key)
    return value


def prepare_export_request(inspection, overrides=None):
    """Return a validated data-only export request; does not generate geometry."""
    if overrides is None:
        overrides = {}
    _require(isinstance(inspection, dict) and isinstance(overrides, dict),
             'OPENCAD_FREECAD_PROTOCOL', 'Inspection and overrides must be objects.')
    import json
    try:
        payload = json.dumps(inspection, separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError) as exc:
        raise FreeCADError('OPENCAD_FREECAD_PROTOCOL', 'Inspection cannot be encoded as finite JSON.',
                           stage='opencad-freecad') from exc
    _require(isinstance(inspection.get('source_sha256'), str), 'OPENCAD_FREECAD_SOURCE',
             'Inspection must include its source digest.')
    result = validate_inspection_bytes(payload, inspection['source_sha256'], overrides)
    return {'protocol_version': 1, 'source_sha256': result['source_sha256'], 'overrides': dict(overrides)}


def inspect(path, overrides=None):
    """Capture source identity and require a local FreeCAD command.

    The native worker is deliberately outside this offline protocol boundary.
    """
    executable = find_freecadcmd()
    if not executable:
        raise FreeCADError('OPENCAD_FREECAD_MISSING',
                           'freecadcmd was not found on PATH.', stage='opencad-freecad', retryable=True)
    source = Path(path)
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise FreeCADError('OPENCAD_FREECAD_SOURCE', 'Source file cannot be inspected.',
                           stage='opencad-freecad', asset=source.name) from exc
    _require(size <= LIMITS['file_bytes'], 'OPENCAD_LIMIT', 'Source file exceeds the OpenCAD file limit.')
    digest, actual_size = sha256_and_size(source)
    _require(actual_size <= LIMITS['file_bytes'], 'OPENCAD_LIMIT',
             'Source file exceeds the OpenCAD file limit.')
    raise FreeCADError('OPENCAD_FREECAD_WORKER',
                       'Native document inspection requires the fixed trusted worker.',
                       stage='opencad-freecad', observed=Path(executable).name)
