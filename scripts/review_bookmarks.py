"""Saved rig-viewer cameras and pinned review notes, as two strict v1 records.

`review-bookmarks` lists named camera views. `review-annotations` lists notes pinned to
surface points. Validation checks shape and internal consistency; it never opens a model.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, read_json, require

KINDS = ('review-bookmarks', 'review-annotations')
PROJECTIONS = ('perspective', 'orthographic')
# What the viewer can show today. Wireframe and bone weights are separate switches.
MODES = ('shaded', 'wireframe', 'weights', 'weights-wireframe')
SEVERITIES = ('info', 'warning', 'error')
MAX_BOOKMARKS = 256
MAX_ANNOTATIONS = 4096
# viewer-bookmarks.js applies the same two bounds.
MIN_DISTANCE_M = 1e-6
MIN_UP_SINE = 1e-7


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    label = dict(type='string', minLength=1, maxLength=128, pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+(?![\s\S])')
    # Notes may span lines, so tab, line feed and carriage return are allowed.
    note = dict(type='string', minLength=1, maxLength=4096,
                pattern=r'^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]+(?![\s\S])')
    point = arr(dict(type='number', minimum=-1e9, maximum=1e9), 3, 3)
    # The length is checked at run time; the bound keeps that check finite.
    direction = arr(dict(type='number', minimum=-1.001, maximum=1.001), 3, 3)
    subject = obj(dict(id=identifier, sha256=file['properties']['sha256']))

    def document(kind, fields):
        fields = dict(schema_version={'const': 1}, kind={'const': kind}, id=identifier, version=version,
                      subject={'anyOf': [subject, {'type': 'null'}]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    bookmark = obj(dict(label=label, position=point, target=point, up=direction,
                        fov_deg=dict(type='number', minimum=1, maximum=170),
                        projection={'enum': list(PROJECTIONS)}, active_mode={'enum': list(MODES)}))
    annotation = obj(dict(pin_id=identifier, world_pos=point,
                          surface_normal={'anyOf': [direction, {'type': 'null'}]},
                          severity={'enum': list(SEVERITIES)}, note=note, resolved=dict(type='boolean')))
    return dict(file=file, documents={
        'review-bookmarks': document('review-bookmarks', dict(bookmarks=arr(bookmark, 0, MAX_BOOKMARKS))),
        'review-annotations': document('review-annotations', dict(annotations=arr(annotation, 0, MAX_ANNOTATIONS)))})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
        'description': 'Structural validation only; runtime checks unit directions, view geometry and repeated names.',
        '$defs': {'file': deepcopy(definitions['file'])}, **definitions['documents'][kind]} for kind in KINDS}


def _need(condition, code, message, **details):
    require(condition, 'REVIEW_' + code, message, stage='review', **details)


def _unit(vector, name):
    _need(abs(math.hypot(*vector) - 1) <= 1e-6, 'DIRECTION', 'Directions must be unit vectors.', asset=name)


def _unique(names):
    _need(len(names) == len(set(names)), 'DUPLICATE', 'Bookmark labels and pin IDs must be unique.')


def _bookmark(value):
    label, up = value['label'], value['up']
    _unit(up, label)
    offset = [eye - target for eye, target in zip(value['position'], value['target'])]
    distance = math.hypot(*offset)
    _need(distance >= MIN_DISTANCE_M, 'VIEW', 'The camera must be away from its target.', asset=label,
          expected=MIN_DISTANCE_M, observed=distance)
    x, y, z = (part / distance for part in offset)
    sine = math.hypot(up[1] * z - up[2] * y, up[2] * x - up[0] * z, up[0] * y - up[1] * x)
    _need(sine >= MIN_UP_SINE, 'VIEW', 'The camera cannot look along its own up direction.', asset=label)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    _need(kind in KINDS, 'KIND', 'Expected a versioned review document.', expected=list(KINDS))
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('REVIEW_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage='review') from exc
    error = next(Draft202012Validator(schemas()[kind + '.schema.json']).iter_errors(value), None)
    if error:
        raise RigError('REVIEW_SCHEMA', error.message[:2048], stage='review',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    if kind == 'review-bookmarks':
        _unique([item['label'] for item in value['bookmarks']])
        for item in value['bookmarks']:
            _bookmark(item)
    else:
        _unique([item['pin_id'] for item in value['annotations']])
        for item in value['annotations']:
            if item['surface_normal'] is not None:
                _unit(item['surface_normal'], item['pin_id'])
    seen = set()
    for item in value.get('extensions', []):
        path = portable_name(item['payload']['path'])
        alias = unicodedata.normalize('NFC', path).casefold()
        _need(path == unicodedata.normalize('NFC', path) and alias not in seen, 'PATH',
              'Extension paths must use Unicode NFC and must not repeat or case-collide.', asset=path)
        seen.add(alias)
    return value


def read_contract(path):
    """Read and validate one record; repeated JSON keys are an error, not last-one-wins."""
    return validate_contract(read_json(path))
