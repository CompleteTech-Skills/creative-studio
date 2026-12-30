"""Contracts for the Spine-compatible export: the JSON subset it writes and its loss report.

Importing this module loads no image library. The skeleton schema is deliberately closed:
it describes what export_spine_json.py writes, not every document that Spine accepts.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from rig_errors import RigError, require

VERSION = '1.0.0'
# Rotate keys use "value" and curves are absolute from Spine 4.0 on; 3.8 readers cannot load this.
SPINE_VERSION = '4.2.0'
FORMAT = 'spine-json-4.2'
SKELETON, REPORT = 'spine-skeleton', 'spine-loss-report'
MAX_PARTS = 256
MAX_CLIPS = 256
# Production allows 2,048 events per clip, all potentially distinct across clips.
MAX_EVENT_NAMES = MAX_CLIPS * 2048
# Each part can export one setup crop plus up to 256 production drawings.
MAX_IMAGES = MAX_PARTS * 257
MAX_KEYS = 18001


def _obj(properties, optional=()):
    return {'type': 'object', 'additionalProperties': False, 'properties': properties,
            'required': [name for name in properties if name not in optional]}


def _arr(items, minimum=0, maximum=4096):
    return {'type': 'array', 'items': items, 'minItems': minimum, 'maxItems': maximum}


def _map(values, maximum=4096):
    return {'type': 'object', 'additionalProperties': values, 'maxProperties': maximum}


def _nullable(value):
    return {'anyOf': [value, {'type': 'null'}]}


NAME = {'type': 'string', 'minLength': 1, 'maxLength': 256, 'pattern': r'^[A-Za-z0-9_@./-]+(?![\s\S])'}
# Mirror production_contracts without importing Pillow for schema-only callers.
PRODUCTION_ID = {'type': 'string', 'pattern': r'^[a-z][a-z0-9_-]{0,63}(?![\s\S])'}
PRODUCTION_KEY = {'type': 'string', 'pattern': r'^[a-z][a-z0-9_-]{0,63}@(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])'}
TEXT = {'type': 'string', 'minLength': 1, 'maxLength': 1024}
DIGEST = {'type': 'string', 'pattern': r'^[0-9a-f]{64}(?![\s\S])'}
NUMBER = {'type': 'number', 'minimum': -1e9, 'maximum': 1e9}
TIME = {'type': 'number', 'minimum': 0, 'maximum': 1e6}
# A single row or column can span the full asset_contracts.MAX_SOURCE_PIXELS budget.
SIZE = {'type': 'integer', 'minimum': 1, 'maximum': 2_000_000}
COUNT = {'type': 'integer', 'minimum': 1, 'maximum': 2**31 - 1}
STEPPED = {'const': 'stepped'}
FILE = _obj({'path': NAME, 'sha256': DIGEST, 'bytes': COUNT})


def _definitions():
    animation = _obj({
        'slots': _map(_obj({'attachment': _arr(_obj({'time': TIME, 'name': _nullable(NAME)}), 1, MAX_KEYS)}), MAX_PARTS),
        'bones': _map(_obj({
            'rotate': _arr(_obj({'time': TIME, 'value': NUMBER, 'curve': STEPPED}, ['curve']), 1, MAX_KEYS),
            'translate': _arr(_obj({'time': TIME, 'x': NUMBER, 'y': NUMBER, 'curve': STEPPED}, ['curve']), 1, MAX_KEYS)},
            ['rotate', 'translate']), MAX_PARTS + 1),
        'events': _arr(_obj({'time': TIME, 'name': NAME, 'string': NAME}), 1)}, ['slots', 'events'])
    skeleton = _obj({
        'skeleton': _obj({'hash': DIGEST, 'spine': {'const': SPINE_VERSION}, 'x': NUMBER, 'y': NUMBER,
                          'width': NUMBER, 'height': NUMBER, 'fps': NUMBER, 'images': {'const': './images/'}}, ['fps']),
        'bones': _arr(_obj({'name': NAME, 'parent': NAME, 'x': NUMBER, 'y': NUMBER}, ['parent', 'x', 'y']), 2, MAX_PARTS + 1),
        'slots': _arr(_obj({'name': NAME, 'bone': NAME, 'attachment': NAME}), 1, MAX_PARTS),
        'skins': _arr(_obj({'name': {'const': 'default'}, 'attachments': _map(_map(_obj(
            {'x': NUMBER, 'y': NUMBER, 'width': SIZE, 'height': SIZE})), MAX_PARTS)}), 1, 1),
        'events': _map(_obj({}), MAX_EVENT_NAMES), 'animations': _map(animation)})

    kept = {'feature': NAME, 'disposition': {'const': 'preserved'}, 'count': COUNT}
    # A changed or dropped feature has to say why; silence is not a report.
    lost = {'feature': NAME, 'disposition': {'enum': ['approximated', 'unsupported']}, 'count': COUNT, 'reason': TEXT}
    clip = _obj({'clip': PRODUCTION_KEY, 'animation': {'anyOf': [PRODUCTION_ID, PRODUCTION_KEY]},
                 'mode': {'enum': ['loop', 'once', 'hold']},
                 'completion': {'enum': ['hold', 'loop', 'return-to-start', 'exit']}, 'frames': COUNT})
    report = _obj({
        'schema_version': {'const': 1}, 'kind': {'const': REPORT}, 'id': NAME, 'version': {'const': VERSION},
        'direction': {'const': 'export'}, 'format': {'const': FORMAT},
        'source': _obj({'decomposition_sha256': DIGEST, 'artwork_sha256': DIGEST, 'fixture': {'type': 'boolean'},
                        'semantic_status': {'enum': ['pending', 'approved', 'rejected']}}),
        'production': _nullable(_obj({'project': PRODUCTION_KEY, 'project_sha256': DIGEST, 'fixture': {'type': 'boolean'},
                                      'character': PRODUCTION_KEY, 'costume': NAME,
                                      'fps': _obj({'numerator': COUNT, 'denominator': COUNT}), 'clips': _arr(clip, 1)})),
        'target': FILE, 'images': _arr(FILE, 1, MAX_IMAGES),
        'features': _arr({'anyOf': [_obj(kept), _obj(lost)]}, 1),
        'extensions': _arr(_obj({'namespace': NAME, 'payload': FILE}), 0, 32)}, ['extensions'])
    return {SKELETON: skeleton, REPORT: report}


def schemas():
    titles = {SKELETON: 'Spine-compatible skeleton subset written by export_spine_json.py',
              REPORT: 'Spine export loss report v1'}
    return {kind + '.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': titles[kind],
                                    'description': 'Structural only; the exporter also checks references and key order.',
                                    **deepcopy(value)} for kind, value in _definitions().items()}


def _need(condition, message):
    require(condition, 'SPINE_CONTRACT', message, stage='spine-export')


def skeleton_hash(document):
    """Digest of everything except the hash field itself."""
    body = {**document, 'skeleton': {key: value for key, value in document['skeleton'].items() if key != 'hash'}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _structure(value, kind):
    # The decomposition contracts already check this JSON Schema subset without a new dependency.
    from decomposition_spec import validate_structure
    try:
        validate_structure(value, _definitions()[kind], kind)
    except ValueError as exc:
        # The validator quotes the document's own keys, so name only the schema.
        raise RigError('SPINE_CONTRACT', 'The document does not match its ' + kind + ' schema.',
                       stage='spine-export') from exc


def validate_skeleton(document):
    """Check shape, names, parent order, references and key order; return the document."""
    _structure(document, SKELETON)
    bones = set()
    for index, bone in enumerate(document['bones']):
        _need(('parent' in bone) == (index > 0) and (index == 0 or bone['parent'] in bones),
              'Bones need one root, listed first, and every parent before its children.')
        _need(bone['name'] not in bones, 'Bone names must be unique.')
        bones.add(bone['name'])
    skin = document['skins'][0]['attachments']
    slots = [slot['name'] for slot in document['slots']]
    _need(len(slots) == len(set(slots)) and set(slots) == set(skin), 'Slots must be unique and match the skin.')
    _need(all(slot['bone'] in bones and slot['attachment'] in skin[slot['name']] for slot in document['slots']),
          'A slot names a missing bone or attachment.')
    names = [name for attachments in skin.values() for name in attachments]
    _need(len(names) == len(set(names)), 'Attachment names must be unique across slots.')
    for animation in document['animations'].values():
        _need(set(animation['bones']) <= bones and set(animation.get('slots', {})) <= set(slots),
              'An animation names a missing bone or slot.')
        timelines = [keys for bone in animation['bones'].values() for keys in bone.values()]
        for name, slot in animation.get('slots', {}).items():
            timelines.append(slot['attachment'])
            _need(all(key['name'] is None or key['name'] in skin[name] for key in slot['attachment']),
                  'An animation shows a missing attachment.')
        _need(all(a['time'] < b['time'] for keys in timelines for a, b in zip(keys, keys[1:])),
              'Key times must increase.')
        events = animation.get('events', [])
        _need(all(event['name'] in document['events'] for event in events) and
              all(a['time'] <= b['time'] for a, b in zip(events, events[1:])), 'Events must be declared and in time order.')
    _need(document['skeleton']['hash'] == skeleton_hash(document), 'The skeleton hash does not match its content.')
    return document


def validate_report(report):
    _structure(report, REPORT)
    seen = [(item['feature'], item['disposition']) for item in report['features']]
    _need(len(seen) == len(set(seen)), 'A loss report lists each feature and disposition once.')
    return report
