"""Strict additive OpenUSD and VRM 1.0 interchange documents, version 1.

Importing this module needs only the standard library: no OpenUSD, glTF, Blender
or JSON Schema package is loaded until a document is actually validated. A valid
document states intent or a reported outcome. It never proves that a USD stage or
VRM file was written, opened by another application, or visually reviewed.

Fields that name something in the external formats keep the external spelling
(``upAxis``, ``licenseUrl``, ``hitRadius``); fields owned here use snake_case.
Bones are native rig bone IDs. glTF node indices exist only once a file is written.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math

from rig_contracts import arr, obj
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
VRM_LICENSE_URL = 'https://vrm.dev/licenses/1.0/'
_SIDES = ('left', 'right')

# VRMC_vrm 1.0 humanoid table. Every other bone is optional in VRM 1.0; neck and
# chest were mandatory only in VRM 0.x.
REQUIRED_HUMAN_BONES = ('hips', 'spine', 'head', *(
    side + bone for side in _SIDES
    for bone in ('UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot')))
# Optional bones that may exist only together with the named parent bone.
_FINGERS = {'Thumb': ('Metacarpal', 'Proximal', 'Distal'),
            **{finger: ('Proximal', 'Intermediate', 'Distal')
               for finger in ('Index', 'Middle', 'Ring', 'Little')}}
HUMAN_BONE_PARENTS = {'upperChest': 'chest', **{
    side + finger + child: side + finger + parent
    for side in _SIDES for finger, parts in _FINGERS.items()
    for parent, child in zip(parts, parts[1:])}}
HUMAN_BONES = (*REQUIRED_HUMAN_BONES, 'chest', 'upperChest', 'neck', 'leftEye', 'rightEye', 'jaw',
               *(side + bone for side in _SIDES for bone in ('Shoulder', 'Toes')),
               *(side + finger + part for side in _SIDES
                 for finger, parts in _FINGERS.items() for part in parts))

SPRING_PARAMETERS = ('hitRadius', 'stiffness', 'gravityPower', 'gravityDir', 'dragForce')


@lru_cache(maxsize=1)
def definitions() -> dict:
    """Return the closed structural schema of every interchange document."""
    end = r'(?![\s\S])'
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + end)
    digest = dict(type='string', pattern=r'^[0-9a-f]{64}' + end)
    # The same revision pattern as the Model3D documents.
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + end)
    text = dict(type='string', minLength=1, maxLength=4096)
    url = dict(type='string', maxLength=2048, pattern=r'^https?://[^\s/]+[^\s]*' + end)
    boolean = {'type': 'boolean'}
    number = dict(type='number', minimum=-1e9, maximum=1e9)
    nonnegative = dict(type='number', minimum=0, maximum=1e9)
    degrees = dict(type='number', minimum=0, maximum=180)
    vector = arr(number, 3, 3)

    def unique(items, minimum=0, maximum=4096):
        return dict(arr(items, minimum, maximum), uniqueItems=True)

    def document(kind, fields, optional=()):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind},
                      id=identifier, version=version, **fields)
        return obj(fields, [name for name in fields if name not in optional])

    usd = document('usd-export-spec', dict(
        format={'enum': ['usda', 'usdc', 'usdz']}, upAxis={'const': 'Y'},
        metersPerUnit={'type': 'number', 'const': 1.0}, materialMode={'const': 'UsdPreviewSurface'},
        include=obj(dict(UsdSkel=boolean, UsdGeomCamera=boolean, UsdLux=boolean))))

    meta = obj(dict(
        name=text, version=text, authors=arr(text, 1, 256), licenseUrl={'const': VRM_LICENSE_URL},
        copyrightInformation=text, contactInformation=text, references=arr(text, 1, 256),
        thirdPartyLicenses=text, otherLicenseUrl=url,
        avatarPermission={'enum': ['onlyAuthor', 'onlySeparatelyLicensedPerson', 'everyone']},
        allowExcessivelyViolentUsage=boolean, allowExcessivelySexualUsage=boolean,
        commercialUsage={'enum': ['personalNonProfit', 'personalProfit', 'corporation']},
        allowPoliticalOrReligiousUsage=boolean, allowAntisocialOrHateUsage=boolean,
        creditNotation={'enum': ['required', 'unnecessary']}, allowRedistribution=boolean,
        modification={'enum': ['prohibited', 'allowModification', 'allowModificationRedistribution']}),
        ['name', 'version', 'authors', 'licenseUrl', 'avatarPermission', 'commercialUsage'])
    range_map = obj(dict(inputMaxValue=degrees, outputScale=degrees))
    look_at = obj(dict(type={'enum': ['bone', 'expression']}, offsetFromHeadBone=vector,
                       rangeMapHorizontalInner=range_map, rangeMapHorizontalOuter=range_map,
                       rangeMapVerticalDown=range_map, rangeMapVerticalUp=range_map))
    annotation = obj(dict(mesh=identifier, type={'enum': ['auto', 'both', 'thirdPersonOnly', 'firstPersonOnly']}))
    manifest = document('vrm-manifest', dict(
        specVersion={'const': '1.0'}, meta=meta,
        humanoid=obj(dict(humanBones=obj({name: identifier for name in HUMAN_BONES}, REQUIRED_HUMAN_BONES))),
        lookAt=look_at, firstPerson=obj(dict(meshAnnotations=arr(annotation, 1, 4096)))),
        ['lookAt', 'firstPerson'])

    shape = {'oneOf': [
        obj(dict(sphere=obj(dict(offset=vector, radius=nonnegative)))),
        obj(dict(capsule=obj(dict(offset=vector, radius=nonnegative, tail=vector))))]}
    joint = obj(dict(bone=identifier, hitRadius=nonnegative, stiffness=nonnegative, gravityPower=nonnegative,
                     gravityDir=vector, dragForce=dict(type='number', minimum=0, maximum=1)), ['bone'])
    springbone = document('vrm-springbone', dict(
        specVersion={'const': '1.0'},
        colliders=arr(obj(dict(id=identifier, bone=identifier, shape=shape)), 0, 4096),
        colliderGroups=arr(obj(dict(id=identifier, colliders=unique(identifier, 1))), 0, 4096),
        springs=arr(obj(dict(id=identifier, joints=arr(joint, 2, 256), colliderGroups=unique(identifier),
                             center=identifier), ['id', 'joints', 'colliderGroups']), 1, 4096)))

    file_ref = obj(dict(path=dict(type='string', minLength=1, maxLength=1024), sha256=digest))
    entry = obj(dict(feature=identifier, disposition={'enum': ['preserved', 'approximated', 'unsupported']},
                     count=dict(type='integer', minimum=1, maximum=2**31-1), reason=text),
                ['feature', 'disposition', 'count'])
    # A changed or dropped feature has to say why; silence is not a report.
    entry['allOf'] = [{'if': {'properties': {'disposition': {'enum': ['approximated', 'unsupported']}}},
                       'then': {'required': ['reason']}}]
    loss = document('interop-loss-report', dict(
        direction={'enum': ['export', 'import']}, format={'enum': ['usda', 'usdc', 'usdz', 'vrm-0.x', 'vrm-1.0']},
        source=file_ref, target=file_ref, features=arr(entry, 1, 4096)), ['target'])
    return {'usd-export-spec': usd, 'vrm-manifest': manifest,
            'vrm-springbone': springbone, 'interop-loss-report': loss}


KINDS = ('usd-export-spec', 'vrm-manifest', 'vrm-springbone', 'interop-loss-report')


def schemas() -> dict:
    return {kind + '.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema',
                                    'title': kind + ' v1', **definitions()[kind]} for kind in KINDS}


@lru_cache(maxsize=len(KINDS))
def _validator(kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('INTEROP_DEPENDENCY', 'Interchange validation needs the optional requirements-rig.txt dependencies.',
                       stage='interop', correction='Install requirements-rig.txt and retry.') from exc
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, value: type(value) is int)
    return validators.extend(Draft202012Validator, type_checker=strict)(definitions()[kind])


def _need(condition, code, message, **details):
    require(condition, 'INTEROP_' + code, message, stage='interop', **details)


def _unique(items, field, owner):
    seen = set()
    for item in items:
        _need(item[field] not in seen, 'DUPLICATE', f'{owner} {field} is used more than once: {item[field]}',
              asset=item[field])
        seen.add(item[field])
    return seen


def _vrm_manifest(value):
    bones = value['humanoid']['humanBones']
    owners = {}
    for name, bone in bones.items():
        _need(bone not in owners, 'BONE_REUSED', f'Rig bone {bone} is mapped to both {owners.get(bone)} and {name}.',
              asset=bone, correction='Map each rig bone to at most one humanoid bone.')
        owners[bone] = name
        parent = HUMAN_BONE_PARENTS.get(name)
        _need(parent is None or parent in bones, 'BONE_PARENT', f'{name} requires {parent} to be mapped too.',
              asset=bone, expected=parent)
    if value.get('lookAt', {}).get('type') == 'bone':
        for eye in ('leftEye', 'rightEye'):
            _need(eye in bones, 'LOOK_AT', f'Bone-driven lookAt requires {eye} to be mapped.', expected=eye)
    _unique(value.get('firstPerson', {}).get('meshAnnotations', []), 'mesh', 'First-person annotation')


def _vrm_springbone(value):
    colliders = _unique(value['colliders'], 'id', 'Collider')
    groups = _unique(value['colliderGroups'], 'id', 'Collider group')
    _unique(value['springs'], 'id', 'Spring')
    for group in value['colliderGroups']:
        for name in group['colliders']:
            _need(name in colliders, 'REFERENCE', f"Collider group {group['id']} names a missing collider: {name}", asset=name)
    owners = {}
    for spring in value['springs']:
        for name in spring['colliderGroups']:
            _need(name in groups, 'REFERENCE', f"Spring {spring['id']} names a missing collider group: {name}", asset=name)
        for index, joint in enumerate(spring['joints']):
            bone = joint['bone']
            _need(bone not in owners, 'JOINT_REUSED', f'Bone {bone} is a joint more than once.', asset=bone,
                  correction='Let each bone belong to at most one position in one spring.')
            owners[bone] = (spring['id'], index)
            # The final joint only marks the tail, so the format ignores its parameters.
            missing = [name for name in SPRING_PARAMETERS if name not in joint]
            _need(not missing or index == len(spring['joints'])-1, 'JOINT_PARAMETERS',
                  f"Joint {bone} is missing {', '.join(missing)}.", asset=bone)
            if 'gravityDir' in joint:
                _need(abs(math.hypot(*joint['gravityDir'])-1) <= 1e-3, 'GRAVITY_DIRECTION',
                      f'gravityDir of joint {bone} must have unit length; put the strength in gravityPower.', asset=bone)
    for spring in value['springs']:
        center = spring.get('center')
        _need(center not in owners or owners[center] == (spring['id'], 0), 'CENTER',
              f"The center of spring {spring['id']} must be its first joint or an ancestor of it.", asset=center)


def _loss_report(value):
    # One feature can end in several ways, for example three materials kept and one approximated.
    seen = set()
    for entry in value['features']:
        outcome = (entry['feature'], entry['disposition'])
        _need(outcome not in seen, 'DUPLICATE', f'Loss report lists {outcome[0]} as {outcome[1]} more than once.',
              asset=outcome[0], correction='Combine the entries and add their counts.')
        seen.add(outcome)
    for name in ('source', 'target'):
        if name in value:
            portable_name(value[name]['path'])


_RELATIONSHIPS = {'vrm-manifest': _vrm_manifest, 'vrm-springbone': _vrm_springbone,
                  'interop-loss-report': _loss_report}


def validate_document(value, kind=None):
    """Check one document's shape and internal relationships and return it.

    Only the document itself is read. Whether a named bone or mesh exists, whether
    joints follow the skeleton hierarchy, and whether file hashes match are checks
    for the exporter or importer that holds those inputs.
    """
    finite_json(value)
    _need(isinstance(value, dict), 'SCHEMA', 'Interchange documents must be JSON objects.')
    observed = value.get('kind')
    _need(isinstance(observed, str) and observed in KINDS, 'KIND', 'Unknown interchange document kind.', expected=list(KINDS))
    _need(kind is None or observed == kind, 'KIND', f'Expected a {kind} document.', expected=kind, observed=observed)
    try:
        json.dumps(value, ensure_ascii=False).encode('utf-8')
    except UnicodeError as exc:
        raise RigError('INTEROP_UNICODE', 'Strings must contain valid Unicode text.', stage='interop') from exc
    error = next(_validator(observed).iter_errors(value), None)
    if error is not None:
        raise RigError('INTEROP_SCHEMA', error.message[:2048], stage='interop',
                       asset='.'.join(map(str, error.absolute_path)) or None)
    _RELATIONSHIPS.get(observed, lambda _: None)(value)
    return value
