"""In-memory CAD kinematics v1 contracts; validation is not CAD verification.

Origins and axes are expressed in the parent link frame. Linear limits are
meters, angular limits radians. A cylindrical joint has both; fixed and ball
joints have no scalar limits or axis. Couplers are relationships, not tree edges.
Gear and belt couplers connect two angular coordinates; piston-aim connects a
linear driver to an angular driven coordinate. Cylindrical joints support both.
Loading definitions needs no numeric, schema-validation, or CAD engine.
"""
from functools import lru_cache
import math

from rig_contracts import COORDINATES, arr, obj, ref
from rig_errors import RigError, finite_json, require

KINDS = {'cad-assembly': 'CadAssembly', 'cad-joint': 'CadJoint', 'cad-coupler': 'CadCoupler'}
COUPLER_JOINT_TYPES = {
    'gear': ({'revolute', 'cylindrical'}, {'revolute', 'cylindrical'}),
    'belt': ({'revolute', 'cylindrical'}, {'revolute', 'cylindrical'}),
    'piston-aim': ({'prismatic', 'cylindrical'}, {'revolute', 'cylindrical'}),
}


@lru_cache(maxsize=1)
def definitions():
    identifier = {'type': 'string', 'pattern': r'^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}(?![\s\S])'}
    text = {'type': 'string', 'minLength': 1, 'maxLength': 4096}
    number = {'type': 'number', 'minimum': -1e9, 'maximum': 1e9}
    vec = arr(number, 3, 3)
    interval = arr(number, 2, 2)
    digest = {'type': 'string', 'pattern': r'^[0-9a-f]{64}(?![\s\S])'}
    evidence = obj(dict(source={'enum': ['existing-rig', 'human-landmark', 'semantic-part',
                                         'import-metadata', 'geometry-fit', 'procedural-fixture']},
                        reference=text, confidence={'type': 'number', 'minimum': 0, 'maximum': 1}))
    link = obj(dict(id=identifier, name=text, part_id=identifier,
                    source=obj(dict(format={'enum': ['STEP', 'GLB']}, sha256=digest)),
                    mass_kg={'type': 'number', 'minimum': 0, 'maximum': 1e9}, center_of_mass_m=vec))
    limits = obj(dict(angular_rad=interval, linear_m=interval), [])
    joint = obj(dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': 'cad-joint'},
                     id=identifier, type={'enum': ['revolute', 'prismatic', 'cylindrical', 'ball', 'fixed']},
                     parent=identifier, child=identifier, origin_m=vec,
                     axis={'anyOf': [vec, {'type': 'null'}]}, limits=limits, evidence=ref('Evidence')))
    # Each joint type has a precise set of scalar degrees of freedom.
    joint['allOf'] = []
    for kind, keys in [('revolute', ['angular_rad']), ('prismatic', ['linear_m']),
                       ('cylindrical', ['angular_rad', 'linear_m']), ('ball', []), ('fixed', [])]:
        properties = {'axis': vec if keys else {'type': 'null'},
                      'limits': obj({key: interval for key in keys})}
        joint['allOf'].append({'if': {'properties': {'type': {'const': kind}}},
                               'then': {'properties': properties}})
    coupler = obj(dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': 'cad-coupler'},
                       id=identifier, type={'enum': ['gear', 'belt', 'piston-aim']},
                       driver=identifier, driven=identifier, ratio=number, evidence=ref('Evidence')),
                  ['schema_version', 'kind', 'id', 'type', 'driver', 'driven', 'evidence'])
    coupler['allOf'] = [{'if': {'properties': {'type': {'enum': ['gear', 'belt']}}},
                         'then': {'required': ['ratio']}, 'else': {'not': {'required': ['ratio']}}}]
    review = obj(dict(status={'enum': ['pending', 'approved', 'rejected']},
                      evidence=arr(ref('Evidence'), 0, 1024), uncertainties=arr(text, 0, 1024)))
    assembly = obj(dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': 'cad-assembly'},
                        id=identifier, name=text, coordinate_system={'const': COORDINATES},
                        links=arr(ref('Link'), 1, 4096), joints=arr(ref('CadJoint'), 0, 4095),
                        couplers=arr(ref('CadCoupler'), 0, 4096), review=review))
    return dict(Evidence=evidence, Link=link, CadJoint=joint, CadCoupler=coupler, CadAssembly=assembly)


@lru_cache(maxsize=1)
def schemas():
    return {name + '.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema',
            '$id': 'https://gethatch.pet/schemas/' + name + '-v1', 'title': definition + ' v1',
            '$defs': definitions(), '$ref': '#/$defs/' + definition} for name, definition in KINDS.items()}


@lru_cache(maxsize=3)
def _validator(kind):
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('RIG_DEPENDENCY', 'CAD contracts need the optional rig dependencies.') from exc
    return Draft202012Validator(schemas()[kind + '.schema.json'])


def _joint(joint):
    if joint['axis'] is not None:
        require(abs(math.sqrt(sum(x*x for x in joint['axis'])) - 1) <= 1e-6,
                'RIG_SCHEMA', 'Joint axis must be unit length.')
    for bounds in joint['limits'].values():
        require(bounds[0] <= bounds[1], 'RIG_SCHEMA', 'Joint limits must be ordered.')
    require(joint['parent'] != joint['child'], 'RIG_SCHEMA', 'A joint cannot connect a link to itself.')


def _coupler(coupler):
    require(coupler['driver'] != coupler['driven'], 'RIG_SCHEMA', 'Coupler joints must differ.')
    if 'ratio' in coupler:
        require(coupler['ratio'] != 0, 'RIG_SCHEMA', 'Coupler ratio must be nonzero.')


def validate_contract(value, kind):
    """Validate structure and cross references; return the original value."""
    require(kind in KINDS, 'RIG_SCHEMA_KIND', 'Unknown CAD contract kind.')
    finite_json(value)
    error = next(_validator(kind).iter_errors(value), None)
    if error:
        raise RigError('RIG_SCHEMA', error.message, stage=kind,
                       asset='.'.join(map(str, error.absolute_path)))
    if kind == 'cad-joint':
        _joint(value)
    elif kind == 'cad-coupler':
        _coupler(value)
    else:
        for group in ('links', 'joints', 'couplers'):
            ids = [item['id'] for item in value[group]]
            require(len(ids) == len(set(ids)), 'RIG_SCHEMA', 'Identifiers must be unique within each collection.')
        links = {link['id'] for link in value['links']}
        joints = {joint['id']: joint for joint in value['joints']}
        parents = {}
        for joint in value['joints']:
            _joint(joint)
            parent, child = joint['parent'], joint['child']
            require(parent in links and child in links, 'RIG_SCHEMA', 'Joint references an unknown link.')
            require(child not in parents, 'RIG_SCHEMA', 'A link cannot have multiple parents.')
            parents[child] = parent
        # Follow parent pointers once per link, detecting cycles without recursion.
        done = set()
        for link in links:
            active = set()
            current = link
            while current in parents and current not in done:
                require(current not in active, 'RIG_SCHEMA', 'Link hierarchy contains a cycle.')
                active.add(current)
                current = parents[current]
            done.update(active)
        require(len(links - parents.keys()) == 1, 'RIG_SCHEMA', 'Assembly must have one root link.')
        for coupler in value['couplers']:
            _coupler(coupler)
            require(coupler['driver'] in joints and coupler['driven'] in joints,
                    'RIG_SCHEMA', 'Coupler references an unknown joint.')
            driver_types, driven_types = COUPLER_JOINT_TYPES[coupler['type']]
            require(joints[coupler['driver']]['type'] in driver_types and
                    joints[coupler['driven']]['type'] in driven_types,
                    'RIG_SCHEMA', 'Coupler joints do not support the required motion.')
    return value
