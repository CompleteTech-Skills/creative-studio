"""Build a VRMC_springBone 1.0 extension value from resolved glTF indices.

Pass the glTF document and JSON-shaped collider, collider group and spring lists.
Joint nodes must appear in ancestor-to-descendant order; intermediate glTF
nodes need not be joints. The returned value is independent of all inputs and
can be placed under extensions['VRMC_springBone'] by the caller.
Spring paths cannot overlap. Centers must be the first joint or an ancestor
outside the influence of other springs.
"""

from copy import deepcopy
import math


def _object(value, required, optional, label):
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError(f"invalid {label} fields")


def _array(value, label, nonempty=False):
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{label} must be a {'nonempty ' if nonempty else ''}array")


def _index(value, size, label):
    if type(value) is not int or not 0 <= value < size:
        raise ValueError(f"invalid {label} index")


def _number(value, label, minimum=None, maximum=None):
    if (type(value) not in (int, float) or
            (isinstance(value, float) and not math.isfinite(value)) or
            (minimum is not None and value < minimum) or
            (maximum is not None and value > maximum)):
        raise ValueError(f"invalid {label}")
    # JSON numbers must also be representable as finite floats by consumers.
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"invalid {label}")


def _vector(value, label):
    _array(value, label)
    if len(value) != 3:
        raise ValueError(f"{label} must have three components")
    for component in value:
        _number(component, label)


def _name(value):
    if 'name' in value and not isinstance(value['name'], str):
        raise ValueError('name must be a string')


def _parents(document):
    if not isinstance(document, dict):
        raise ValueError('document must be an object')
    nodes = document.get('nodes')
    _array(nodes, 'nodes')
    parents = [None] * len(nodes)
    for parent, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise ValueError('node must be an object')
        children = node.get('children', [])
        _array(children, 'children')
        for child in children:
            _index(child, len(nodes), 'child')
            if parents[child] is not None:
                raise ValueError('node has multiple parents or repeated child')
            parents[child] = parent
    # Iterative traversal also handles deep node trees without recursion limits.
    done = set()
    for node in range(len(nodes)):
        path = set()
        current = node
        while current is not None and current not in done:
            if current in path:
                raise ValueError('node hierarchy contains a cycle')
            path.add(current)
            current = parents[current]
        done.update(path)
    return parents


def build_springbone(document, colliders, collider_groups, springs):
    """Validate and return the extension value, without changing any input.

    The three lists use VRMC_springBone field names and resolved integer indices.
    Invalid input raises ValueError. Optional fields remain optional and caller
    order is preserved. An empty top-level list is omitted from the result.
    """
    parents = _parents(document)
    for value, label in ((colliders, 'colliders'), (collider_groups, 'colliderGroups'), (springs, 'springs')):
        _array(value, label)

    for collider in colliders:
        _object(collider, {'node', 'shape'}, set(), 'collider')
        _index(collider['node'], len(parents), 'collider node')
        shape = collider['shape']
        if not isinstance(shape, dict) or len(shape) != 1 or next(iter(shape)) not in ('sphere', 'capsule'):
            raise ValueError('collider shape must be a sphere or capsule')
        kind, geometry = next(iter(shape.items()))
        _object(geometry, set(), {'offset', 'radius', 'tail'} if kind == 'capsule' else {'offset', 'radius'}, kind)
        for vector in ('offset', 'tail'):
            if vector in geometry:
                _vector(geometry[vector], vector)
        if 'radius' in geometry:
            _number(geometry['radius'], 'radius', 0)

    for group in collider_groups:
        _object(group, {'colliders'}, {'name'}, 'collider group')
        _name(group)
        _array(group['colliders'], 'group colliders', nonempty=True)
        for index in group['colliders']:
            _index(index, len(colliders), 'collider')

    owners = {}
    for spring_index, spring in enumerate(springs):
        _object(spring, {'joints'}, {'name', 'center', 'colliderGroups'}, 'spring')
        _name(spring)
        if 'center' in spring:
            _index(spring['center'], len(parents), 'center')
        if 'colliderGroups' in spring:
            _array(spring['colliderGroups'], 'spring collider groups', nonempty=True)
            for index in spring['colliderGroups']:
                _index(index, len(collider_groups), 'collider group')
        _array(spring['joints'], 'joints', nonempty=True)
        previous = None
        path = set()
        for joint in spring['joints']:
            _object(joint, {'node'}, {'hitRadius', 'stiffness', 'gravityPower', 'gravityDir', 'dragForce'}, 'joint')
            node = joint['node']
            _index(node, len(parents), 'joint node')
            path.add(node)
            if previous is not None:
                ancestor = parents[node]
                while ancestor is not None and ancestor != previous:
                    path.add(ancestor)
                    ancestor = parents[ancestor]
                if ancestor is None:
                    raise ValueError('joints must follow node ancestry')
            previous = node
            for field in ('hitRadius', 'stiffness', 'gravityPower', 'dragForce'):
                if field in joint:
                    _number(joint[field], field, 0, 1 if field == 'dragForce' else None)
            if 'gravityDir' in joint:
                _vector(joint['gravityDir'], 'gravityDir')

        for node in path:
            if node in owners:
                raise ValueError('spring paths must not overlap')
            owners[node] = spring_index

    for spring_index, spring in enumerate(springs):
        if 'center' not in spring:
            continue
        center = spring['center']
        ancestor = spring['joints'][0]['node']
        while ancestor is not None and ancestor != center:
            ancestor = parents[ancestor]
        if ancestor is None:
            raise ValueError('center must be the first joint or its ancestor')
        ancestor = center
        while ancestor is not None:
            if ancestor in owners and owners[ancestor] != spring_index:
                raise ValueError('center must not be controlled by another spring')
            ancestor = parents[ancestor]

    result = {'specVersion': '1.0'}
    for key, value in (('colliders', colliders), ('colliderGroups', collider_groups), ('springs', springs)):
        if value:
            result[key] = deepcopy(value)
    return result
