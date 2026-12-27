"""Pure KHR_materials_variants helpers for parsed glTF JSON objects.

``read_variants`` returns (names, assignments). Names are unique strings in
root-table order. Each assignment is a dict with integer ``mesh`` and
``primitive`` indices and ``mappings`` containing a material index and a list
of variant names. ``attach_variants`` replaces that variant data on a deep copy;
other extensions, primitive defaults, and the input remain untouched. This
module neither loads nor validates complete glTF files.
"""
from copy import deepcopy

EXTENSION = 'KHR_materials_variants'


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be an object')
    return value


def _array(value, label):
    if not isinstance(value, list):
        raise ValueError(f'{label} must be an array')
    return value


def _index(value, length, label):
    if type(value) is float and value.is_integer():
        value = int(value)
    if type(value) is not int or not 0 <= value < length:
        raise ValueError(f'invalid {label} index')
    return value


def _names(names):
    _array(names, 'variant names')
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError('variant names must be nonempty strings')
    if len(set(names)) != len(names):
        raise ValueError('duplicate variant name')
    return names


def _inventory(document):
    _object(document, 'glTF')
    materials = _array(document.get('materials', []), 'materials')
    meshes = _array(document.get('meshes', []), 'meshes')
    for mesh in meshes:
        _object(mesh, 'mesh')
        for primitive in _array(mesh.get('primitives', []), 'primitives'):
            _object(primitive, 'primitive')
            if 'material' in primitive:
                _index(primitive['material'], len(materials), 'default material')
            if 'extensions' in primitive:
                _object(primitive['extensions'], 'primitive extensions')
    if 'extensions' in document:
        _object(document['extensions'], 'root extensions')
    for field in ('extensionsUsed', 'extensionsRequired'):
        if field in document:
            registrations = _array(document[field], field)
            if any(not isinstance(name, str) for name in registrations):
                raise ValueError(f'{field} must contain strings')
    return materials, meshes


def read_variants(document):
    """Read and validate root names and primitive material assignments."""
    materials, meshes = _inventory(document)
    root = document.get('extensions', {}).get(EXTENSION)
    if root is None:
        names = []
    else:
        _object(root, 'variants extension')
        entries = _array(root.get('variants'), 'variants')
        names = _names([_object(entry, 'variant').get('name') for entry in entries])
        if not names:
            raise ValueError('variants extension must have at least one variant')
    assignments = []
    for mesh_index, mesh in enumerate(meshes):
        for primitive_index, primitive in enumerate(mesh.get('primitives', [])):
            extension = primitive.get('extensions', {}).get(EXTENSION)
            if extension is None:
                continue
            _object(extension, 'primitive variants extension')
            mappings = _array(extension.get('mappings'), 'mappings')
            if not mappings:
                raise ValueError('primitive extension must have at least one mapping')
            seen = set()
            resolved = []
            for mapping in mappings:
                _object(mapping, 'mapping')
                material = _index(mapping.get('material'), len(materials), 'material')
                indices = _array(mapping.get('variants'), 'mapping variants')
                if not indices:
                    raise ValueError('mapping must name at least one variant')
                mapped_names = []
                for variant in indices:
                    index = _index(variant, len(names), 'variant')
                    if index in seen:
                        raise ValueError('variant assigned more than once in primitive')
                    seen.add(index)
                    mapped_names.append(names[index])
                resolved.append({'material': material, 'variants': mapped_names})
            assignments.append({'mesh': mesh_index, 'primitive': primitive_index,
                                'mappings': resolved})
    return names, assignments


def attach_variants(document, names, assignments):
    """Replace variant data after validating every reference, returning a copy."""
    materials, meshes = _inventory(document)
    old_names, _ = read_variants(document)
    _names(names)
    _array(assignments, 'assignments')
    indices = {name: index for index, name in enumerate(names)}
    resolved = []
    seen_primitives = set()
    for assignment in assignments:
        _object(assignment, 'assignment')
        mesh = _index(assignment.get('mesh'), len(meshes), 'mesh')
        primitives = meshes[mesh].get('primitives', [])
        primitive = _index(assignment.get('primitive'), len(primitives), 'primitive')
        key = (mesh, primitive)
        if key in seen_primitives:
            raise ValueError('primitive assigned more than once')
        seen_primitives.add(key)
        mappings = _array(assignment.get('mappings'), 'mappings')
        if not mappings:
            raise ValueError('primitive extension must have at least one mapping')
        seen = set()
        output = []
        for mapping in mappings:
            _object(mapping, 'mapping')
            material = _index(mapping.get('material'), len(materials), 'material')
            mapped = _array(mapping.get('variants'), 'mapping variants')
            if not mapped:
                raise ValueError('mapping must name at least one variant')
            variants = []
            for name in mapped:
                if not isinstance(name, str) or name not in indices:
                    raise ValueError('unknown variant name')
                if name in seen:
                    raise ValueError('variant assigned more than once in primitive')
                seen.add(name)
                variants.append(indices[name])
            output.append({'material': material, 'variants': variants})
        resolved.append((mesh, primitive, output))

    result = deepcopy(document)
    old_root = result.get('extensions', {}).get(EXTENSION, {})
    old_entries = {entry['name']: entry for entry in old_root.get('variants', [])}
    old_payloads = {}
    for mesh_index, mesh in enumerate(result.get('meshes', [])):
        for primitive_index, primitive in enumerate(mesh.get('primitives', [])):
            payload = primitive.get('extensions', {}).get(EXTENSION)
            if payload is not None:
                old_payloads[(mesh_index, primitive_index)] = payload
    for mesh in result.get('meshes', []):
        for primitive in mesh.get('primitives', []):
            extensions = primitive.get('extensions')
            if extensions is not None and EXTENSION in extensions:
                del extensions[EXTENSION]
                if not extensions:
                    del primitive['extensions']
    if names or resolved:
        root = result.setdefault('extensions', {}).setdefault(EXTENSION, {})
        root['variants'] = [old_entries.get(name, {'name': name}) for name in names]
        used = result.setdefault('extensionsUsed', [])
        if EXTENSION not in used:
            used.append(EXTENSION)
        else:
            found = False
            unique = []
            for item in used:
                if item == EXTENSION:
                    if found:
                        continue
                    found = True
                unique.append(item)
            result['extensionsUsed'] = unique
        for mesh, primitive, mappings in resolved:
            target = result['meshes'][mesh]['primitives'][primitive]
            payload = old_payloads.get((mesh, primitive), {})
            old_mappings = {
                (item['material'], frozenset(old_names[int(index)] for index in item['variants'])): item
                for item in payload.get('mappings', [])
            }
            for mapping in mappings:
                key = (mapping['material'], frozenset(names[index] for index in mapping['variants']))
                old_mapping = old_mappings.get(key)
                if old_mapping is not None:
                    old_mapping.update(mapping)
                    mapping.update(old_mapping)
            payload['mappings'] = mappings
            target.setdefault('extensions', {})[EXTENSION] = payload
    else:
        extensions = result.get('extensions', {})
        extensions.pop(EXTENSION, None)
        if not extensions:
            result.pop('extensions', None)
        for field in ('extensionsUsed', 'extensionsRequired'):
            if field in result:
                registrations = [item for item in result[field] if item != EXTENSION]
                if registrations:
                    result[field] = registrations
                else:
                    del result[field]
    return result
