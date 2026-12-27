"""Pure KHR_materials_variants helpers for parsed glTF JSON objects.

``read_variants`` returns (entries, assignments). Entries are copies of the
root variant objects in table order, including their names and metadata. Each
assignment has integer ``mesh`` and ``primitive`` indices and ``mappings``
containing a material index and root-table variant indices. When reordering the
table, callers must update these indices. ``attach_variants`` replaces the data
on a deep copy; other extensions, primitive defaults, and the input remain
untouched. Mapping metadata follows retained variants on the same primitive
when the material and set of variants are unchanged. Use ``original_indices``
to retain variants across edits. This module neither loads
nor validates complete glTF files.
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


def _entries(entries):
    _array(entries, 'variants')
    for entry in entries:
        if not isinstance(_object(entry, 'variant').get('name'), str):
            raise ValueError('variant names must be strings')
    return entries


def _json_equal(left, right):
    """Compare parsed JSON without treating booleans as numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right))
    return left == right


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
        entries = []
    else:
        _object(root, 'variants extension')
        entries = _array(root.get('variants'), 'variants')
        _entries(entries)
        if not entries:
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
                mapped_indices = []
                for variant in indices:
                    index = _index(variant, len(entries), 'variant')
                    if index in seen:
                        raise ValueError('variant assigned more than once in primitive')
                    seen.add(index)
                    mapped_indices.append(index)
                resolved.append({'material': material, 'variants': mapped_indices})
            assignments.append({'mesh': mesh_index, 'primitive': primitive_index,
                                'mappings': resolved})
    return deepcopy(entries), assignments


def _match_entries(old_entries, entries, original_indices):
    if original_indices is not None:
        _array(original_indices, 'original_indices')
        if len(original_indices) != len(entries):
            raise ValueError('original_indices must have one item per variant')
        old_indices = {}
        seen = set()
        for new_index, value in enumerate(original_indices):
            if value is None:
                continue
            old_index = _index(value, len(old_entries), 'original variant')
            if old_index in seen:
                raise ValueError('original variant retained more than once')
            seen.add(old_index)
            old_indices[new_index] = old_index
        return old_indices

    # Match unchanged entries one-to-one, so mapping metadata follows them
    # when the table is reordered, including entries with the same name.
    remaining = list(range(len(old_entries)))
    old_indices = {}
    for new_index, entry in enumerate(entries):
        for old_index in remaining:
            if _json_equal(entry, old_entries[old_index]):
                old_indices[new_index] = old_index
                remaining.remove(old_index)
                break
    return old_indices


def attach_variants(document, entries, assignments, *, original_indices=None):
    """Replace variant data after validating every reference, returning a copy.

    For each entry in the new table, supply its index in the original document
    or None for a new variant. For example, original_indices=[1, None, 0]
    retains the second and first variants around a new one, even after edits.
    Each original index may occur once. Assignments use the new table indices.
    If omitted, only unchanged entries match, in occurrence order.
    """
    materials, meshes = _inventory(document)
    old_entries, _ = read_variants(document)
    _entries(entries)
    old_indices = _match_entries(old_entries, entries, original_indices)
    _array(assignments, 'assignments')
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
            for value in mapped:
                index = _index(value, len(entries), 'variant')
                if index in seen:
                    raise ValueError('variant assigned more than once in primitive')
                seen.add(index)
                variants.append(index)
            output.append({'material': material, 'variants': variants})
        resolved.append((mesh, primitive, output))

    result = deepcopy(document)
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
    if entries or resolved:
        root = result.setdefault('extensions', {}).setdefault(EXTENSION, {})
        root['variants'] = deepcopy(entries)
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
                (item['material'], frozenset(int(index) for index in item['variants'])): item
                for item in payload.get('mappings', [])
            }
            for mapping in mappings:
                indices = mapping['variants']
                key = None
                if all(index in old_indices for index in indices):
                    key = (mapping['material'],
                           frozenset(old_indices[index] for index in indices))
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
