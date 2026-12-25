"""Several looks for one mesh in a single glTF through KHR_materials_variants.

A variant is a name plus, per mesh, the material that replaces its default one.
Geometry is stored once. Variant identity is the index, because the extension
allows repeated names. A mesh without a mapping keeps its default material.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rig_errors import require
from rig_gltf import _index
from rig_models import Geometry, _validate_materials

EXTENSION = 'KHR_materials_variants'
MAX_VARIANTS = 1024
MAX_NAME = 4096
MAX_ASSIGNMENTS = 262_144


@dataclass
class MaterialVariants:
    names: list[str]
    # Native mesh ID -> {variant index: material index}.
    mappings: dict[str, dict[int, int]] = field(default_factory=dict)


def _check(condition, message, asset=None):
    require(condition, 'LOOKDEV_GLTF_VARIANTS', message, asset=asset, stage='lookdev-gltf-variants')


def _names(names):
    _check(isinstance(names, list) and 0 < len(names) <= MAX_VARIANTS,
           'Expected 1 to ' + str(MAX_VARIANTS) + ' variant names.')
    for name in names:
        _check(isinstance(name, str) and len(name) <= MAX_NAME
               and not any(0xD800 <= ord(c) <= 0xDFFF for c in name),
               'A variant name must be bounded Unicode text.')


def validate_variants(geometry: Geometry, variants: MaterialVariants) -> None:
    """Check every reference, and that each look has the texture coordinates it needs."""
    _check(isinstance(variants, MaterialVariants) and isinstance(variants.mappings, dict),
           'Expected a MaterialVariants record.')
    _names(variants.names)
    meshes = geometry.by_id()
    _check(set(variants.mappings) <= set(meshes), 'A mapping names a mesh that is not in the geometry.')
    _check(all(isinstance(mapping, dict) and mapping for mapping in variants.mappings.values()),
           'A mapped mesh needs at least one variant.')
    _check(sum(map(len, variants.mappings.values())) <= MAX_ASSIGNMENTS, 'Too many variant assignments.')
    coordinates = _validate_materials(geometry)
    for identifier, mapping in variants.mappings.items():
        for variant, material in mapping.items():
            _index(variant, len(variants.names), 'variant')
            _index(material, len(geometry.materials), 'variant material')
        # validate_geometry makes the same check for the default material only.
        for coordinate in set().union(*(coordinates[material] for material in set(mapping.values()))):
            _check(coordinate in (0, 1) and 'TEXCOORD_' + str(coordinate) in meshes[identifier].attributes,
                   'A variant material requires a missing texture coordinate set.', identifier)


def _extension_names(value):
    """Yield the extensions a material uses, including those on its texture references."""
    if isinstance(value, dict):
        if isinstance(value.get('extensions'), dict):
            yield from value['extensions']
        for key, item in value.items():
            if key != 'extras':
                yield from _extension_names(item)


def write_variants(document: dict, geometry: Geometry, variants: MaterialVariants) -> None:
    """Add the looks to an encoded document whose meshes follow ``geometry.meshes``."""
    validate_variants(geometry, variants)
    document.setdefault('extensions', {})[EXTENSION] = dict(variants=[dict(name=name) for name in variants.names])
    for mesh, encoded in zip(geometry.meshes, document['meshes'], strict=True):
        materials = {}
        for variant, material in sorted(variants.mappings.get(mesh.id, {}).items()):
            materials.setdefault(material, []).append(variant)
        if materials:
            encoded['primitives'][0].setdefault('extensions', {})[EXTENSION] = dict(mappings=[
                dict(material=material, variants=indices) for material, indices in materials.items()])
    used = document.get('extensionsUsed', [])
    # A look can bring in a material extension that the default materials never needed.
    needed = {EXTENSION, *(name for material in geometry.materials for name in _extension_names(material))}
    document['extensionsUsed'] = [*used, *sorted(needed - set(used))]


def _unread(entry, read, where):
    # Report what is left behind without repeating arbitrary keys from the file.
    return {where + (key if key in ('name', 'extras', 'extensions') else 'other')
            for key in entry if key not in read}


def _read_names(document, dropped):
    extensions = document.get('extensions', {})
    root = extensions.get(EXTENSION) if isinstance(extensions, dict) else None
    _check(isinstance(root, dict), 'The document declares no material variants.')
    used = document.get('extensionsUsed')
    _check(isinstance(used, list) and EXTENSION in used, 'The document does not declare ' + EXTENSION + ' as used.')
    entries = root.get('variants')
    _check(isinstance(entries, list) and all(isinstance(entry, dict) for entry in entries),
           'Variants must be an array of objects.')
    names = [entry.get('name') for entry in entries]
    _names(names)
    dropped.update(_unread(root, ('variants',), 'root.'), *(_unread(entry, ('name',), 'variants[].') for entry in entries))
    return names


def _read_mapping(primitive, variant_count, material_count, dropped):
    # The importer admits this extension or none at all.
    if not primitive.get('extensions'):
        return {}
    extension = primitive['extensions'][EXTENSION]
    entries = extension.get('mappings') if isinstance(extension, dict) else None
    _check(isinstance(entries, list) and bool(entries), 'Variant mappings must be a nonempty array.')
    result = {}
    for entry in entries:
        _check(isinstance(entry, dict) and isinstance(entry.get('variants'), list) and bool(entry['variants']),
               'A variant mapping needs a material and a nonempty variant array.')
        material = _index(entry.get('material'), material_count, 'variant material')
        for variant in entry['variants']:
            _index(variant, variant_count, 'variant')
            _check(variant not in result, 'A primitive maps the same variant more than once.')
            result[variant] = material
        dropped.update(_unread(entry, ('material', 'variants'), 'mappings[].'))
    dropped.update(_unread(extension, ('mappings',), 'primitive.'))
    return result


def import_variants(path: str | Path, *, scale=1., limits=None):
    """Load a multi-look GLB/glTF as ``(ImportedModel, MaterialVariants)``.

    The native importer still owns geometry, skins and materials. Every other
    caller keeps refusing these files, because a Geometry alone holds one look.
    """
    from rig_import import load_character_model
    require(Path(path).suffix.lower() in ('.glb', '.gltf'), 'RIG_FORMAT', 'Material variants need a GLB or glTF file.')
    source, dropped = {}, set()
    model = load_character_model(path, scale=scale, limits=limits, _variant_source=source)
    document = source['document']
    names = _read_names(document, dropped)
    # The importer may append a default material; only stored ones can be referenced.
    material_count = len(document.get('materials', []))
    parsed, mappings, total = {}, {}, 0
    for identifier, primitive in source['primitives'].items():
        # Nodes can instance one primitive many times; read it once.
        if id(primitive) not in parsed:
            parsed[id(primitive)] = _read_mapping(primitive, len(names), material_count, dropped)
        mapping = parsed[id(primitive)]
        total += len(mapping)
        _check(total <= MAX_ASSIGNMENTS, 'Too many variant assignments.')
        if mapping:
            mappings[identifier] = dict(mapping)
    variants = MaterialVariants(names, mappings)
    validate_variants(model.geometry, variants)
    # The looks now live in ``variants``; a plain re-export must not claim them.
    model.geometry.extensions_used = [name for name in model.geometry.extensions_used if name != EXTENSION]
    model.report['material_variants'] = dict(variants=len(names), mapped_meshes=len(mappings), dropped_fields=sorted(dropped))
    return model, variants
