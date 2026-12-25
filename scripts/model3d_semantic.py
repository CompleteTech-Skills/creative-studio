"""Edit the named parts of a model. Every edit returns a new revision.

A part has a name, a parent, a local matrix and the native meshes it owns.
Positions stay in the space of the part; the matrices place them in the world.
Labels are what the author says about a part, never a guess from its shape.
Skins and animation stay with the rig tools.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field, fields, replace
import hashlib
import re

import numpy as np

from model3d_coordinates import _numeric, _positions, transform_geometry
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, object_hash, require, slug
from rig_models import Geometry, Mesh, validate_geometry

__all__ = ['SemanticAsset', 'create_asset', 'validate_asset', 'world_matrices', 'evaluated_geometry',
           'part_signatures', 'transform_part', 'reparent_part', 'group_parts', 'set_visibility', 'label_part',
           'duplicate_part', 'replace_part', 'split_part', 'combine_parts', 'change_material']

MAX_PARTS = 4096
MAX_DEPTH = 128
MAX_ATTACHMENTS = 128
# Original files kept with the model, all together. One file may use all of it.
MAX_EVIDENCE_BYTES = DEFAULT_LIMITS['source_bytes']
# The history keeps the latest edits. Saved revisions hold the older ones.
MAX_HISTORY = 1000
MAX_HISTORY_NAMES = 20_000
SIDES = ('left', 'right', 'center', 'unknown')


@dataclass
class SemanticAsset:
    geometry: Geometry
    parts: dict[str, dict]
    id: str = 'asset'
    version: int = 1
    history: list[dict] = field(default_factory=list)
    # SHA-256 -> exact bytes of an original file. Parts list the hashes they come from.
    evidence: dict[str, bytes] = field(default_factory=dict)
    # Test material. One marked mesh marks the model, and no edit takes the mark off.
    fixture: bool = False


def _named(name):
    return isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}', name) is not None


def _shown(value):
    return str(value)[:128]


def _new_name(asset, name):
    require(_named(name), 'MODEL3D_PART_ID',
            'A part name has 1 to 128 letters, digits, dots, dashes, underscores or colons, and starts with a letter or digit.',
            asset=_shown(name))
    require(name not in asset.parts, 'MODEL3D_PART_ID', 'Another part has this name.', asset=name)
    return name


def _free_name(name, taken):
    """Return a mesh ID that is portable and new, and unchanged if it already is."""
    base = name if _named(name) else slug(name)
    result, count = base, 1
    while result in taken:
        count += 1
        result = f'{base[:100]}:{count}'
    return result


def _numbers(value, shape, part):
    try:
        return _numeric(value, shape)
    except RigError as exc:
        raise RigError('MODEL3D_PART_NUMBERS', 'Expected ' + ' x '.join(map(str, shape)) + ' finite numbers.',
                       asset=part) from exc


def _matrix(value, part):
    result = _numbers(value, (4, 4), part)
    scales = np.abs(result[:3, :3]).max(axis=0)
    # The same rule as transform_geometry, so that an accepted part can always be placed.
    require(np.array_equal(result[3], [0, 0, 0, 1]) and np.all(scales >= 1e-100)
            and abs(np.linalg.det(result[:3, :3] / scales)) > 1e-12,
            'MODEL3D_PART_MATRIX', 'A part needs an affine matrix that can be inverted.', asset=part)
    return result


def _marked(meshes):
    return any(getattr(mesh, 'fixture', False) for mesh in meshes)


def _mark(meshes):
    for mesh in meshes:
        mesh.fixture = True


def _check_geometry(geometry):
    try:
        validate_geometry(geometry)
    except RigError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RigError('MODEL3D_PART_GEOMETRY', 'The geometry holds something other than native meshes and arrays.') from exc


def _adopt(geometry, meshes, taken=()):
    """Copy meshes for use with the materials of ``geometry``, each under a free, portable ID."""
    copies, taken = deepcopy(list(meshes)), set(taken)
    for mesh in copies:
        mesh.id = _free_name(mesh.id, taken)
        taken.add(mesh.id)
    _check_geometry(replace(geometry, meshes=copies))
    for mesh in copies:
        try:
            # Zero-length normals and similar data export as they are but can't be moved.
            _placed([mesh], np.eye(4))
        except RigError as exc:
            raise RigError('MODEL3D_PART_GEOMETRY', f'This mesh cannot be moved. {exc}', asset=mesh.id) from exc
        mesh.positions = _positions(mesh)
    return copies


def _originals(files):
    require(isinstance(files, (list, tuple)) and all(isinstance(data, bytes) and data for data in files),
            'MODEL3D_PART_EVIDENCE', 'Pass the exact bytes of each original file in a list.')
    return {hashlib.sha256(data).hexdigest(): data for data in files}


def create_asset(geometry, *, asset_id='asset', evidence=(), fixture=False) -> SemanticAsset:
    """Make one part of every mesh, named after the mesh. ``evidence`` holds original file bytes."""
    require(isinstance(geometry, Geometry) and isinstance(geometry.meshes, list)
            and all(isinstance(mesh, Mesh) for mesh in geometry.meshes), 'MODEL3D_PART_GEOMETRY', 'Expected native geometry.')
    meshes = _adopt(geometry, geometry.meshes)
    result = SemanticAsset(deepcopy(replace(geometry, meshes=[])), {}, asset_id, evidence=_originals(evidence),
                           fixture=fixture or _marked(meshes))
    result.geometry.meshes = meshes
    for mesh in result.geometry.meshes:
        result.parts[mesh.id] = _part(meshes=[mesh.id], evidence=sorted(result.evidence))
    return validate_asset(result)


def _part(parent=None, meshes=(), evidence=()):
    return dict(parent=parent, meshes=list(meshes), matrix=np.eye(4).tolist(), pivot=[0., 0., 0.], visible=True,
                semantic='unknown', side='unknown', attachments=[], evidence=list(evidence))


def _world(parts):
    world, depth = {}, {}
    for key in parts:
        chain, current = [], key
        while current is not None and current not in world:
            chain.append(current)
            current = parts[current]['parent']
            require(len(chain) + depth.get(current, 0) <= MAX_DEPTH, 'MODEL3D_PART_HIERARCHY',
                    f'Parts form a loop or are nested more than {MAX_DEPTH} levels deep.', asset=key)
        for item in reversed(chain):
            matrix = _matrix(parts[item]['matrix'], item)
            depth[item] = depth.get(current, 0) + 1
            world[item] = matrix if current is None else _matrix(world[current] @ matrix, item)
            current = item
    return world


def world_matrices(asset) -> dict[str, np.ndarray]:
    return _world(validate_asset(asset).parts)


def _check_part(asset, key, part, meshes):
    def check(condition, message, code='MODEL3D_PART'):
        require(condition, code, message, asset=_shown(key))

    check(_named(key), 'A part name is not portable.', 'MODEL3D_PART_ID')
    check(isinstance(part, dict) and set(part) == set(_part()), 'A part has missing or unknown fields.')
    check(part['parent'] is None or isinstance(part['parent'], str) and part['parent'] in asset.parts,
          'The parent of this part does not exist.', 'MODEL3D_PART_HIERARCHY')
    for name, known in (('meshes', meshes), ('evidence', asset.evidence)):
        check(isinstance(part[name], list) and all(isinstance(item, str) and item in known for item in part[name]),
              f'A part names {name} that the model does not have.')
    check(type(part['visible']) is bool, 'Visible is true or false.')
    check(isinstance(part['semantic'], str) and 0 < len(part['semantic']) <= 128 and part['semantic'].isprintable(),
          'A label has 1 to 128 printable characters.')
    check(part['side'] in SIDES, 'Side is left, right, center or unknown.')
    _numbers(part['pivot'], (3,), key)
    attachments = part['attachments']
    check(isinstance(attachments, list) and len(attachments) <= MAX_ATTACHMENTS,
          f'A part has at most {MAX_ATTACHMENTS} attachments.')
    for item in attachments:
        check(isinstance(item, dict) and set(item) == {'id', 'point', 'target'} and _named(item['id']),
              'An attachment has a portable id, a point and a target.')
        check(item['target'] is None or isinstance(item['target'], str) and item['target'] in asset.parts,
              'An attachment targets a part that does not exist.')
        _numbers(item['point'], (3,), key)
    check(len({item['id'] for item in attachments}) == len(attachments), 'Two attachments of a part have the same id.')


def _check_history(asset):
    last = 0
    for record in asset.history:
        require(isinstance(record, dict) and set(record) == {'version', 'operation', 'parts', 'created'}
                and type(record['version']) is int and last < record['version'] <= asset.version
                and _named(record['operation'])
                and all(isinstance(record[name], list) and all(_named(item) for item in record[name])
                        for name in ('parts', 'created')),
                'MODEL3D_PART_HISTORY', 'The edit history is damaged.')
        last = record['version']


def validate_asset(asset) -> SemanticAsset:
    """Check the whole model and return it. Edits check what they get and what they return."""
    require(isinstance(asset, SemanticAsset), 'MODEL3D_PART', 'Expected a model made by create_asset or load_asset.')
    require(_named(asset.id) and type(asset.version) is int and asset.version > 0 and type(asset.fixture) is bool,
            'MODEL3D_PART', 'A model needs a portable id, a version number and a fixture mark that is true or false.')
    require(isinstance(asset.evidence, dict)
            and all(isinstance(data, bytes) and hashlib.sha256(data).hexdigest() == key for key, data in asset.evidence.items()),
            'MODEL3D_PART_EVIDENCE', 'Original files are stored as exact bytes under their SHA-256.')
    size = sum(map(len, asset.evidence.values()))
    require(size <= MAX_EVIDENCE_BYTES, 'MODEL3D_PART_LIMIT',
            f'The original files kept with a model may have {MAX_EVIDENCE_BYTES // 1024**2} MiB together.',
            expected=MAX_EVIDENCE_BYTES, observed=size)
    _check_geometry(asset.geometry)
    meshes = asset.geometry.by_id()
    require(asset.fixture or not _marked(asset.geometry.meshes), 'MODEL3D_PART_FIXTURE',
            'A model with test fixture meshes has to be marked as a test fixture.')
    require(isinstance(asset.parts, dict) and 0 < len(asset.parts) <= MAX_PARTS, 'MODEL3D_PART_LIMIT',
            f'A model has 1 to {MAX_PARTS} parts.')
    for key, part in asset.parts.items():
        _check_part(asset, key, part, meshes)
    owned = [name for part in asset.parts.values() for name in part['meshes']]
    require(len(owned) == len(meshes) == len(set(owned)), 'MODEL3D_PART', 'Every mesh belongs to exactly one part.')
    _world(asset.parts)
    require(isinstance(asset.history, list), 'MODEL3D_PART_HISTORY', 'The edit history is damaged.')
    _check_history(asset)
    geometry = asset.geometry
    try:
        object_hash([asset.parts, geometry.materials, geometry.textures, geometry.samplers, geometry.extensions_used])
    except TypeError as exc:
        raise RigError('MODEL3D_PART', 'Parts and materials hold plain JSON values only.') from exc
    return asset


def _shown_parts(asset):
    """Yield the parts that are visible together with everything above them."""
    shown = {}
    for start in asset.parts:
        chain, key = [], start
        while key is not None and key not in shown:
            chain.append(key)
            key = asset.parts[key]['parent']
        for item in reversed(chain):
            shown[item] = asset.parts[item]['visible'] and shown.get(asset.parts[item]['parent'], True)
    return {key for key, visible in shown.items() if visible}


def _placed(meshes, matrix):
    """Return transformed copies. Only these meshes are copied, not the textures of the model."""
    copies = [copy(mesh) for mesh in meshes]
    for mesh in copies:
        mesh.material = 0
    with np.errstate(over='ignore', invalid='ignore'):
        result = transform_geometry(Geometry(copies, [{}]), matrix).meshes
    for mesh, source in zip(result, meshes, strict=True):
        mesh.material = source.material
    return result


def evaluated_geometry(asset, *, include_hidden=False) -> Geometry:
    """Return the visible model in world space, ready for the native exporters."""
    world, shown = world_matrices(asset), _shown_parts(asset)
    meshes = asset.geometry.by_id()
    result = deepcopy(replace(asset.geometry, meshes=[]))
    for key, part in asset.parts.items():
        if part['meshes'] and (include_hidden or key in shown):
            result.meshes += _placed([meshes[name] for name in part['meshes']], world[key])
    require(bool(result.meshes), 'MODEL3D_PART_HIDDEN', 'Every part with a mesh is hidden.')
    if asset.fixture:
        _mark(result.meshes)
    return result


def _objects(value):
    """Yield the JSON objects inside a material with the key that holds them. Extras are private."""
    for key, item in value.items():
        if isinstance(item, dict) and key != 'extras':
            yield key, item
            yield from _objects(item)


def _textures(geometry, images, material):
    """Describe the textures of a material by content, also those of its extensions."""
    result = []
    for key, item in _objects(material):
        index = item.get('index')
        if type(index) is int and 0 <= index < len(geometry.textures):
            texture = geometry.textures[index]
            sampler = texture.get('sampler')
            result.append([key, images[texture['source']],
                           None if sampler is None else geometry.samplers[sampler]])
    return result


def _mesh_signature(mesh):
    arrays = {'positions': mesh.positions, 'triangles': mesh.triangles,
              **{'attribute:' + name: values for name, values in mesh.attributes.items()},
              **{f'morph:{name}:{kind}': values for name, target in mesh.morphs.items() for kind, values in target.items()}}
    result = [mesh.id, mesh.name, mesh.region, mesh.source_node, mesh.morph_defaults, list(mesh.morphs)]
    for name, values in sorted(arrays.items()):
        values = np.asarray(values, dtype='<i8' if name == 'triangles' else '<f8')
        result.append([name, list(values.shape), hashlib.sha256(values.tobytes()).hexdigest()])
    return result


def part_signatures(asset) -> dict[str, str]:
    """Hash everything that decides how a part looks: placement, visibility, meshes, material and textures."""
    world, shown = world_matrices(asset), _shown_parts(asset)
    geometry, meshes = asset.geometry, asset.geometry.by_id()
    images = [hashlib.sha256(image.data).hexdigest() for image in geometry.images]
    looks = [[material, _textures(geometry, images, material)] for material in geometry.materials]
    return {key: object_hash([part, world[key].tolist(), key in shown,
                              [[_mesh_signature(meshes[name]), looks[meshes[name].material]] for name in part['meshes']]])
            for key, part in asset.parts.items()}


def _edit(asset, names, parent=None, *, minimum=1) -> SemanticAsset:
    """Check the model and the named parts, and return a copy to change."""
    validate_asset(asset)
    require(isinstance(names, (list, tuple)), 'MODEL3D_PART_SELECTION', 'Pass the part names in a list.')
    for name in names if parent is None else [*names, parent]:
        require(isinstance(name, str) and name in asset.parts, 'MODEL3D_PART_UNKNOWN', 'The model has no part with this name.',
                asset=_shown(name))
    require(len(names) >= minimum and len(set(names)) == len(names), 'MODEL3D_PART_SELECTION',
            f'Name every part once, and at least {minimum}.')
    return deepcopy(asset)


def _finish(result, operation, parts, created=()) -> SemanticAsset:
    result.version += 1
    result.history.append(dict(version=result.version, operation=operation, parts=list(parts), created=list(created)))
    names = sum(len(record['parts']) + len(record['created']) for record in result.history)
    while len(result.history) > MAX_HISTORY or names > MAX_HISTORY_NAMES:
        oldest = result.history.pop(0)
        names -= len(oldest['parts']) + len(oldest['created'])
    return validate_asset(result)


def _keep_place(asset, world, key, parent):
    """Return the local matrix that leaves a part where it is under another parent."""
    if parent == asset.parts[key]['parent']:
        return deepcopy(asset.parts[key]['matrix'])
    if parent is None:
        return world[key].tolist()
    result = np.eye(4)
    linear = world[parent][:3, :3]
    result[:3, :3] = np.linalg.solve(linear, world[key][:3, :3])
    result[:3, 3] = np.linalg.solve(linear, world[key][:3, 3] - world[parent][:3, 3])
    return result.tolist()


def transform_part(asset, part_id, matrix, *, relative=False) -> SemanticAsset:
    """Set the local matrix, or with ``relative`` apply it around the pivot in the space of the part."""
    result = _edit(asset, [part_id])
    part, matrix = result.parts[part_id], _matrix(matrix, part_id)
    if relative:
        pivot, back = np.eye(4), np.eye(4)
        pivot[:3, 3] = _numbers(part['pivot'], (3,), part_id)
        back[:3, 3] = -pivot[:3, 3]
        matrix = _matrix(part['matrix'], part_id) @ pivot @ matrix @ back
    part['matrix'] = matrix.tolist()
    return _finish(result, 'transform', [part_id])


def reparent_part(asset, part_id, parent, *, preserve_world=True) -> SemanticAsset:
    """Move a part, with everything under it, below another part or to the top (``None``)."""
    result = _edit(asset, [part_id], parent)
    if preserve_world:
        result.parts[part_id]['matrix'] = _keep_place(asset, _world(asset.parts), part_id, parent)
    result.parts[part_id]['parent'] = parent
    return _finish(result, 'reparent', [part_id])


def group_parts(asset, group_id, part_ids, *, parent=None) -> SemanticAsset:
    """Put parts under a new part without a mesh. They stay where they are."""
    result = _edit(asset, part_ids, parent)
    _new_name(asset, group_id)
    for key in part_ids:
        above = asset.parts[key]['parent']
        while above is not None:
            require(above not in part_ids, 'MODEL3D_PART_SELECTION',
                    'A selected part is already below another selected part. Select only the upper one.', asset=key)
            above = asset.parts[above]['parent']
    world = _world(asset.parts)
    result.parts[group_id] = _part(parent)
    for key in part_ids:
        result.parts[key].update(parent=group_id, matrix=_keep_place(asset, world, key, parent))
    return _finish(result, 'group', part_ids, [group_id])


def set_visibility(asset, part_id, visible) -> SemanticAsset:
    """Show or hide a part. A hidden part hides everything under it."""
    result = _edit(asset, [part_id])
    result.parts[part_id]['visible'] = visible
    return _finish(result, 'visibility', [part_id])


def label_part(asset, part_id, *, semantic=None, side=None, pivot=None, attachments=None) -> SemanticAsset:
    """Set what the author knows about a part. Fields that are not given stay as they are."""
    result = _edit(asset, [part_id])
    for name, value in dict(semantic=semantic, side=side, pivot=pivot, attachments=attachments).items():
        if value is not None:
            result.parts[part_id][name] = deepcopy(value)
    result.parts[part_id]['pivot'] = _numbers(result.parts[part_id]['pivot'], (3,), part_id).tolist()
    return _finish(result, 'label', [part_id])


def duplicate_part(asset, part_id, new_id) -> SemanticAsset:
    """Copy a part with everything under it. Copies below it are named ``new_id:old name``."""
    result = _edit(asset, [part_id])
    children = {}
    for key, part in asset.parts.items():
        children.setdefault(part['parent'], []).append(key)
    names, waiting = {}, [part_id]
    while waiting:
        key = waiting.pop()
        names[key] = _new_name(asset, new_id if key == part_id else f'{new_id}:{key}')
        waiting += reversed(children.get(key, []))
    meshes = result.geometry.by_id()
    for key, name in names.items():
        part = deepcopy(asset.parts[key])
        part['parent'] = names.get(part['parent'], part['parent'])
        for item in part['attachments']:
            item['target'] = names.get(item['target'], item['target'])
        copies = [deepcopy(meshes[mesh]) for mesh in part['meshes']]
        for mesh in copies:
            mesh.id = _free_name(f'{new_id}:{mesh.id}', meshes)
            meshes[mesh.id] = mesh
        part['meshes'] = [mesh.id for mesh in copies]
        result.geometry.meshes += copies
        result.parts[name] = part
    return _finish(result, 'duplicate', [part_id], names.values())


def _slots(asset, part_id):
    meshes = asset.geometry.by_id()
    return {meshes[name].material for name in asset.parts[part_id]['meshes']}


def replace_part(asset, part_id, meshes, *, material=None, evidence=(), fixture=False) -> SemanticAsset:
    """Give a part other meshes, in the space of the part. Name, place and labels stay.

    The new meshes take the material that the part has now, or the slot
    ``material`` of this model. A slot number from another file means nothing here.
    A mesh whose ID is taken gets a new one.
    """
    result = _edit(asset, [part_id])
    require(isinstance(meshes, (list, tuple)) and meshes and all(isinstance(mesh, Mesh) for mesh in meshes),
            'MODEL3D_PART_GEOMETRY', 'Pass the new native meshes in a list.', asset=part_id)
    require(type(fixture) is bool, 'MODEL3D_PART_FIXTURE', 'The fixture mark is true or false.', asset=part_id)
    slots = _slots(asset, part_id) if material is None else [material]
    require(len(slots) == 1, 'MODEL3D_PART_MATERIAL',
            'This part does not have exactly one material now. Choose a material slot of the model.', asset=part_id)
    replaced = set(asset.parts[part_id]['meshes'])
    result.geometry.meshes = [mesh for mesh in result.geometry.meshes if mesh.id not in replaced]
    added = [copy(mesh) for mesh in meshes]
    for mesh in added:
        mesh.material = min(slots)
    added = _adopt(result.geometry, added, result.geometry.by_id())
    result.geometry.meshes += added
    originals = _originals(evidence)
    result.evidence.update(originals)
    result.parts[part_id].update(meshes=[mesh.id for mesh in added], evidence=sorted(originals))
    result.fixture = result.fixture or fixture or _marked(added)
    return _finish(result, 'replace', [part_id])


def split_part(asset, part_id, groups) -> SemanticAsset:
    """Cut the mesh of a part into new parts below it.

    ``groups`` maps each new name to its triangle numbers. Every triangle goes
    to exactly one group. The part itself stays, as the parent of the pieces.
    """
    result = _edit(asset, [part_id])
    part = result.parts[part_id]
    require(len(part['meshes']) == 1, 'MODEL3D_PART_SPLIT', 'Only a part with exactly one mesh can be split.', asset=part_id)
    require(isinstance(groups, dict) and len(groups) > 1
            and all(isinstance(faces, (list, tuple)) and faces for faces in groups.values()),
            'MODEL3D_PART_SPLIT', 'Name at least two pieces, each with a list of triangle numbers.', asset=part_id)
    meshes = result.geometry.by_id()
    mesh = meshes.pop(part['meshes'][0])
    faces = [face for faces in groups.values() for face in faces]
    require(all(isinstance(face, (int, np.integer)) and not isinstance(face, bool) for face in faces)
            and sorted(faces) == list(range(len(mesh.triangles))), 'MODEL3D_PART_SPLIT',
            f'Put each of the {len(mesh.triangles)} triangles, numbered from 0, into exactly one piece.', asset=part_id)
    for key, faces in groups.items():
        _new_name(asset, key)
        vertices, corners = np.unique(mesh.triangles[np.asarray(faces, dtype=np.int64)], return_inverse=True)
        piece = copy(mesh)
        piece.id = _free_name(key + ':mesh', meshes)
        piece.positions, piece.triangles = mesh.positions[vertices], corners.reshape(-1, 3)
        piece.attributes = {name: values[vertices] for name, values in mesh.attributes.items()}
        piece.morphs = {name: {kind: values[vertices] for kind, values in target.items()} for name, target in mesh.morphs.items()}
        piece.morph_defaults = dict(mesh.morph_defaults)
        meshes[piece.id] = piece
        result.parts[key] = {**_part(part_id, [piece.id], part['evidence']),
                             **{name: deepcopy(part[name]) for name in ('semantic', 'side', 'pivot')}}
    part['meshes'] = []
    result.geometry.meshes = list(meshes.values())
    return _finish(result, 'split', [part_id], groups)


def combine_parts(asset, part_ids, new_id) -> SemanticAsset:
    """Join parts with the same parent into one new part with one mesh, in the space of that parent."""
    result = _edit(asset, part_ids, minimum=2)
    _new_name(asset, new_id)
    old = [asset.parts[key] for key in part_ids]
    require(len({part['parent'] for part in old}) == 1 and len({part['visible'] for part in old}) == 1,
            'MODEL3D_PART_COMBINE', 'Combined parts need the same parent and the same visibility.')
    require(all(part['meshes'] for part in old), 'MODEL3D_PART_COMBINE', 'Every combined part needs a mesh of its own.')
    meshes = result.geometry.by_id()
    placed = [mesh for part in old
              for mesh in _placed([meshes.pop(name) for name in part['meshes']], part['matrix'])]
    first = placed[0]

    def layout(mesh):
        # Any other field of a mesh, also one added later, has to be the same in all of them.
        same = {item.name: getattr(mesh, item.name) for item in fields(mesh) if item.name not in
                ('id', 'positions', 'triangles', 'attributes', 'morphs', 'name', 'region', 'source_node', 'fixture')}
        return same, set(mesh.attributes), {name: set(target) for name, target in mesh.morphs.items()}

    require(all(layout(mesh) == layout(first) for mesh in placed), 'MODEL3D_PART_COMBINE',
            'Combined meshes need the same material, vertex attributes and morph targets.')
    offsets = np.cumsum([0] + [len(mesh.positions) for mesh in placed])
    merged = copy(first)
    merged.id, merged.name, merged.region, merged.source_node = _free_name(new_id + ':mesh', meshes), new_id, '', -1
    merged.positions = np.concatenate([mesh.positions for mesh in placed])
    merged.triangles = np.concatenate([mesh.triangles.astype(np.int64) + offset for mesh, offset in zip(placed, offsets)])
    merged.attributes = {name: np.concatenate([mesh.attributes[name] for mesh in placed]) for name in first.attributes}
    merged.morphs = {name: {kind: np.concatenate([mesh.morphs[name][kind] for mesh in placed]) for kind in target}
                     for name, target in first.morphs.items()}
    if _marked(placed):
        _mark([merged])
    result.geometry.meshes = [*meshes.values(), merged]

    new = _part(old[0]['parent'], [merged.id], sorted({key for part in old for key in part['evidence']}))
    new['visible'] = old[0]['visible']
    for name in ('semantic', 'side'):
        if len({part[name] for part in old}) == 1:
            new[name] = old[0][name]
    taken = set()
    for key, part in zip(part_ids, old):
        matrix = _matrix(part['matrix'], key)
        for item in part['attachments']:
            point = matrix[:3, :3] @ _numbers(item['point'], (3,), key) + matrix[:3, 3]
            new['attachments'].append(dict(id=_free_name(item['id'], taken), point=point.tolist(), target=item['target']))
            taken.add(new['attachments'][-1]['id'])
    for key in part_ids:
        del result.parts[key]
    result.parts[new_id] = new
    for part in result.parts.values():
        if part['parent'] in part_ids:
            above = _matrix(asset.parts[part['parent']]['matrix'], part['parent'])
            part.update(parent=new_id, matrix=(above @ _numbers(part['matrix'], (4, 4), new_id)).tolist())
        for item in part['attachments']:
            if item['target'] in part_ids:
                item['target'] = None if part is new else new_id
    return _finish(result, 'combine', part_ids, [new_id])


def change_material(asset, part_id, material) -> SemanticAsset:
    """Give the meshes of a part this glTF material. Other parts with the old one keep it."""
    result = _edit(asset, [part_id])
    require(isinstance(material, dict), 'MODEL3D_PART_MATERIAL', 'Expected a glTF material object.', asset=part_id)
    old = _slots(asset, part_id)
    require(bool(old), 'MODEL3D_PART_MATERIAL', 'This part has no mesh of its own. Change the parts below it.', asset=part_id)
    owned = set(asset.parts[part_id]['meshes'])
    geometry = result.geometry
    # Overwrite a slot that nothing else uses, so repeated changes leave no unused materials.
    own = old - {mesh.material for mesh in geometry.meshes if mesh.id not in owned}
    slot = min(own, default=len(geometry.materials))
    geometry.materials[slot:slot + 1] = [deepcopy(material)]
    for mesh in geometry.meshes:
        if mesh.id in owned:
            mesh.material = slot
    for key, item in [('', material), *_objects(material)]:
        for name in item if key == 'extensions' else ():
            if name not in geometry.extensions_used:
                geometry.extensions_used.append(name)
    return _finish(result, 'material', [part_id])
