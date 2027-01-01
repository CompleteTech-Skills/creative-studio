"""Read one imported character or model from a private, checked copy.

The Scene3D importer keeps an asset record, an import report, the source hierarchy
and a native rig folder for every import. This module copies exactly those
files out of a loaded project, checks that they belong together, and only then
lets the rig loader read them.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import sys

from rig_errors import RigError, decode_json
from rig_models import RigAsset, load_rig
from scene3d_capture import capture_verified_files
from scene3d_contracts import MAX_NODES, portable_path, require, validate_document
from scene3d_import import ImportedScene

REFERENCE = {'kind', 'id', 'version', 'path', 'sha256'}
MAX_CLIP_NAMES = 1024
_UNREADABLE = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
               OverflowError, RecursionError)


@dataclass(frozen=True)
class CapturedImport:
    """One imported asset. ``native_root`` exists only inside the context.

    ``imported`` has no library reference and no authoring nodes, because a
    project does not keep them. It fits the evaluators, not ``add_import``.
    """
    imported: ImportedScene
    rig: RigAsset
    native_root: Path


def _changed(message):
    raise RigError('SCENE3D_SOURCE_CHANGED', message, stage='scene3d-import-capture')


def _pin(inventory, reference):
    """Return the inventory record of an exact file reference."""
    path = portable_path(reference['path'])
    record = inventory.get(path)
    require(isinstance(record, dict) and isinstance(record.get('sha256'), str),
            'The project does not register this file: '+path)
    if record['sha256'] != reference['sha256']:
        _changed('A pin differs from the registered project file: '+path)
    return path, record


def _select(bundle, reference):
    """Choose the files of one import: record, report, hierarchy and native rig."""
    require(isinstance(bundle, dict) and isinstance(bundle.get('documents'), dict) and
            isinstance(bundle.get('inventory'), dict), 'Reading an import needs a project bundle from load_project.')
    require(isinstance(reference, dict) and set(reference) == REFERENCE and
            all(isinstance(value, str) for value in reference.values()) and
            reference['kind'] == 'scene3d-asset', 'Reading an import needs one exact Scene3D asset reference.')
    documents, inventory = bundle['documents'], bundle['inventory']
    asset_path, record = _pin(inventory, reference)
    require(asset_path in documents, 'The project does not register this asset.')
    asset = validate_document(documents[asset_path], 'asset')
    require(asset['id'] == reference['id'] and asset['version'] == reference['version'],
            'The asset reference names another asset or version.')
    entries = {entry['path']: entry for entry in asset['dependencies']}
    manifests = [path for path in entries if path.endswith('/native/rig.json')]
    require(len(manifests) == 1, 'The asset is not a native import: it needs exactly one native/rig.json.')
    native = str(PurePosixPath(manifests[0]).parent)
    folder = str(PurePosixPath(native).parent)
    paths = dict(asset=asset_path, native=native, manifest=manifests[0],
                 report=folder+'/import-report.json', hierarchy=folder+'/hierarchy.json')
    require(paths['report'] in entries and paths['hierarchy'] in entries,
            'The import report and hierarchy must be registered beside the native rig.')
    selected = {asset_path: record}
    for path, entry in entries.items():
        if path in (paths['report'], paths['hierarchy']) or path.startswith(native+'/'):
            _pin(inventory, entry)
            selected[path] = inventory[path]
    return asset, paths, selected


def _nodes(hierarchy):
    """Source node records with a unique index and a finite world matrix."""
    nodes = hierarchy.get('nodes') if isinstance(hierarchy, dict) else None
    require(isinstance(nodes, list) and 0 < len(nodes) <= MAX_NODES, 'The import hierarchy is malformed.')

    def number(value):
        return type(value) in (int, float) and abs(value) <= sys.float_info.max

    seen = set()
    for node in nodes:
        index = node.get('source_node') if isinstance(node, dict) else None
        require(type(index) is int and index >= 0 and index not in seen,
                'The import hierarchy has a missing or repeated source node.')
        seen.add(index)
        matrix = node.get('world_matrix')
        require(isinstance(matrix, list) and len(matrix) == 4 and
                all(isinstance(row, list) and len(row) == 4 and all(map(number, row)) for row in matrix),
                'The import hierarchy needs finite four-by-four world matrices.')
    return nodes, seen


def _check_rig(asset, paths, report, rig):
    """The record, the report and the loaded rig must describe the same import."""
    manifest = rig.manifest
    skeleton = asset['skeleton']
    require((skeleton is None) == (manifest['skeleton'] is None),
            'The asset and its native rig disagree about having a skeleton.')
    require(skeleton is None or skeleton['path'] == paths['manifest'] and
            skeleton['id'] == manifest['id'] and skeleton['version'] == manifest['version'],
            'The skeleton pin names another native rig.')
    source = manifest['source']
    require(asset['source']['sha256'] == report.get('source_sha256') == source['sha256'],
            'The asset, its report and its native rig name different original files.')
    require(type(report.get('fixture')) is bool and
            asset['provenance']['fixture'] == report['fixture'] == source['fixture'],
            'The asset, its report and its native rig disagree about the test fixture mark.')
    clips = {paths['native']+'/'+clip['path']: clip for clip in manifest['animations']}
    for pin in asset['animations']:
        clip = clips.get(pin['path'])
        require(pin['kind'] != 'hatch-3d-animation' or clip is not None and
                all(pin[key] == clip[key] for key in ('id', 'version', 'sha256')),
                'An animation pin names another native clip.')
    names = report.get('native_clip_map')
    require(isinstance(names, dict) and len(names) <= MAX_CLIP_NAMES and
            all(isinstance(clip, str) and clip in rig.clips for clip in names.values()),
            'The import report names a clip that the native rig does not have.')


def _load(admitted, reference, asset, paths, limits):
    def read(name):
        return decode_json((admitted/paths[name]).read_bytes())
    require(read('asset') == asset,
            'The bundle holds another version of the asset record than its file.')
    report, hierarchy = read('report'), read('hierarchy')
    require(isinstance(report, dict) and type(report.get('schema_version')) is int and
            report['schema_version'] == 1, 'The import report is malformed.')
    nodes, indexes = _nodes(hierarchy)
    require(hierarchy.get('source_inventory') == report.get('source_files'),
            'The import hierarchy and report describe different original files.')
    native_root = admitted/paths['native']
    try:
        rig = load_rig(native_root, limits=limits)
    except RigError:
        raise
    except _UNREADABLE as exc:
        raise RigError('SCENE3D_IMPORT_INVALID', 'The native rig files cannot be read ('+type(exc).__name__+').',
                       stage='scene3d-import-capture') from exc
    _check_rig(asset, paths, report, rig)
    meshes = rig.geometry.by_id()
    for component in asset['components'].values():
        require(all(mesh in meshes and meshes[mesh].source_node in indexes for mesh in component),
                'An imported component names a mesh or source node that is not there.')
    return CapturedImport(ImportedScene({}, reference, asset, [], nodes, report), rig, native_root)


@contextmanager
def resolve_captured_import(bundle, asset_reference, source_root, *, limits=None):
    """Yield one imported asset, read from a private copy of its own files.

    ``bundle`` comes from ``load_project(source_root)`` and ``asset_reference``
    is the exact reference that a scene node carries. ``limits`` lowers the rig
    loader's budgets, for example ``{'vertices': 100000}``. The copy is removed
    when the context ends. Nothing in the project is changed.
    """
    reference = deepcopy(asset_reference)
    asset, paths, selected = _select(bundle, reference)
    with ExitStack() as stack:
        try:
            admitted = stack.enter_context(capture_verified_files(source_root, selected))
        except RigError as exc:
            if exc.report['code'] != 'LIBRARY_SOURCE':
                raise
            # The shared reader names the full local path; keep it out of the message.
            raise RigError('SCENE3D_SOURCE_CHANGED', 'A registered file of the import is missing or cannot be read.',
                           stage='scene3d-import-capture') from exc
        captured = _load(admitted, reference, asset, paths, limits)
        yield captured
