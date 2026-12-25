"""Save and load the revisions of a model with named parts."""
from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile

from atomic_publish import _rename_no_replace
from model3d_semantic import MAX_EVIDENCE_BYTES, SemanticAsset, _mark, part_signatures, validate_asset
from rig_contracts import DEFAULT_LIMITS, validate_contract
from rig_errors import RigError, atomic_bytes, atomic_json, normalize_root, object_hash, open_payload, require
from rig_load_limits import LoadBudget
from rig_models import load_geometry, save_geometry

__all__ = ['save_asset', 'load_asset']

MANIFEST = 'semantic.json'
_FIELDS = {'schema_version', 'kind', 'id', 'version', 'fixture', 'geometry', 'parts', 'history', 'evidence', 'sha256'}


def _evidence_name(digest):
    return f'evidence/{digest}.bin'


def _write(asset, stage):
    manifest = dict(schema_version=1, kind='model3d-semantic-asset', id=asset.id, version=asset.version, fixture=asset.fixture,
                    geometry=save_geometry(stage, asset.geometry), parts=asset.parts, history=asset.history,
                    evidence=sorted(asset.evidence))
    for digest, data in asset.evidence.items():
        atomic_bytes(stage / _evidence_name(digest), data)
    manifest['sha256'] = object_hash(manifest)
    atomic_json(stage / MANIFEST, manifest)
    require(part_signatures(load_asset(stage)) == part_signatures(asset), 'MODEL3D_SEMANTIC_ROUNDTRIP',
            'The saved model differs from the one in memory.')
    return manifest['sha256']


def save_asset(asset, destination) -> dict:
    """Write one revision into a new folder. An existing folder is never touched."""
    validate_asset(asset)
    destination = Path(destination).absolute()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.semantic-', dir=destination.parent) as temporary:
            stage = Path(temporary) / 'asset'
            stage.mkdir()
            digest = _write(asset, stage)
            try:
                _rename_no_replace(stage, destination)
            except FileExistsError as exc:
                raise RigError('MODEL3D_SEMANTIC_EXISTS', 'The destination exists. Save every revision into a new folder.',
                               asset=destination.name) from exc
    except OSError as exc:
        raise RigError('MODEL3D_SEMANTIC_IO', f'The model could not be saved: {exc.strerror}',
                       asset=destination.name) from exc
    return dict(id=asset.id, version=asset.version, sha256=digest)


def _check_manifest(manifest):
    require(isinstance(manifest, dict) and manifest.get('kind') == 'model3d-semantic-asset',
            'MODEL3D_SEMANTIC_SCHEMA', 'This folder holds no saved model with named parts.')
    require(type(manifest.get('schema_version')) is int and manifest['schema_version'] == 1 and set(manifest) == _FIELDS,
            'MODEL3D_SEMANTIC_SCHEMA', 'This version of the format is not supported.')
    require(manifest['sha256'] == object_hash({key: value for key, value in manifest.items() if key != 'sha256'}),
            'MODEL3D_SEMANTIC_HASH', MANIFEST + ' was changed after it was saved.')
    validate_contract(manifest['geometry'], 'GeometryAsset')
    require(isinstance(manifest['evidence'], list) and all(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest)
                                                           for digest in manifest['evidence']),
            'MODEL3D_SEMANTIC_SCHEMA', 'The list of original files is damaged.')


def load_asset(root) -> SemanticAsset:
    """Read one saved revision and check every file it names against its hash."""
    require(os.path.isdir(root), 'MODEL3D_SEMANTIC_MISSING', 'The folder of the saved model does not exist.',
            asset=os.path.basename(root))
    root = normalize_root(root)
    budget = LoadBudget(DEFAULT_LIMITS)
    manifest = budget.json(root / MANIFEST)
    _check_manifest(manifest)
    evidence, remaining = {}, MAX_EVIDENCE_BYTES
    for digest in manifest['evidence']:
        with open_payload(root, _evidence_name(digest)) as (stream, _):
            evidence[digest] = stream.read(remaining + 1)
        remaining -= len(evidence[digest])
        require(remaining >= 0, 'MODEL3D_SEMANTIC_LIMIT', 'The original files exceed their byte limit.')
    try:
        geometry = load_geometry(root, manifest['geometry'], budget=budget)
    except RigError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        raise RigError('MODEL3D_SEMANTIC_GEOMETRY', 'The saved geometry is damaged.') from exc
    if manifest['fixture'] is True:
        _mark(geometry.meshes)
    return validate_asset(SemanticAsset(geometry, manifest['parts'], manifest['id'], manifest['version'],
                                        manifest['history'], evidence, manifest['fixture']))
