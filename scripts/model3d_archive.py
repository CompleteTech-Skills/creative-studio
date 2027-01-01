"""Pack a fully verified local Model3D asset into an exclusive, reproducible ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

from model3d_contracts import LIMITS, validate_contract
from model3d_validation import validate_file
from rig_errors import RigError, require, sha256_and_size
from reproducible_archive import pack


def _ref(root: Path, path: Path, media_type: str) -> dict:
    """Describe a verified regular file using a portable root-relative name."""
    relative = path.relative_to(root).as_posix()
    digest, size = sha256_and_size(path)
    return dict(path=relative, sha256=digest, bytes=size, media_type=media_type)


def _verify_zip(path: Path, records: list[dict]) -> None:
    expected = {item['path']: item for item in records}
    with zipfile.ZipFile(path, 'r') as archive:
        infos = archive.infolist()
        require(len(infos) == len(expected) and {item.filename for item in infos} == set(expected),
                'MODEL3D_ARCHIVE', 'Created ZIP members differ from the verified inventory.', stage='model3d')
        for info in infos:
            record = expected[info.filename]
            require(info.file_size == record['bytes'], 'MODEL3D_ARCHIVE',
                    'Created ZIP member size differs from the verified inventory.', stage='model3d', asset=info.filename)
            digest = hashlib.sha256()
            size = 0
            with archive.open(info, 'r') as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    size += len(chunk)
                    digest.update(chunk)
            require(size == record['bytes'] and digest.hexdigest() == record['sha256'],
                    'MODEL3D_ARCHIVE', 'Created ZIP member hash differs from the verified inventory.',
                    stage='model3d', asset=info.filename)


def pack_asset(manifest_path, destination, *, root=None, max_members=10000,
               max_bytes=1024 * 1024 * 1024) -> dict:
    """Validate and pack an asset's exact dependency closure.

    ``destination`` must be a new ZIP path under ``root`` so the returned
    archive reference remains portable within the selected project.
    """
    manifest_path = Path(manifest_path).absolute()
    root = Path(root).absolute() if root is not None else manifest_path.parent
    destination = Path(destination).absolute()
    require(root.is_dir() and not root.is_symlink(), 'MODEL3D_ROOT',
            'Choose a regular project directory, not a link.', stage='model3d')
    root = root.resolve()
    manifest_path = manifest_path.resolve(strict=True)
    destination_parent = destination.parent.resolve(strict=True)
    require(destination_parent == root or root in destination_parent.parents,
            'MODEL3D_PATH', 'Archive destination must be inside the selected project root.', stage='model3d')
    if destination.exists():
        raise FileExistsError(destination)
    try:
        manifest_relative = manifest_path.relative_to(root).as_posix()
    except ValueError as exc:
        raise RigError('MODEL3D_PATH', 'Manifest is outside the selected project root.', stage='model3d') from exc

    manifest_fingerprint = sha256_and_size(manifest_path)
    validation = validate_file(manifest_path, root)
    require(sha256_and_size(manifest_path) == manifest_fingerprint, 'MODEL3D_CHANGED',
            'The asset manifest changed during full validation.', stage='model3d', asset=manifest_relative)
    require(validation['payloads_verified'] and validation['geometry_inspected'], 'MODEL3D_VALIDATION',
            'Full payload and geometry validation is required before packing.', stage='model3d')
    # Read the manifest again only after validation. Its hash and size are checked
    # as it is staged, alongside every file in the validator's exact closure.
    from rig_errors import read_json
    document = read_json(manifest_path)
    require(document.get('kind') == 'model3d-asset', 'MODEL3D_ARCHIVE',
            'The selected manifest must describe a Model3D asset.', stage='model3d')
    manifest_ref = _ref(root, manifest_path, 'application/json')
    inventory_by_name = {record['path']: record for record in validation['files']}
    inventory_by_name[manifest_relative] = manifest_ref
    records = [inventory_by_name[name] for name in sorted(inventory_by_name)]
    require(len(records) <= max_members and sum(item['bytes'] for item in records) <= max_bytes,
            'MODEL3D_BUDGET', 'Archive inventory exceeds the selected member or byte budget.', stage='model3d')
    require(len(records) <= LIMITS['files'] and all(item['bytes'] <= LIMITS['file_bytes'] for item in records),
            'MODEL3D_BUDGET', 'Archive inventory exceeds the Model3D contract limits.', stage='model3d')

    destination_ref_path = destination.relative_to(root).as_posix()
    destination_ref = dict(path=destination_ref_path, sha256='0' * 64, bytes=1, media_type='application/zip')
    # Keep all staging beside the destination to make publication a same-volume,
    # atomic exclusive hard link. The staged project has only declared names.
    with tempfile.TemporaryDirectory(prefix='.model3d-archive-', dir=destination.parent) as temporary:
        temporary_root = Path(temporary)
        for record in records:
            source = root / record['path']
            target = temporary_root / record['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with source.open('rb') as incoming, target.open('xb') as outgoing:
                for chunk in iter(lambda: incoming.read(1024 * 1024), b''):
                    size += len(chunk)
                    digest.update(chunk)
                    outgoing.write(chunk)
            require(size == record['bytes'] and digest.hexdigest() == record['sha256'],
                    'MODEL3D_CHANGED', 'A verified source file changed before archive staging.',
                    stage='model3d', asset=record['path'])
        staged_zip = temporary_root / 'transfer.zip'
        pack(temporary_root, [item['path'] for item in records], staged_zip, 'zip',
             max_members=max_members, max_bytes=max_bytes)
        _verify_zip(staged_zip, records)
        zip_digest, zip_size = sha256_and_size(staged_zip)
        destination_ref.update(sha256=zip_digest, bytes=zip_size)
        try:
            os.link(staged_zip, destination)
        except FileExistsError:
            raise
        except OSError as exc:
            raise RigError('MODEL3D_PUBLISH', 'Could not publish the ZIP exclusively on this filesystem.',
                           stage='model3d') from exc

    asset_ref = dict(id=document['id'], version=document['version'], manifest=manifest_ref)
    archive_id = document['id'] + '-archive'
    if len(archive_id) > 128:
        archive_id = document['id'][:120] + '-archive'
    record = dict(schema_version=1, kind='model3d-archive', id=archive_id,
                  version=document['version'], subject=dict(id=document['id'], version=document['version']),
                  owner='model3d', native_evidence=[manifest_ref], archive=destination_ref, format='zip',
                  asset=asset_ref, inventory=records, status='created', restoration_evidence=None,
                  preserved_reviews=list(document.get('review', {}).get('evidence', [])), extensions=[])
    validate_contract(record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='Existing Model3D asset JSON manifest.')
    parser.add_argument('--root', help='Project root for every referenced path (default: manifest directory).')
    parser.add_argument('--destination', required=True, help='New ZIP path under the selected project root.')
    parser.add_argument('--max-members', type=int, default=10000)
    parser.add_argument('--max-bytes', type=int, default=1024 * 1024 * 1024)
    args = parser.parse_args(argv)
    try:
        result = pack_asset(args.manifest, args.destination, root=args.root,
                            max_members=args.max_members, max_bytes=args.max_bytes)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(ok=False, error=dict(code='MODEL3D_ARCHIVE', message=str(exc))),
                         indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
