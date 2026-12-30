"""Run an offline, disposable AssetLibrary backup and missing-payload rehearsal."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
from pygltflib import GLTF2

from asset_library import AssetLibrary
from director_assets import ROBOTS, build_assets
from rig_errors import RigError, sha256


def _inventory(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): sha256(path)
            for path in sorted(root.rglob('*')) if path.is_file()}


def _decode_rigged(payload: bytes) -> dict:
    """Decode mesh and skin accessors from an actual GLB payload."""
    gltf = GLTF2().load_from_bytes(payload)
    blob = gltf.binary_blob()
    if not gltf.skins or not gltf.skins[0].joints:
        raise ValueError('rigged GLB has no joints')
    joints = weights = vertices = 0
    for mesh in gltf.meshes or []:
        for primitive in mesh.primitives:
            attrs = primitive.attributes
            if attrs.POSITION is None or attrs.JOINTS_0 is None or attrs.WEIGHTS_0 is None:
                raise ValueError('rigged GLB lacks geometry or skin attributes')
            for index, width in ((attrs.POSITION, 3), (attrs.JOINTS_0, 4), (attrs.WEIGHTS_0, 4)):
                accessor = gltf.accessors[index]
                view = gltf.bufferViews[accessor.bufferView]
                offset = (view.byteOffset or 0) + (accessor.byteOffset or 0)
                dtype = '<u2' if index == attrs.JOINTS_0 else '<f4'
                values = np.frombuffer(blob, dtype=dtype, count=accessor.count * width,
                                       offset=offset).reshape(-1, width)
                if not np.isfinite(values.astype(float)).all():
                    raise ValueError('non-finite geometry or skin accessor')
                if index == attrs.POSITION:
                    vertices += accessor.count
                elif index == attrs.JOINTS_0:
                    joints += accessor.count
                    if values.max(initial=0) >= len(gltf.skins[0].joints):
                        raise ValueError('joint index exceeds skin joint list')
                else:
                    weights += accessor.count
                    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-4):
                        raise ValueError('skin weights do not sum to one')
    if not vertices or joints != weights:
        raise ValueError('empty geometry or mismatched skin accessor counts')
    return {'joints': len(gltf.skins[0].joints), 'vertices': vertices,
            'weighted_vertices': weights}


def _exercise(root: Path) -> dict:
    source = root / 'source'
    build = build_assets(source, seed=42)
    original_inventory = _inventory(source)
    source_library = AssetLibrary(source / 'library')
    source_snapshot = {}
    for name, item in build['assets'].items():
        reference = item['reference']
        manifest = source_library.inspect(reference, verify_payloads=True)
        source_snapshot[name] = {
            'reference': dict(reference), 'manifest': manifest,
            'payloads': {record['path']: source_library.read_file(reference, record['path'])
                         for record in manifest['files']},
        }
    backup_path = root / 'relocated-library'
    backup_receipt = source_library.backup(backup_path)
    relocated = AssetLibrary(backup_path)

    references_exact = manifests_exact = payloads_exact = True
    expected_references = sorted((row['reference'] for row in source_snapshot.values()),
                                 key=lambda row: (row['id'], row['version']))
    references_exact = [dict(row) for row in relocated.list_references()] == expected_references
    payload_count = 0
    rig_checks = {}
    for name, item in build['assets'].items():
        reference = item['reference']
        restored_manifest = relocated.inspect(reference, verify_payloads=True)
        original = source_snapshot[name]
        references_exact &= (dict(reference) == original['reference']
                             and relocated.resolve(reference) == original['manifest'])
        manifests_exact &= restored_manifest == original['manifest']
        for record in restored_manifest['files']:
            original_bytes = original['payloads'][record['path']]
            restored_bytes = relocated.read_file(reference, record['path'])
            payloads_exact &= (hashlib.sha256(original_bytes).hexdigest() == record['sha256']
                               == hashlib.sha256(restored_bytes).hexdigest()
                               and original_bytes == restored_bytes)
            payload_count += 1
        if name in ROBOTS:
            path = name + '-rigged.glb'
            rig_checks[name] = _decode_rigged(relocated.read_file(reference, path))

    # Damage a separate disposable library's index projection. Canonical
    # immutable records retain the exact payload required by recover_blob.
    damage_path = root / 'damage-library'
    source_library.backup(damage_path)
    damaged = AssetLibrary(damage_path)
    target_name = sorted(ROBOTS)[0]
    target = build['assets'][target_name]['reference']
    manifest = damaged.inspect(target, verify_payloads=True)
    rig_record = next(row for row in manifest['files'] if row['role'] == 'rig')
    retained = source_snapshot[target_name]['payloads'][rig_record['path']]
    with sqlite3.connect(damage_path / 'library.sqlite3') as db:
        db.execute('DELETE FROM blobs WHERE sha256=?', (rig_record['sha256'],))
        db.commit()
    verified_failed = False
    try:
        damaged.resolve(target)
    except RigError:
        verified_failed = True
    unrelated = all(damaged.read_file(build['assets'][name]['reference'], build['assets'][name]['source'])
                    for name in build['assets'] if name != target_name)
    wrong_refused = False
    try:
        damaged.recover_blob(rig_record['sha256'], b'wrong payload', expected_bytes=rig_record['bytes'])
    except RigError:
        wrong_refused = True
    repair_receipt = damaged.recover_blob(rig_record['sha256'], retained,
                                          expected_bytes=rig_record['bytes'])
    repaired = damaged.read_file(target, rig_record['path'])
    measurements_restored = (repaired == retained
                             and hashlib.sha256(repaired).hexdigest() == rig_record['sha256']
                             and _decode_rigged(repaired) == rig_checks[target_name])
    source_unchanged = original_inventory == _inventory(source)
    occupied = root / 'occupied-destination'
    occupied.mkdir()
    marker = occupied / 'keep.txt'
    marker.write_text('preserve')
    refused = False
    try:
        source_library.backup(occupied)
    except RigError:
        refused = True
    existing_preserved = refused and marker.read_text() == 'preserve' and len(list(occupied.iterdir())) == 1
    return {
        'schema_version': 1, 'kind': 'asset-library-recovery-demo',
        'fixture': True, 'provider_executed': False, 'production_approved': False,
        'review_status': 'unreviewed',
        'backup': {'assets_compared': len(build['assets']), 'payloads_compared': payload_count,
                   'refs_exact': bool(references_exact), 'manifests_exact': bool(manifests_exact),
                   'payload_digests_exact': bool(payloads_exact), 'rigged_glbs_decoded': rig_checks,
                   'backup_versions': backup_receipt['versions']},
        'recovery': {'affected_reference': target, 'affected_path': rig_record['path'],
                     'verified_resolution_failed': verified_failed,
                     'unrelated_assets_readable': bool(unrelated), 'wrong_bytes_refused': wrong_refused,
                     'exact_bytes_recovered': bool(repair_receipt['repaired']),
                     'measurements_restored': bool(measurements_restored)},
        'preservation': {'source_unchanged': source_unchanged,
                         'existing_destination_refused': existing_preserved},
    }

def run_recovery_demo(destination) -> dict:
    """Create a report in a new destination after exercising private temp copies."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError('destination must be new')
    destination.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='.asset-recovery-demo-', dir=destination) as temporary:
        report = _exercise(Path(temporary))
    (destination / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True,
                        help='new directory for the JSON report')
    args = parser.parse_args(argv)
    try:
        report = run_recovery_demo(args.destination)
        print(json.dumps(report, indent=2, sort_keys=True))
        passed = (report['backup']['refs_exact'] and report['backup']['manifests_exact']
                  and report['backup']['payload_digests_exact']
                  and report['recovery']['verified_resolution_failed']
                  and report['recovery']['unrelated_assets_readable']
                  and report['recovery']['wrong_bytes_refused']
                  and report['recovery']['exact_bytes_recovered']
                  and report['recovery']['measurements_restored']
                  and report['preservation']['source_unchanged']
                  and report['preservation']['existing_destination_refused'])
        return 0 if passed else 1
    except (RigError, OSError, ValueError) as exc:
        print(json.dumps({'status': 'failed', 'code': getattr(exc, 'report', {}).get('code', 'DEMO_FAILED')}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
