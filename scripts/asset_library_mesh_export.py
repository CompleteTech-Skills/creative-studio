"""Export one exact canonical library entry as a verified standalone mesh."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from atomic_publish import _rename_no_replace
from asset_library import AssetLibrary
from model3d_interchange import export_mesh
from model3d_mesh_import import import_canonical
from rig_errors import RigError, require
from rig_import import load_character_model


_SCOPE = ('Flattened standalone geometry from one exact canonical library entry; '
          'scene hierarchy, skins, animation, and source polygon topology are outside this export.')


def _same_record(before, after):
    """Compare material structure exactly with tolerance for encoded floats."""
    if isinstance(before, dict) and isinstance(after, dict):
        return (before.keys() == after.keys()
                and all(_same_record(before[key], after[key]) for key in before))
    if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        return len(before) == len(after) and all(_same_record(a, b) for a, b in zip(before, after))
    if type(before) in (int, float) and type(after) in (int, float):
        return bool(np.isclose(before, after, rtol=1e-6, atol=1e-7))
    return type(before) is type(after) and before == after


def _compare_geometry(expected, actual):
    """Compare decoded triangles, their materials, and texture byte dependencies."""
    if expected.triangle_count != actual.triangle_count or len(expected.meshes) != len(actual.meshes):
        return False
    for before, after in zip(expected.meshes, actual.meshes):
        if before.material != after.material or before.triangles.shape != after.triangles.shape:
            return False
        if not (0 <= before.material < len(expected.materials)
                and 0 <= after.material < len(actual.materials)):
            return False
        # Slot numbers alone are insufficient: a serializer can preserve the
        # assignment while changing factors or a texture reference.
        if not _same_record(expected.materials[before.material], actual.materials[after.material]):
            return False
        a = before.positions[before.triangles]
        b = after.positions[after.triangles]
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-5, atol=1e-7):
            return False
    if len(expected.images) != len(actual.images) or len(expected.textures) != len(actual.textures):
        return False
    return all(a.mime_type == b.mime_type and a.data == b.data
               for a, b in zip(expected.images, actual.images)) and expected.textures == actual.textures


def _reject_loss(manifest, model):
    compatibility = manifest['compatibility']
    require(not compatibility.get('animation_channels') and not compatibility.get('rig_signature')
            and not compatibility.get('skeleton_signature'),
            'ASSET_MESH_LOSS', 'This exact version declares animation or rig requirements unsupported by mesh export.')
    require(not compatibility.get('extensions'), 'ASSET_MESH_LOSS',
            'This exact version declares required extensions unsupported by standalone mesh export.')
    require(not model.weights and not model.clips, 'ASSET_MESH_LOSS',
            'The selected entry contains skin weights or animation clips.')
    require(all(not mesh.morphs for mesh in model.geometry.meshes), 'ASSET_MESH_LOSS',
            'The selected entry contains morph targets unsupported by standalone mesh export.')
    require(not any(getattr(model.geometry, 'extensions_used', ())), 'ASSET_MESH_LOSS',
            'The selected entry uses extensions unsupported by standalone mesh export.')


def export_library_mesh(library, ref, destination, *, entry=None, format='glb', limits=None):
    """Export an unambiguous entry from one exact immutable AssetRef.

    ``library`` implements the canonical AssetLibrary reader. The new output
    directory contains the native export, complete source inventory, inventory
    hashes and a receipt bound to the exact reference and selected entry.
    """
    require(format in ('glb', 'gltf', 'obj'), 'ASSET_MESH_FORMAT', 'Choose glb, gltf or obj.')
    with import_canonical(library, ref, entry=entry, limits=limits) as captured:
        manifest = captured.provenance['manifest']
        _reject_loss(manifest, captured.model)
        selected = captured.provenance['source_entry']
        source_record = next((item for item in captured.source_records if item['path'] == selected), None)
        require(source_record is not None, 'ASSET_MESH_INVENTORY', 'Selected entry is absent from verified source inventory.')

        destination = Path(destination).absolute()
        parent = destination.parent.resolve(strict=True)
        destination = parent / destination.name
        require(not destination.exists() and not destination.is_symlink(), 'ASSET_MESH_EXISTS',
                'Export destination must not exist.')
        stage = Path(tempfile.mkdtemp(prefix='.asset-library-mesh-', dir=parent))
        try:
            native_dir = stage / 'native'
            native = export_mesh(captured.model.geometry, native_dir, format=format, limits=limits)
            artifact = native_dir / ('model.' + format)
            reopened = load_character_model(artifact, limits=limits).geometry
            require(_compare_geometry(captured.model.geometry, reopened), 'ASSET_MESH_ROUNDTRIP',
                    'Reopened staged output differs in triangles, material assignments or texture dependencies.')
            # Keep the documented root-level model filename while retaining any
            # external glTF dependencies produced beside it.
            for path in native_dir.iterdir():
                path.rename(stage / path.name)
            native_dir.rmdir()
            files = {}
            for path in sorted(stage.iterdir()):
                if path.is_file():
                    data = path.read_bytes()
                    files[path.name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'role': 'payload'}
            for record in captured.source_records:
                source_path = 'source/' + record['path']
                source_data = (captured.root / record['path']).read_bytes()
                target = stage / source_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source_data)
                files[source_path] = {'bytes': len(source_data), 'sha256': hashlib.sha256(source_data).hexdigest(), 'role': 'source'}
            inventory = {'schema_version': 1, 'files': dict(sorted(files.items()))}
            (stage / 'inventory.json').write_text(json.dumps(inventory, sort_keys=True, indent=2) + '\n', encoding='utf-8')
            receipt = {'schema_version': 1, 'source_ref': ref, 'source_entry': selected,
                       'source_sha256': source_record['sha256'], 'geometry_scope': _SCOPE,
                       'format': format, 'comparison': 'reopened triangles, material assignments and texture bytes matched'}
            (stage / 'receipt.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n', encoding='utf-8')
            _rename_no_replace(stage, destination)
            return receipt
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True, help='Canonical local library directory')
    parser.add_argument('--reference', required=True, help='JSON file containing one exact AssetRef')
    parser.add_argument('--destination', required=True, help='New output directory')
    parser.add_argument('--entry', help='Exact inventoried geometry entry; required when ambiguous')
    parser.add_argument('--format', choices=('glb', 'gltf', 'obj'), default='glb')
    args = parser.parse_args(argv)
    try:
        ref = json.loads(Path(args.reference).read_text(encoding='utf-8'))
        result = export_library_mesh(AssetLibrary(args.library), ref, args.destination,
                                     entry=args.entry, format=args.format)
        print(json.dumps({'ok': True, **result}, sort_keys=True))
        return 0
    except RigError as exc:
        error = exc.report
        print(json.dumps({'ok': False, 'error': error}, sort_keys=True))
        return 2
    except (OSError, ValueError) as exc:
        error = {'code': 'ASSET_MESH_CLI', 'message': 'Export failed.'}
        print(json.dumps({'ok': False, 'error': error}, sort_keys=True))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
