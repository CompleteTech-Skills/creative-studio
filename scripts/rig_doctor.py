"""3D availability inspection without importing NumPy, Blender or a browser."""
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess


def rig_capability_description():
    return dict(schema_version=1,command='python scripts/hatch.py rig',optional=True,
        inputs=['glb','gltf','obj','blend'],coordinate_system='RH +Y up +Z forward; meters; XYZW quaternions',
        templates=['humanoid','quadruped','winged-creature','robotic','custom'],
        exports=['glb','gltf','blend','transparent-frames','portable-zip'],
        review='Hash-bound numerical evidence and separate visual approval; synthetic fixtures retain their provenance.',
        generation_provider='No remote 3D provider is configured. Import genuine generated meshes with their provenance.')


def _validator_module_root(scripts):
    # Resolve as the adapter would, without executing the validator's entry point.
    node = shutil.which('node')
    if not node:
        return None
    adapter = scripts / 'rig_validate_gltf.cjs'
    resolve = """
        const adapterRequire = require('module').createRequire(process.argv[1]);
        process.stdout.write(adapterRequire.resolve(process.env.HATCH_GLTF_VALIDATOR_ROOT));
    """
    try:
        result = subprocess.run([node, '-e', resolve, str(adapter)], capture_output=True,
                                encoding='utf-8', timeout=5, check=True)
        entry = Path(result.stdout)
        if entry.is_absolute():
            for directory in entry.parents:
                if directory.name == 'node_modules':
                    break
                if (directory / 'package.json').is_file():
                    return directory
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def _has_gltf_validator():
    scripts = Path(__file__).resolve().parent
    override = os.environ.get('HATCH_GLTF_VALIDATOR_ROOT')
    if not override:
        root = scripts.parent / 'tools/rig/node_modules/gltf-validator'
    else:
        # Node resolves explicit relative requests from rig_validate_gltf.cjs.
        request = override.replace(os.sep, '/')
        root = Path(override)
        if request in ('.', '..') or request.startswith(('./', '../')):
            root = Path(os.path.normpath(scripts / root))
        elif not root.is_absolute():
            root = _validator_module_root(scripts)
            if root is None:
                return False
    manifest = root / 'package.json'
    try:
        if not manifest.is_file():
            return False
        package = json.loads(manifest.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(package, dict) and package.get('name') == 'gltf-validator'


def doctor():
    packages={}
    for name in ('numpy','jsonschema','Pillow','playwright','pygltflib'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    blender=os.environ.get('HATCH_BLENDER') or shutil.which('blender')
    return dict(ok=bool(packages['numpy'] and packages['jsonschema']),packages=packages,blender=blender,
        node=shutil.which('node'),khronos_validator=_has_gltf_validator(),offline_three_version='0.180.0',
        ffmpeg=shutil.which('ffmpeg'),capabilities=rig_capability_description(),
        note='Missing optional authoring/viewer tools do not disable the existing 2D workflow.')
