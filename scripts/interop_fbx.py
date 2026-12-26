#!/usr/bin/env python3
"""Import one binary FBX file through headless Blender into a canonical GLB.

The new destination directory receives the exact original (``source.fbx``), the GLB
(``model.glb``) and an ``interop-loss-report`` (``loss-report.json``). Blender does the FBX
parsing in a separate, resource-limited process; nothing here reads FBX geometry itself.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

from rig_errors import RigError, atomic_json, decode_json, open_payload, require, sha256, slug

MAGIC = b'Kaydara FBX Binary\x20\x20\x00\x1a\x00'
MINIMUM_FBX_VERSION = 7100  # Blender's importer reads nothing older.
WORKER = Path(__file__).resolve().with_name('interop_fbx_worker.py')
PRLIMIT = Path('/usr/bin/prlimit')
MAX_LOG_BYTES = 1024 * 1024
MAX_REPORT_BYTES = 4 * 1024 * 1024
MINIMUM_MEMORY = 512 * 1024 ** 2

APPROXIMATED = {
    'scene.node': 'Pivots, rotation order and geometric offsets are baked into one transform.',
    'material': 'Phong or Lambert shading is estimated as metallic-roughness PBR.',
    'morph': 'Positions are kept; shape normals are recomputed.',
    'animation.clip': 'Curves are resampled once per frame at the file frame rate.',
    'mesh.polygon': 'Triangulated.',
    'skin.influence': 'Vertices over the influence limit keep their strongest weights, renormalized.',
    'skin.nonlinear': 'Dual-quaternion or blended skinning becomes linear skinning.',
    'texture.embedded': 'Re-encoded or combined with another channel.',
}
UNSUPPORTED = {
    'mesh': 'No object uses this mesh, or it has no faces.',
    'mesh.triangle': 'Missing from the exported geometry.',
    'mesh.loose-edge': 'Edges without a face are not exported.',
    'mesh.uv-set': 'Only the first two UV sets are kept.',
    'mesh.color-set': 'Only the active color set is kept.',
    'skeleton.bone': 'Blender did not create this bone.',
    'skin': 'Not connected to an exported mesh and skeleton.',
    'morph': 'Not connected to an exported mesh.',
    'material': 'Not used by any exported face.',
    'animation.clip': 'Holds no transform or blend-shape animation that could be imported.',
    'animation.layer': 'Only the base layer of each animation stack is imported.',
    'animation.property': 'Animated property without a canonical equivalent.',
    'animation.skinned-mesh': 'Object motion of a mesh bound to a skeleton is not imported.',
    'texture.embedded': 'Not connected to an exported material input.',
    'texture.external': 'Files named by the FBX are never opened; embed the media and export again.',
    'custom-property': 'User properties are not carried over.',
    'constraint': 'Constraints and character rigs are not evaluated or converted.',
    'camera': 'Character import keeps no cameras.',
    'light': 'Character import keeps no lights.',
}


@dataclass
class FbxImport:
    model: Any
    loss_report: dict
    result: dict


def _need(condition, code, message, **details):
    require(condition, 'INTEROP_' + code, message, stage='interop', **details)


def _capture(path, target, limits):
    """Copy the exact source once through the no-follow opener; hash the bytes copied."""
    source = Path(path).absolute()
    _need(source.suffix.lower() == '.fbx', 'FORMAT', 'Choose an .fbx file.', asset=source.name)
    try:
        parent = source.parent.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RigError('RIG_SOURCE', 'Choose a regular FBX file.', stage='interop', asset=source.name) from exc
    maximum = min(limits['source_bytes'], limits['dependency_bytes'])
    digest, count = hashlib.sha256(), 0
    with open_payload(parent, source.name) as (stream, info), target.open('xb') as output:
        require(info.st_size <= maximum, 'RIG_LIMIT_SOURCE', 'FBX exceeds its byte budget.', stage='interop',
                asset=source.name, expected=maximum, observed=info.st_size)
        header = stream.read(len(MAGIC) + 4)
        _need(header.startswith(MAGIC), 'FBX_FORMAT', 'Only binary FBX files can be imported.', asset=source.name,
              correction='Export again as binary FBX 7.1 or later; ASCII FBX is not supported.')
        _need(len(header) == len(MAGIC) + 4, 'FBX_FORMAT', 'The FBX header is truncated.', asset=source.name)
        version, = struct.unpack_from('<I', header, len(MAGIC))
        _need(version >= MINIMUM_FBX_VERSION, 'FBX_VERSION', 'The FBX version is too old for Blender.',
              asset=source.name, expected=MINIMUM_FBX_VERSION, observed=version)
        data = header
        while data:
            count += len(data)
            require(count <= info.st_size, 'RIG_SOURCE_CHANGED', 'Source grew during capture.', asset=source.name)
            digest.update(data)
            output.write(data)
            data = stream.read(1024 ** 2)
        require(count == info.st_size, 'RIG_SOURCE_CHANGED', 'Source size changed during capture.', asset=source.name)
    return dict(path='source.fbx', sha256=digest.hexdigest()), count, version


def _blender(executable):
    value = executable or os.environ.get('HATCH_BLENDER') or shutil.which('blender')
    _need(value and Path(value).is_file(), 'BLENDER_MISSING', 'FBX import needs Blender 4.5 LTS.',
          correction='Install Blender 4.5 LTS and set HATCH_BLENDER to the program file, or pass --blender.')
    _need(sys.platform == 'linux' and PRLIMIT.is_file(), 'PLATFORM',
          'FBX import runs only on Linux, where prlimit can bound the Blender process.')
    return str(Path(value).absolute())


def _peak_memory(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text(encoding='ascii', errors='replace').splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass  # The process ended between the poll and this read.
    return 0


def _failure(log, root):
    """Return the last log lines with the private folder and control characters removed."""
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 4096))
        text = stream.read(4096).decode('utf-8', 'replace').replace(str(root), '<workspace>')
    return ''.join(letter if letter.isprintable() or letter == '\n' else '?' for letter in text)[-1000:]


def _run(executable, root, limits):
    """Run the fixed worker once; stop it on time, resident memory or log size."""
    memory = limits['memory_bytes']
    _need(memory >= MINIMUM_MEMORY, 'BLENDER_BUDGET', 'The memory budget is too small to start Blender.',
          expected=MINIMUM_MEMORY, observed=memory)
    environment = {key: os.environ[key] for key in ('PATH', 'LANG', 'LC_ALL') if key in os.environ}
    environment.update(HOME=str(root), TMPDIR=str(root), BLENDER_USER_RESOURCES=str(root),
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    # Blender reserves far more address space than it uses, so the address limit only stops
    # runaway requests; the resident budget is enforced below while the process runs.
    command = [str(PRLIMIT), f'--as={memory * 8}', f'--cpu={limits["timeout_seconds"] * 2}',
               f'--fsize={limits["source_bytes"]}', '--nofile=256:256', '--core=0', '--', executable,
               '--background', '--factory-startup', '--disable-autoexec', '--offline-mode', '--threads', '2',
               '--python-exit-code', '1', '--python', str(WORKER)]
    log, started, peak = root / 'worker.log', time.monotonic(), 0
    with log.open('xb') as output:
        process = subprocess.Popen(command, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                peak = max(peak, _peak_memory(process.pid))
                require(peak <= memory, 'RIG_LIMIT_MEMORY', 'Blender exceeded the memory budget.', stage='interop',
                        expected=memory, observed=peak)
                _need(time.monotonic() - started < limits['timeout_seconds'], 'BLENDER_TIMEOUT',
                      'Blender exceeded the time budget.', expected=limits['timeout_seconds'], retryable=True)
                _need(log.stat().st_size <= MAX_LOG_BYTES, 'BLENDER_LOG', 'Blender wrote too much log output.')
                time.sleep(.02)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    _need(process.returncode == 0, 'FBX_IMPORT', 'Blender could not import this FBX file.',
          observed=dict(exit_code=process.returncode, log=_failure(log, root)),
          correction='Open the file in its original application, check it and export binary FBX again.')
    return dict(seconds=round(time.monotonic() - started, 3), peak_memory_bytes=peak or None)


def _report(root):
    path = root / 'report.json'
    _need(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_REPORT_BYTES,
          'WORKER_REPORT', 'Blender finished without a usable report.')
    try:
        report = decode_json(path.read_bytes())
        if report['ok'] is not True:
            error = report['error']
            raise RigError(error['code'], error['message'], stage='interop', expected=error['expected'],
                           observed=error['observed'], correction=error['correction'])
        counts = [*report['source'].values(), *report['losses'].values(),
                  *(report[name] for name in ('meshes', 'triangles', 'bones', 'skins', 'morphs'))]
        texts = [*report['clips'], *report['embedded_images'], report['blender'], report['build']]
        valid = (all(type(value) is int and 0 <= value < 2 ** 31 for value in counts)
                 and all(isinstance(value, str) for value in texts) and type(report['fps']) in (int, float))
    except (KeyError, TypeError, AttributeError):
        valid = False
    _need(valid, 'WORKER_REPORT', 'Blender finished without a usable report.')
    return report


def _features(report, document, model):
    """Turn measured source and result counts into preserved, approximated and unsupported entries."""
    source, losses = dict(report['source']), dict(report['losses'])
    entries = []

    def add(feature, disposition, count, reason=None):
        if count > 0:
            entry = dict(feature=feature, disposition=disposition, count=count)
            entries.append(entry if reason is None else dict(entry, reason=reason))

    def compare(feature, total, *kept):
        count = min((total, *kept))
        if feature in APPROXIMATED:
            add(feature, 'approximated', count, APPROXIMATED[feature])
        else:
            add(feature, 'preserved', count)
        add(feature, 'unsupported', total - count, UNSUPPORTED.get(feature))

    nodes = document.get('nodes', [])
    joints = {joint for skin in document.get('skins', []) for joint in skin['joints']}
    exported_meshes = document.get('meshes', [])
    compare('mesh', source.pop('mesh', 0), report['meshes'])
    compare('mesh.triangle', report['triangles'], sum(len(mesh.triangles) for mesh in model.geometry.meshes))
    compare('scene.node', source.pop('scene.node', 0))
    compare('skeleton.bone', source.pop('skeleton.bone', 0), report['bones'],
            len(joints) if joints else sum('mesh' not in node for node in nodes))
    compare('skin', source.pop('skin', 0), report['skins'], sum('skin' in node for node in nodes))
    compare('morph', source.pop('morph', 0), report['morphs'],
            sum(len(mesh['primitives'][0].get('targets', [])) for mesh in exported_meshes))
    compare('animation.clip', source.pop('animation.clip', 0), len(report['clips']),
            len(document.get('animations', [])))
    compare('material', source.pop('material', 0),
            len({part['material'] for mesh in exported_meshes for part in mesh['primitives'] if 'material' in part}))

    exported = [hashlib.sha256(image.data).hexdigest() for image in model.geometry.images]
    embedded = report['embedded_images']
    exact = [digest for digest in embedded if digest in exported]
    changed = min(len(embedded) - len(exact), sum(digest not in embedded for digest in exported))
    add('texture.embedded', 'preserved', len(exact))
    add('texture.embedded', 'approximated', changed, APPROXIMATED['texture.embedded'])
    add('texture.embedded', 'unsupported', len(embedded) - len(exact) - changed, UNSUPPORTED['texture.embedded'])

    for name, count in sorted({**source, **losses}.items()):
        if name in APPROXIMATED:
            add(name, 'approximated', count, APPROXIMATED[name])
        else:
            add(name, 'unsupported', count, UNSUPPORTED.get(name, 'Not read by the FBX importer.'))
    return entries


def import_fbx(path, destination, *, limits=None, blender=None) -> FbxImport:
    """Import ``path`` into the new directory ``destination`` and return the loaded model.

    Nothing is published unless Blender succeeds and ``load_character_model`` accepts the GLB.
    """
    from atomic_publish import _rename_no_replace
    from rig_source_snapshot import import_limits

    limits = import_limits(limits)
    destination = Path(destination).absolute()
    _need(not os.path.lexists(destination), 'DESTINATION', 'The destination already exists.', asset=destination.name,
          correction='Choose a new directory; nothing is ever replaced.')
    _need(destination.parent.is_dir(), 'DESTINATION', 'The destination parent directory does not exist.')
    with tempfile.TemporaryDirectory(prefix='hatch-fbx-') as private:
        root = Path(private).resolve()
        source, size, version = _capture(path, root / 'source.fbx', limits)
        executable = _blender(blender)
        from rig_gltf import read_gltf
        from rig_import import load_character_model

        atomic_json(root / 'limits.json', limits)
        process = _run(executable, root, limits)
        report = _report(root)
        output = root / 'model.glb'
        _need(output.is_file() and not output.is_symlink(), 'WORKER_REPORT', 'Blender finished without a GLB.')
        model = load_character_model(output, limits=limits)
        document = read_gltf(output, limits)
        _need(sha256(root / 'source.fbx') == source['sha256'], 'SOURCE_CHANGED',
              'The private source copy changed during import.')
        loss = dict(schema_version=1, kind='interop-loss-report', id=slug(Path(path).stem) + '-fbx-loss',
                    version='1.0.0', direction='import', format='fbx', source=source,
                    target=dict(path='model.glb', sha256=document.source_sha256),
                    features=_features(report, document.json, model))
        atomic_json(root / 'loss-report.json', loss)
        stage = Path(tempfile.mkdtemp(prefix='.' + destination.name[:64] + '-', dir=destination.parent))
        try:
            stage.chmod(0o755)
            for name in ('source.fbx', 'model.glb', 'loss-report.json'):
                shutil.copyfile(root / name, stage / name)
            _rename_no_replace(stage, destination)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
    result = dict(ok=True, schema_version=1, original_filename=Path(path).name, source_bytes=size,
                  fbx_version=version, blender=dict(version=report['blender'], build=report['build'], **process),
                  clips=report['clips'], frames_per_second=report['fps'], loss_report=loss)
    model.source_files = [destination / 'model.glb']
    return FbxImport(model, loss, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path, help='Binary FBX 7.1 or later.')
    parser.add_argument('--destination', type=Path, required=True, help='New directory; never replaced.')
    parser.add_argument('--blender', help='Blender 4.5 program file (default: HATCH_BLENDER, then PATH).')
    parser.add_argument('--timeout', type=int, help='Seconds before Blender is stopped (default: 300).')
    args = parser.parse_args(argv)
    try:
        limits = None if args.timeout is None else dict(timeout_seconds=args.timeout)
        result = import_fbx(args.source, args.destination, limits=limits, blender=args.blender).result
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        report = exc.report if isinstance(exc, RigError) else dict(code='INTEROP_IO', message=str(exc))
        print(json.dumps(dict(ok=False, error=report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
