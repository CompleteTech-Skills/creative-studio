"""Bounded local FBX to GLB conversion through an isolated Blender process."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from rig_errors import RigError, open_payload, require

# Linux prlimit enforces these before Blender starts, including during import.
MAX_CONVERSION_MEMORY = 3 * 1024**3
MAX_CONVERSION_FILE = 128 * 1024**2


def _blender_executable(configured):
    candidate = configured or os.environ.get('HATCH_BLENDER') or 'blender'
    found = shutil.which(str(candidate))
    if found is None:
        raise RigError('INTEROP_BLENDER_MISSING', 'A Blender executable is required for FBX conversion.',
                       stage='interop-fbx', retryable=True)
    return found


def _destination(path, source):
    try:
        raw = Path(path)
        require('\0' not in str(raw), 'INTEROP_PATH', 'Output path contains a NUL byte.', stage='interop-fbx')
        require(raw.suffix.lower() == '.glb', 'INTEROP_PATH',
                'Output destination must use the .glb suffix.', stage='interop-fbx')
        parent = raw.parent.resolve(strict=True)
        target = parent / raw.name
        require(target != source.resolve(strict=True), 'INTEROP_PATH',
                'Input and output paths must be different.', stage='interop-fbx')
        require(not target.exists() and not target.is_symlink(), 'INTEROP_OUTPUT_EXISTS',
                'Output destination must be new.', stage='interop-fbx')
        require(target.name not in ('', '.', '..'), 'INTEROP_PATH', 'Output filename is unsafe.', stage='interop-fbx')
        return target
    except (OSError, RuntimeError) as exc:
        raise RigError('INTEROP_PATH', 'Output must be inside an existing writable directory.',
                       stage='interop-fbx', observed=type(exc).__name__) from None


def convert_fbx(input_path, output_path, *, blender=None,
                max_input_bytes=64 * 1024 * 1024, max_vertices=250_000,
                timeout=120, runner=subprocess.run):
    """Convert on Linux with prlimit; fail closed where limits cannot be enforced."""
    require(type(max_input_bytes) is int and max_input_bytes > 0 and
            type(max_vertices) is int and max_vertices > 0 and
            isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and 0 < timeout <= 300,
            'INTEROP_LIMIT', 'Conversion limits must be positive and timeout at most 300 seconds.',
            stage='interop-fbx')
    try:
        source = Path(input_path).absolute()
        require(source.suffix.lower() == '.fbx', 'INTEROP_INPUT',
                'Input must be an existing FBX file.', stage='interop-fbx')
        with open_payload(source.parent, source.name) as (stream, info):
            require(info.st_size <= max_input_bytes, 'INTEROP_INPUT_LIMIT',
                    'FBX input exceeds its byte limit.', stage='interop-fbx', expected=max_input_bytes,
                    observed=info.st_size)
            data = stream.read(max_input_bytes + 1)
            require(len(data) <= max_input_bytes, 'INTEROP_INPUT_LIMIT',
                    'FBX input exceeds its byte limit.', stage='interop-fbx', expected=max_input_bytes,
                    observed=len(data))
    except (OSError, ValueError) as exc:
        if isinstance(exc, RigError):
            raise
        raise RigError('INTEROP_INPUT', 'FBX input could not be read.', stage='interop-fbx',
                       observed=type(exc).__name__) from None
    limiter = '/usr/bin/prlimit'
    require(sys.platform.startswith('linux') and os.path.isfile(limiter) and os.access(limiter, os.X_OK),
            'INTEROP_LIMIT_UNAVAILABLE', 'Conversion requires Linux and executable /usr/bin/prlimit.',
            stage='interop-fbx')
    destination = _destination(output_path, source)
    executable = _blender_executable(blender)
    digest = hashlib.sha256(data).hexdigest()
    worker = Path(__file__).with_name('interop_fbx_worker.py')
    try:
        with tempfile.TemporaryDirectory(prefix='.interop-fbx-', dir=destination.parent) as temp:
            workspace = Path(temp)
            snapshot = workspace / 'snapshot.fbx'
            staged = workspace / 'converted.glb'
            report_path = workspace / 'worker-report.json'
            snapshot.write_bytes(data)
            command = [limiter, f'--as={MAX_CONVERSION_MEMORY}', f'--fsize={MAX_CONVERSION_FILE}',
                       '--', executable, '--background', '--factory-startup', '--disable-autoexec',
                       '--python-exit-code', '1', '--python', str(worker), '--', '--input', str(snapshot), '--output', str(staged),
                       '--report', str(report_path), '--max-vertices', str(max_vertices)]
            try:
                completed = runner(command, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
                                   cwd=str(workspace), env={**os.environ, 'PYTHONNOUSERSITE': '1'})
            except subprocess.TimeoutExpired as exc:
                raise RigError('INTEROP_TIMEOUT', 'Blender exceeded the conversion time limit.',
                               stage='interop-fbx', retryable=True) from exc
            except OSError as exc:
                raise RigError('INTEROP_BLENDER_MISSING', 'Blender could not be started.',
                               stage='interop-fbx', observed=type(exc).__name__) from None
            require(completed.returncode == 0 and staged.is_file() and staged.stat().st_size <= MAX_CONVERSION_FILE, 'INTEROP_CONVERSION',
                    'Blender did not produce a GLB.', stage='interop-fbx',
                    observed={'returncode': completed.returncode})
            try:
                worker_report = json.loads(report_path.read_text(encoding='utf-8'))
            except (OSError, ValueError, RecursionError):
                worker_report = {}
            reported_vertices = worker_report.get('vertex_count') if isinstance(worker_report, dict) else None
            require(type(reported_vertices) is int and 0 < reported_vertices <= max_vertices,
                    'INTEROP_VERTEX_LIMIT', 'Worker-reported vertex count is missing or exceeds its limit.',
                    stage='interop-fbx', expected=max_vertices, observed=reported_vertices)
            try:
                from rig_import import load_character_model
                imported = load_character_model(staged)
            except Exception as exc:
                raise RigError('INTEROP_INVALID_GLB', 'Converted GLB failed rig importer validation.',
                               stage='interop-fbx', observed=type(exc).__name__) from None
            vertex_count = imported.geometry.vertex_count
            require(type(vertex_count) is int and 0 < vertex_count <= max_vertices,
                    'INTEROP_VERTEX_LIMIT', 'Validated GLB vertex count exceeds its limit.',
                    stage='interop-fbx', expected=max_vertices, observed=vertex_count)
            try:
                os.link(staged, destination)
            except FileExistsError:
                raise RigError('INTEROP_OUTPUT_EXISTS', 'Output destination must remain new until publication.',
                               stage='interop-fbx') from None
            except OSError as exc:
                raise RigError('INTEROP_PUBLISH', 'Validated GLB could not be published safely.',
                               stage='interop-fbx', observed=type(exc).__name__) from None
    except RigError:
        raise
    observed = worker_report.get('observed', {}) if isinstance(worker_report, dict) else {}
    unverified = worker_report.get('unverified', []) if isinstance(worker_report, dict) else []
    if not isinstance(unverified, list) or not all(isinstance(item, str) for item in unverified):
        unverified = []
    return {'source_bytes': len(data), 'source_sha256': digest, 'source_snapshot': data,
            'vertex_count': vertex_count,
            'loss_report': {'observed': observed, 'unsupported': ['FBX feature fidelity is not guaranteed'],
                            'unverified': sorted(set(unverified + ['animation fidelity', 'material fidelity'])),
                            'validated_output': 'rig_import.load_character_model'}}
