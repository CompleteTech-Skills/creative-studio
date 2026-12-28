"""Source-bound DIRECT solved-state replay in the trusted Blender renderer.

Only integer cached poses are verified. Animation between samples is not a
solver result. This produces diagnostic evidence, never artistic approval.
"""
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
import math
import re
import tempfile
import time

import physics_backends as p
from physics_backend_evidence import EvidenceError, blender_identity


def _check_report(report, mode, replay, frame_count, *, worker_sha256, world_sha256):
    """Treat worker output as untrusted structured data, even on failure."""
    fail = lambda condition: p.require(condition, 'PHYSICS_REPLAY_FAILED',
                                       'Malformed or mismatched Blender replay report.')
    keys = {'ok', 'operation', 'backend', 'verified_frames', 'maximum_replay_error',
            'source_cache_sha256', 'states_sha256', 'previews', 'blend_sha256', 'scope', 'artistic_review',
            'worker_sha256', 'world_sha256', 'source_backend'}
    fail(type(report) is dict and set(report) == keys)
    fail(report['ok'] is True and report['operation'] == mode and
         report['source_cache_sha256'] == replay['cache_manifest_sha256'] and
         report['states_sha256'] == replay['states_sha256'] and
         report['worker_sha256'] == worker_sha256 and report['world_sha256'] == world_sha256 and
         report['source_backend'] == replay['source_backend'] and
         type(report['verified_frames']) is int and report['verified_frames'] == frame_count and
         type(report['maximum_replay_error']) in (int, float) and
         0 <= report['maximum_replay_error'] <= 1e-5 and math.isfinite(report['maximum_replay_error']) and
         type(report['blend_sha256']) is str and re.fullmatch('[0-9a-f]{64}', report['blend_sha256']) is not None and
         report['scope'] == 'DIRECT solved-state replay; Blender rendering only' and
         report['artistic_review'] == 'not-performed')
    try:
        blender_identity(report['backend'])
    except EvidenceError as exc:
        raise p.BackendError('PHYSICS_REPLAY_FAILED', 'Invalid native Blender replay identity: '+str(exc)) from exc
    previews = report['previews']
    fail(type(previews) is list)
    frames = sorted({0, frame_count//2, frame_count-1}) if mode == 'render-replay' else []
    fail(len(previews) == len(frames))
    image_keys = {'path', 'sha256', 'engine', 'device', 'width', 'height', 'samples',
                  'scope', 'visual_review', 'frame'}
    for image, frame in zip(previews, frames):
        fail(type(image) is dict and set(image) == image_keys)
        fail(type(image['frame']) is int and image['frame'] == frame and
             image['path'] == ('preview.png' if frame == 0 else 'preview-%04d.png' % frame) and
             type(image['sha256']) is str and re.fullmatch('[0-9a-f]{64}', image['sha256']) is not None and
             image['engine'] == 'Cycles' and image['device'] == 'CPU' and
             all(type(image[key]) is int for key in ('width', 'height', 'samples')) and
             (image['width'], image['height'], image['samples']) == (128, 128, 4) and
             image['scope'] == 'DIRECT solved-state replay; neutral diagnostic only' and
             image['visual_review'] == 'not-performed')


def _renderer_identity(native, discovered, previous=None):
    p.require(discovered['application_version'] == 'Blender '+native['application_version'] and
              all(discovered[key] == native[key] for key in ('solver_name', 'solver_version', 'precision', 'device')) and
              ((native['platform'] == 'linux' and discovered['platform'].startswith('Linux-')) or
               (native['platform'] == 'darwin' and discovered['platform'].startswith(('macOS-', 'Darwin-')))) and
              (previous is None or native == previous),
              'PHYSICS_REPLAY_FAILED', 'Native renderer identities contradict discovery or independent reopen.')


def _png(payload):
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(BytesIO(payload)) as image:
            p.require(image.format == 'PNG' and image.size == (128, 128) and image.mode == 'RGBA',
                      'PHYSICS_REPLAY_FAILED', 'Replay preview is not a native 128px RGBA PNG.')
            image.verify()
        with Image.open(BytesIO(payload)) as image:
            image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError,
            SyntaxError, IndexError) as exc:  # Cut-short iCCP chunk.
        raise p.BackendError('PHYSICS_REPLAY_FAILED', 'Replay PNG cannot be decoded: '+str(exc)) from exc


def _unchanged(root, bindings):
    with p._Reader(root) as reader:
        for name, expected in bindings.items():
            p.require(p.digest(reader.read(name)) == expected, 'PHYSICS_INPUT_CHANGED',
                      'Private replay input/output changed: '+name)


def render_direct_cache(cache, destination, executable=None):
    started = time.monotonic()
    requested = Path(destination).absolute()
    destination = p._new_destination(requested)
    initial = p.verify_cache(cache)
    with ExitStack() as workspaces:
        temporary = workspaces.enter_context(tempfile.TemporaryDirectory(prefix='hatch-physics-prepared-'))
        runtime = workspaces.enter_context(tempfile.TemporaryDirectory(prefix='hatch-physics-runtime-'))
        root = Path(temporary)
        source = root/'source-cache'
        source.mkdir(mode=0o700)
        with p._Reader(cache) as reader:
            manifest_bytes = reader.read('cache.json', p.MAX_DOCUMENT_BYTES)
            manifest = p.parse(manifest_bytes)
            validator, error_type = p._contracts()
            try:
                validator(manifest, 'PhysicsCache')
            except (error_type, KeyError, TypeError, ValueError) as exc:
                raise p.BackendError('PHYSICS_CACHE_CORRUPT', 'Invalid replay source manifest.') from exc
            p.require(len(manifest['files']) <= p.MAX_FILES and
                      len(manifest_bytes)+sum(item['bytes'] for item in manifest['files']) <= p.MAX_CACHE_BYTES,
                      'PHYSICS_RESOURCE_LIMIT', 'Replay snapshot exceeds source limits.')
            p._paths(item['path'] for item in manifest['files'])
            p.require('cache.json' not in {item['path'] for item in manifest['files']} and
                      reader.names() == {item['path'] for item in manifest['files']} | {'cache.json'},
                      'PHYSICS_CACHE_CORRUPT', 'Source inventory changed during replay snapshot.')
            p.require(manifest['backend']['id'] == 'pybullet', 'PHYSICS_REPLAY_SOURCE',
                      'Replay requires an explicitly selected DIRECT cache.')
            p._write(source/'cache.json', manifest_bytes)
            for item in manifest['files']:
                payload = reader.read(item['path'], int(item['bytes']))
                p.require(len(payload) == item['bytes'] and p.digest(payload) == item['sha256'],
                          'PHYSICS_CACHE_CORRUPT', 'Source changed during replay snapshot.')
                p._write(source/item['path'], payload)
        verified = p.verify_cache(source, expected_world_sha256=initial['world_sha256'])
        world = p.parse((source/'world.json').read_bytes())
        receipt = p.parse((source/'verification.json').read_bytes())
        _, meshes, _, _ = p._source_admission(source/'inputs', world, receipt['project_manifest'])
        worker = p._worker_bytes('blender')
        p._write(root/'worker.py', worker)
        files = [{'path': 'cache.json', 'bytes': len(manifest_bytes), 'sha256': p.digest(manifest_bytes)},
                 *[{**item, 'bytes': int(item['bytes'])} for item in manifest['files']]]
        replay = dict(cache_manifest_sha256=p.digest(manifest_bytes),
                      states_sha256=p.digest((source/'states.json').read_bytes()),
                      source_files=files, project_manifest=receipt['project_manifest'],
                      source_backend=manifest['backend'], meshes_sha256=p.digest(p.canonical(meshes)))
        job = dict(protocol=p.PROTOCOL, mode='render-replay', world=world,
                   world_sha256=p.digest(p.canonical(world)), meshes=meshes,
                   worker_sha256=p.digest(worker), fixture=manifest['fixture'], replay=replay)
        backend = p.BlenderBackend(executable)
        deadline = started+min(300., float(world['budgets']['timeout_seconds']))
        identity = backend._discover(deadline=deadline)
        reports = []
        frame_count = len(p.parse((source/'states.json').read_bytes())['samples'])
        bindings = {'worker.py': p.digest(worker)}
        sizes = {'worker.py': len(worker)}
        sizes.update({'source-cache/'+item['path']: item['bytes'] for item in files})
        bindings.update({'source-cache/'+item['path']: item['sha256'] for item in files})
        for mode in ('render-replay', 'reopen-replay'):
            bindings.pop('worker-report.json', None)
            sizes.pop('worker-report.json', None)
            job['mode'] = mode
            job_path = root/'worker-job.json'
            if job_path.exists(): job_path.unlink()
            job_bytes = p.canonical(job)
            p._write(job_path, job_bytes)
            bindings['worker-job.json'] = p.digest(job_bytes)
            sizes['worker-job.json'] = len(job_bytes)
            _unchanged(root, bindings)
            report_path = root/'worker-report.json'
            if report_path.exists(): report_path.unlink()
            p._run_process(backend._command(root), root, deadline=deadline,
                           memory_bytes=world['budgets']['memory_bytes'],
                           output_bytes=min(world['budgets']['temporary_bytes'], p.MAX_CACHE_BYTES), label=mode,
                           environment_root=Path(runtime))
            with p._Reader(root) as reader:
                for stream in ('stdout', 'stderr'):
                    name = mode+'-'+stream+'.log'
                    payload = reader.read(name, p.MAX_LOG_BYTES)
                    bindings[name] = p.digest(payload)
                    sizes[name] = len(payload)
            _unchanged(root, bindings)
            with p._Reader(root) as reader:
                report_bytes = reader.read('worker-report.json', p.MAX_DOCUMENT_BYTES)
                report = p.parse(report_bytes)
            _check_report(report, mode, replay, frame_count, worker_sha256=job['worker_sha256'],
                          world_sha256=job['world_sha256'])
            _renderer_identity(report['backend'], identity, reports[0]['backend'] if reports else None)
            with p._Reader(root) as reader:
                scene_bytes = reader.read('scene.blend')
                p.require(p.digest(scene_bytes) == report['blend_sha256'],
                          'PHYSICS_REPLAY_FAILED', 'Actual retained blend differs from report.')
            bindings['scene.blend'] = report['blend_sha256']
            sizes['scene.blend'] = len(scene_bytes)
            bindings['worker-report.json'] = p.digest(report_bytes)
            sizes['worker-report.json'] = len(report_bytes)
            snapshot = p.canonical(report)
            p._write(root/(mode+'-report.json'), snapshot)
            bindings[mode+'-report.json'] = p.digest(snapshot)
            sizes[mode+'-report.json'] = len(snapshot)
            reports.append(report)
            for image in report['previews']:
                bindings[image['path']] = image['sha256']
        with p._Reader(root) as reader:
            previews = reports[0].get('previews', [])
            expected_frames = sorted({0, len(p.parse((source/'states.json').read_bytes())['samples'])//2,
                                      len(p.parse((source/'states.json').read_bytes())['samples'])-1})
            p.require([image.get('frame') for image in previews] == expected_frames,
                      'PHYSICS_REPLAY_FAILED', 'Representative replay renders missing.')
            for image in previews:
                payload = reader.read(image['path'])
                p.require(p.digest(payload) == image['sha256'] and payload[:8] == b'\x89PNG\r\n\x1a\n' and
                          len(payload) > 24 and int.from_bytes(payload[16:20], 'big') == 128 and
                          int.from_bytes(payload[20:24], 'big') == 128,
                          'PHYSICS_REPLAY_FAILED', 'Actual neutral replay PNG differs.')
                _png(payload)
                sizes[image['path']] = len(payload)
        # Both the retained native scene and every source byte survive independent reopen.
        p.verify_cache(source)
        p.require(reports[0]['blend_sha256'] == reports[1]['blend_sha256'],
                  'PHYSICS_REPLAY_FAILED', 'Independent reopen modified the replay scene.')
        result = dict(kind='physics-direct-blender-replay', version=1, source=verified,
                      source_cache_sha256=replay['cache_manifest_sha256'], renderer=identity,
                      reports=reports, artistic_review='not-performed',
                      scope='DIRECT solved-state replay; Blender rendering only; integer cached frames verified',
                      interpolation_accuracy='not-established')
        result_bytes = p.canonical(result)
        p._write(root/'replay-report.json', result_bytes)
        bindings['replay-report.json'] = p.digest(result_bytes)
        sizes['replay-report.json'] = len(result_bytes)

        def build_files():
            # Take over only the exact bytes checked in the replay workspace.
            with p._Reader(root) as reader:
                p.require(reader.names() == set(bindings), 'PHYSICS_INPUT_CHANGED',
                          'Private replay inventory changed.')
                retained = {}
                inventory = []
                total = 0
                for name in sorted(bindings):
                    payload = reader.read(name)
                    p.require(len(payload) == sizes[name] and p.digest(payload) == bindings[name],
                              'PHYSICS_INPUT_CHANGED', 'Private replay input/output changed: '+name)
                    total += len(payload)
                    p.require(total <= min(p.MAX_CACHE_BYTES, world['budgets']['cache_bytes'], world['budgets']['temporary_bytes']) and
                              len(payload) <= world['budgets']['bake_file_bytes'],
                              'PHYSICS_RESOURCE_LIMIT', 'Replay retained output exceeds admitted budget.')
                    retained[name] = payload
                    inventory.append(dict(path=name, bytes=len(payload), sha256=p.digest(payload)))
            replay_manifest = p.canonical(dict(**result, files=inventory))
            p.require(total+len(replay_manifest) <= min(p.MAX_CACHE_BYTES, world['budgets']['cache_bytes'],
                                                       world['budgets']['temporary_bytes']) and
                      len(replay_manifest) <= world['budgets']['bake_file_bytes'],
                      'PHYSICS_RESOURCE_LIMIT', 'Replay inventory exceeds admitted retained budget.')
            retained['replay.json'] = replay_manifest
            # Only retained bytes are needed from here. Finish cleanup before commit.
            workspaces.close()
            p._remaining(deadline)
            return retained

        try:
            from physics_publication import DirectoryCleanupError, publish_checked_directory
        except ImportError as exc:
            raise p.BackendError('PHYSICS_DEPENDENCY', 'Install the reviewed shared exclusive publication primitive (#198).') from exc
        try:
            publication = publish_checked_directory(
                destination, build_files, before_commit=lambda: p._remaining(deadline))
        except p.BackendError:
            raise
        except DirectoryCleanupError as exc:
            publication = exc.receipt
            cleanup_diagnostic = str(exc.__cause__)
        except FileExistsError as exc:
            raise p.BackendError('PHYSICS_DESTINATION_EXISTS', 'A destination created during staging was preserved.', category='invalid-input') from exc
        except (OSError, ValueError) as exc:
            raise p.BackendError('PHYSICS_PUBLICATION_UNAVAILABLE', 'Exclusive output publication failed safely: '+str(exc), category='setup-error') from exc
        else:
            cleanup_diagnostic = None
        return dict(result, committed=True, requested_destination=str(requested),
                    destination=p._published_destination(requested, publication),
                    cleanup_diagnostic=cleanup_diagnostic)
