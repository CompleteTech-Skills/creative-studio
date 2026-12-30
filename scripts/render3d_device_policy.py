"""Resolve validated Render3D settings against caller-supplied ready workers.

This adapter performs no discovery or hardware probe. ``readiness='ready'`` is
recorded input from an owner-controlled initialization/readiness check; an
available discovery record alone is never evidence that rendering is ready.
Selection is an offline snapshot and does not reserve a worker.
"""
from dataclasses import dataclass

from render3d_contracts import Render3DError, validate
from render3d_router import Worker, select_worker


@dataclass(frozen=True)
class BackendSelection:
    backend: dict | None
    reason: str
    fallback: bool = False


_READINESS = {'ready', 'initialization-failed', 'not-run'}
_DISCOVERY = {'available', 'unavailable', 'untested'}


def _validate_records(records):
    try:
        records = list(records)
    except TypeError as exc:
        raise ValueError('backend_records must be an iterable of backend records') from exc
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('backend records must be objects')
        required = {'id', 'engine', 'device', 'device_id', 'load', 'available',
                    'readiness', 'discovery'}
        if set(record) != required:
            raise ValueError('backend record fields do not match the local policy contract')
        identity = record['id']
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError('backend id must be a nonempty string')
        if identity in seen:
            raise ValueError(f'duplicate backend identity: {identity}')
        seen.add(identity)
        if record['engine'] not in ('cycles', 'eevee'):
            raise ValueError('backend engine must be cycles or eevee')
        if record['device'] not in ('cpu', 'gpu'):
            raise ValueError('backend device class must be cpu or gpu')
        device_id = record['device_id']
        if device_id is not None and (not isinstance(device_id, str) or not device_id.strip()):
            raise ValueError('backend device_id must be null or a nonempty string')
        if type(record['load']) is not int or record['load'] < 0:
            raise ValueError('backend load must be a nonnegative integer')
        if type(record['available']) is not bool:
            raise ValueError('backend availability must be boolean')
        if record['readiness'] not in _READINESS:
            raise ValueError('backend readiness must be ready, initialization-failed, or not-run')
        if record['discovery'] not in _DISCOVERY:
            raise ValueError('backend discovery must be available, unavailable, or untested')
    return records


def _refusal(records, settings, eligible, *, engine_mismatch=False):
    pinned = settings['device']
    if pinned not in (None, 'cpu'):
        matches = [r for r in records if r['device_id'] == pinned]
        if not matches:
            return f'Requested device {pinned} is missing from the supplied backend records.'
        if any(r['readiness'] == 'initialization-failed' for r in matches):
            return f'Requested device {pinned} was discovered but initialization failed; it is not ready.'
        if any(not r['available'] for r in matches):
            return f'Requested device {pinned} is missing or unavailable.'
    if engine_mismatch:
        return f'No supplied ready backend supports requested engine {settings["engine"]}.'
    if any(r['readiness'] == 'initialization-failed' for r in records):
        return 'No eligible backend is ready; a recorded device initialization failed.'
    if any(r['readiness'] == 'not-run' for r in records):
        return 'No eligible backend has a recorded ready state; discovery alone is insufficient.'
    if settings['device_policy'] == 'gpu-required':
        return 'No available ready GPU backend satisfies the required GPU policy.'
    if settings['device_policy'] == 'cpu':
        return 'No available ready CPU backend satisfies the CPU policy.'
    if not settings['allow_cpu_fallback']:
        return 'No available ready GPU backend; CPU fallback is not authorized.'
    return 'No available ready backend satisfies the requested device policy.'


def select_backend(settings, backend_records, *, width, height, samples,
                   has_transmission_or_gi):
    """Select an exact supplied backend record using validated request settings.

    Only ready, available records for the requested engine and device are
    passed to the existing router. GPU-preferred selection ranks ready GPUs
    first, irrespective of CPU queue load; authorized CPU fallback is used
    only when no eligible GPU exists and no GPU device was explicitly pinned.
    """
    validate(settings, 'RenderSettings')
    records = _validate_records(backend_records)
    policy, engine, pinned = (settings['device_policy'], settings['engine'],
                              settings['device'])
    if policy == 'gpu-preferred' and pinned == 'cpu' and not settings['allow_cpu_fallback']:
        return BackendSelection(None, 'CPU device selection requires explicit GPU-preferred CPU fallback authorization.')
    if pinned == 'cpu':
        target = 'cpu'
    elif policy == 'cpu':
        target = 'cpu'
    else:
        target = 'gpu'

    engine_records = [r for r in records if r['engine'] == engine]
    pinned_records = ([r for r in engine_records if r['device_id'] == pinned]
                      if pinned not in (None, 'cpu') else engine_records)
    eligible = [r for r in pinned_records if r['available'] and r['readiness'] == 'ready'
                and r['device'] == target]

    fallback = policy == 'gpu-preferred' and target == 'cpu'
    if not eligible and policy == 'gpu-preferred' and settings['allow_cpu_fallback'] and pinned is None:
        eligible = [r for r in engine_records if r['available'] and r['readiness'] == 'ready'
                    and r['device'] == 'cpu']
        fallback = bool(eligible)

    if not eligible:
        return BackendSelection(None, _refusal(records, settings, eligible,
                                                engine_mismatch=not engine_records))

    routing_device = 'cpu' if fallback else target
    workers = [Worker(r['id'], r['device'], r['load'], True) for r in eligible]
    selected = select_worker(workers, width, height, samples, has_transmission_or_gi,
                             preferred_device=routing_device, allow_cross_device=False,
                             force_cpu=(routing_device == 'cpu'),
                             gpu_required=(routing_device == 'gpu'))
    if selected.worker is None:
        return BackendSelection(None, selected.reason)
    backend = next(r for r in eligible if r['id'] == selected.worker.id)
    if fallback and pinned == 'cpu':
        prefix = 'CPU fallback selected by the explicit device setting and authorized fallback. '
    elif fallback:
        prefix = 'CPU fallback selected because no eligible GPU was available and fallback was authorized. '
    else:
        prefix = ''
    reason = prefix + selected.reason
    return BackendSelection(backend, reason, fallback)
