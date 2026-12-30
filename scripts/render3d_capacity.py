"""Offline, resource-bounded planning for pending Render3D frame ranges.

Consumes caller-supplied inventory and reservation snapshots; it does not
probe devices, execute renders, persist queue state, or predict runtime.
"""
from dataclasses import dataclass

from render3d_contracts import validate
from render3d_router import Worker, select_worker

_RESOURCES = ('cpu_cores', 'gpu_slots', 'memory_bytes', 'scratch_bytes')


@dataclass(frozen=True)
class WorkerCapacity:
    id: str
    device: str
    cpu_cores: int
    gpu_slots: int
    memory_bytes: int
    scratch_bytes: int
    available: bool = True

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError('worker id must be a nonempty string')
        if self.device not in ('cpu', 'gpu'):
            raise ValueError('worker device must be cpu or gpu')
        for name in _RESOURCES:
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if type(self.available) is not bool:
            raise ValueError('worker availability must be boolean')


@dataclass(frozen=True)
class CapacityReservation:
    worker_id: str
    cpu_cores: int = 0
    gpu_slots: int = 0
    memory_bytes: int = 0
    scratch_bytes: int = 0

    def __post_init__(self):
        if not isinstance(self.worker_id, str) or not self.worker_id.strip():
            raise ValueError('reservation worker_id must be a nonempty string')
        for name in _RESOURCES:
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'reservation {name} must be a nonnegative integer')


@dataclass(frozen=True)
class RenderWork:
    request: dict
    cpu_cores: int
    gpu_slots: int
    memory_bytes: int
    scratch_bytes: int
    completed_frames: tuple = ()
    preferred_device: str | None = None
    allow_cross_device: bool | None = None
    force_cpu: bool | None = None
    gpu_required: bool | None = None
    has_transmission_or_gi: bool = False

    def __post_init__(self):
        for name in _RESOURCES:
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if not isinstance(self.completed_frames, tuple):
            object.__setattr__(self, 'completed_frames', tuple(self.completed_frames))
        for name in ('allow_cross_device', 'force_cpu', 'gpu_required'):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be boolean or None')
        if type(self.has_transmission_or_gi) is not bool:
            raise ValueError('has_transmission_or_gi must be boolean')


def _routing(work):
    settings = work.request['settings']
    policy = settings['device_policy']
    preferred = (work.preferred_device if work.preferred_device is not None
                 else 'cpu' if policy == 'cpu' else 'gpu')
    allow_cross = (work.allow_cross_device if work.allow_cross_device is not None
                   else policy == 'gpu-preferred' and settings['allow_cpu_fallback'])
    return dict(preferred_device=preferred, allow_cross_device=allow_cross,
                force_cpu=policy == 'cpu' or work.force_cpu is True,
                gpu_required=policy == 'gpu-required' or work.gpu_required is True)


@dataclass(frozen=True)
class PlannedChunk:
    work_id: str
    worker_id: str
    start: int
    end: int
    estimated_work: int


@dataclass(frozen=True)
class DeferredWork:
    work_id: str
    frames: tuple
    reason: str


@dataclass(frozen=True)
class CapacityPlan:
    assignments: tuple
    deferred: tuple


def _pending(work):
    validate(work.request, 'RenderRequest')
    start, end = work.request['frame_range']['start'], work.request['frame_range']['end']
    done = work.completed_frames
    if any(type(frame) is not int or not start <= frame < end for frame in done) or len(set(done)) != len(done):
        raise ValueError('completed frames must be unique requested frame indices')
    completed = set(done)
    return [frame for frame in range(start, end) if frame not in completed]


def _runs(frames):
    runs = []
    for frame in frames:
        if not runs or frame != runs[-1][1]:
            runs.append([frame, frame + 1])
        else:
            runs[-1][1] += 1
    return [(start, end) for start, end in runs]


def _reason(work, workers, remaining):
    routing = _routing(work)
    required = 'cpu' if routing['force_cpu'] else 'gpu' if routing['gpu_required'] else None
    allowed = {'cpu', 'gpu'} if routing['allow_cross_device'] else {routing['preferred_device']}
    if required:
        allowed &= {required}
    candidates = [w for w in workers if w.available and w.device in allowed]
    if not candidates:
        return f'No available authorized {required or routing["preferred_device"]} worker for this device request.'
    deficits = sorted({name for worker in candidates for name in _RESOURCES
                       if remaining[worker.id][name] < getattr(work, name)})
    if deficits:
        return 'Insufficient remaining ' + ', '.join(deficits) + ' capacity on authorized workers.'
    return 'Authorized workers have insufficient remaining CPU, GPU, memory, or scratch capacity.'


def plan_capacity(workers, jobs, reservations=(), max_chunk_frames=16):
    """Create stable, bounded assignments and concrete deferred frame reasons."""
    workers, jobs, reservations = tuple(workers), tuple(jobs), tuple(reservations)
    if any(not isinstance(w, WorkerCapacity) for w in workers):
        raise ValueError('workers must contain WorkerCapacity objects')
    if len({w.id for w in workers}) != len(workers):
        raise ValueError('worker IDs must be unique')
    if any(not isinstance(j, RenderWork) for j in jobs):
        raise ValueError('jobs must contain RenderWork objects')
    if any(not isinstance(r, CapacityReservation) for r in reservations):
        raise ValueError('reservations must contain CapacityReservation objects')
    if type(max_chunk_frames) is not int or max_chunk_frames < 1:
        raise ValueError('max_chunk_frames must be a positive integer')
    ids = []
    for job in jobs:
        validate(job.request, 'RenderRequest')
        ids.append(job.request['id'])
        routing = _routing(job)
        if routing['preferred_device'] not in ('cpu', 'gpu'):
            raise ValueError('preferred_device must be cpu or gpu')
        if routing['force_cpu'] and (routing['gpu_required'] or routing['preferred_device'] == 'gpu'):
            raise ValueError('force_cpu conflicts with GPU requirements or preference')
        request_resources = job.request['settings']['resources']
        if (job.memory_bytes > request_resources['memory_bytes']
                or job.scratch_bytes > request_resources['storage_bytes']):
            raise ValueError('work resource request exceeds its validated Render3D request budget')
    if len(set(ids)) != len(ids):
        raise ValueError('request IDs must be unique')

    by_id = {w.id: w for w in workers}
    remaining = {w.id: {name: getattr(w, name) for name in _RESOURCES} for w in workers}
    for reservation in reservations:
        if reservation.worker_id not in by_id:
            raise ValueError('reservation references an unknown worker')
        for name in _RESOURCES:
            remaining[reservation.worker_id][name] -= getattr(reservation, name)
            if remaining[reservation.worker_id][name] < 0:
                raise ValueError('current reservations exceed worker capacity')

    ordered = sorted(jobs, key=lambda j: (-j.request['priority'], j.request['id']))
    assignments, deferred = [], []
    for job in ordered:
        request = job.request
        settings = request['settings']
        width, height = settings['resolution']
        samples = settings['samples']
        unassigned = []
        for start, end in _runs(_pending(job)):
            cursor = start
            while cursor < end:
                next_end = min(cursor + max_chunk_frames, end)
                eligible = [w for w in workers if w.available and all(
                    remaining[w.id][name] >= getattr(job, name) for name in _RESOURCES)]
                routed = [Worker(w.id, w.device) for w in eligible]
                chosen = select_worker(routed, width, height, samples, job.has_transmission_or_gi,
                                       **_routing(job))
                if chosen.worker is None:
                    unassigned.extend(range(cursor, end))
                    break
                worker_id = chosen.worker.id
                for name in _RESOURCES:
                    remaining[worker_id][name] -= getattr(job, name)
                estimate = (width * height * samples * (2 if job.has_transmission_or_gi else 1)
                            * (next_end - cursor))
                assignments.append(PlannedChunk(request['id'], worker_id, cursor, next_end, estimate))
                cursor = next_end
        if unassigned:
            deferred.append(DeferredWork(request['id'], tuple(unassigned), _reason(job, workers, remaining)))
    return CapacityPlan(tuple(assignments), tuple(deferred))
