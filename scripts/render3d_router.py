"""Offline worker selection; no worker discovery or renderer execution.

The cost is a relative work proxy, not a time prediction. Device choices are
heuristics and are unmeasured for the supplied job: scene sharing, hardware,
setup costs and renderer details are not part of this interface.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Worker:
    """Caller-supplied stable identity, device class, availability and queued load."""

    id: str
    device: str
    load: int = 0
    available: bool = True

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError('worker id must be a nonempty string')
        if self.device not in ('cpu', 'gpu'):
            raise ValueError('worker device must be cpu or gpu')
        if type(self.load) is not int or self.load < 0:
            raise ValueError('worker load must be a nonnegative integer')
        if type(self.available) is not bool:
            raise ValueError('worker availability must be boolean')


@dataclass(frozen=True)
class Selection:
    worker: Worker | None
    reason: str


def estimate_ray_work(width, height, samples, has_transmission_or_gi):
    """Return pixel-samples, weighted twice for transmission/GI as a heuristic."""
    for name, value in (('width', width), ('height', height), ('samples', samples)):
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if type(has_transmission_or_gi) is not bool:
        raise ValueError('has_transmission_or_gi must be boolean')
    return width * height * samples * (2 if has_transmission_or_gi else 1)


def select_worker(workers, width, height, samples, has_transmission_or_gi, *,
                  preferred_device='cpu', allow_cross_device=False,
                  force_cpu=False, gpu_required=False):
    """Select an available worker, or return a reason to change inventory/policy.

    ``preferred_device`` is the caller's authorized device class; a different
    class is allowed only with ``allow_cross_device``. Overrides are strict.
    Among eligible workers, lower queued load wins, followed by the heuristic
    device preference and stable worker ID. The list is a snapshot; callers
    must handle concurrent allocation and validate backend identity separately.
    """
    estimate_ray_work(width, height, samples, has_transmission_or_gi)
    if preferred_device not in ('cpu', 'gpu'):
        raise ValueError('preferred_device must be cpu or gpu')
    for name, value in (('allow_cross_device', allow_cross_device),
                        ('force_cpu', force_cpu), ('gpu_required', gpu_required)):
        if type(value) is not bool:
            raise ValueError(f'{name} must be boolean')
    if force_cpu and (gpu_required or preferred_device == 'gpu'):
        raise ValueError('force_cpu conflicts with GPU requirements or preference')
    workers = list(workers)
    if any(not isinstance(worker, Worker) for worker in workers):
        raise ValueError('workers must contain Worker objects')
    if len({worker.id for worker in workers}) != len(workers):
        raise ValueError('worker IDs must be unique')

    strict = 'cpu' if force_cpu else 'gpu' if gpu_required else None
    allowed = {'cpu', 'gpu'} if allow_cross_device else {preferred_device}
    if strict:
        allowed &= {strict}
        if not allowed:
            return Selection(None, f'{strict.upper()} requirement conflicts with authorized {preferred_device.upper()} device; explicitly permit cross-device routing.')
    candidates = [worker for worker in workers if worker.available and worker.device in allowed]
    if not candidates:
        if strict:
            return Selection(None, f'No available {strict.upper()} worker; add or free one for the strict device request.')
        if allow_cross_device:
            return Selection(None, 'No available authorized CPU or GPU worker. Add or free one.')
        return Selection(None, f'No available authorized {preferred_device.upper()} worker; add or free one, or explicitly permit cross-device routing.')

    heavy = has_transmission_or_gi and (max(width, height) >= 1024 or samples >= 64)
    target = strict or ('gpu' if heavy else 'cpu')
    selected = min(candidates, key=lambda worker: (worker.load, worker.device != target, worker.id))
    return Selection(selected, 'Selected by available load, heuristic device preference and stable identity; performance is unmeasured for this job.')
