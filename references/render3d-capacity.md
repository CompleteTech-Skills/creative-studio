# Offline Render3D capacity planning

`render3d_capacity` plans pending frame work against a caller supplied snapshot
of workers, resource capacities and current reservations. It is a dry run: it
returns proposed worker and frame chunk assignments plus a reason for every
range it cannot place. It does not start processes, probe hardware, create live
reservations, persist queue state or guarantee that capacity remains available
when a caller later executes the plan.

Requests use the existing Render3D request contract and its nonempty, half-open
frame ranges. Completed frames are removed before chunking, so a completed frame
inside a range creates a hole rather than being scheduled again. The planner
bounds each contiguous chunk by the configured chunk size. It considers higher
priority requests first, then uses stable request and worker identities to break
ties; output does not depend on the input list order.

A worker must be available and satisfy the request's device authorization.
Strict CPU or GPU requirements are honored using `render3d_router` worker
selection. The planner does not relax a strict override to fill spare capacity.
Admission also accounts for existing reservations and checks CPU, GPU, memory
and scratch storage budgets. Exact fits are admissible. When a request cannot
fit, the result identifies the limiting resource, unavailable or unauthorized
device, or remaining frame range that was deferred.

Each chunk's estimated work is width × height × samples × frame count, doubled
when transmission or GI is declared. It is a planning hint only and is kept
separate from measured runtime: the offline planner cannot report runtime for
a job it has not executed.

## Worked example

Assume a shared machine advertises four CPU worker slots and one GPU slot, with
32 GiB memory and 100 GiB scratch storage. The supplied current reservations
consume two CPU slots, no GPU slot, 8 GiB memory and 20 GiB scratch, leaving two
CPU slots, one GPU slot, 24 GiB memory and 80 GiB scratch for this plan. The
inventory includes available workers `cpu-a` and `gpu-a`; `cpu-b` is marked
unavailable.

Two requests are pending:

| Request | Priority | Frames | Completed | Device policy | Per chunk resources |
| --- | ---: | --- | --- | --- | --- |
| `shot-high` | 80 | `[1, 8)` | 2, 4 | GPU required | 1 GPU, 12 GiB memory, 30 GiB scratch |
| `shot-normal` | 40 | `[0, 5)` | none | CPU required | 1 CPU slot, 8 GiB memory, 20 GiB scratch |

With a maximum chunk size of two frames, the high priority request's pending
frames are 1, 3, 5, 6 and 7. Its completed holes and chunk bound split those
into `[1, 2)`, `[3, 4)`, `[5, 7)` and `[7, 8)`. The first GPU chunk can be
proposed against `gpu-a` within the remaining memory and scratch budgets.
Additional GPU chunks are
deferred because the first proposal consumes the single free GPU slot. The
normal request can use the two free CPU slots for `[0, 2)` and `[2, 4)`; its
remaining `[4, 5)` chunk is deferred because both slots are occupied by proposed
work. A chunk that exceeds the remaining memory or scratch budget is reported
deferred with that resource as the reason.

`cpu-b` is never selected because it is unavailable. No completed frame is
assigned, even when it lies between two pending ranges. If the GPU-required
request instead names a GPU worker that is unavailable, the planner reports
that device constraint and leaves the work pending; it does not route it to a
CPU worker. An individually oversized chunk is deferred with the specific
budget it exceeds, even when that request has the highest priority.

The returned plan is a capacity snapshot for review and subsequent orchestration.
A controller that executes it must still acquire its own live reservations,
revalidate availability and budgets, and record actual runtime separately.
