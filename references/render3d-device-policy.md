# Render3D offline device policy

`scripts/render3d_device_policy.py` adapts validated `RenderSettings` and a
caller supplied snapshot of backend records to the existing offline worker
router. It does not enumerate hardware, initialize Blender devices, render a
probe, reserve a worker, or treat discovery as readiness.

## Selection interface

Call `select_backend(settings, backend_records, *, width, height, samples,
has_transmission_or_gi)`. `settings` is validated with the Render3D
`RenderSettings` contract. Each supplied record has `id`, `engine`, `device`
(`cpu` or `gpu`), `device_id` (an ID or `None`), nonnegative integer `load`,
boolean `available`, `readiness`, and `discovery`. Readiness is `ready`,
`initialization-failed`, or `not-run`; discovery describes enumeration only.
Malformed records and duplicate backend IDs are rejected.

The result exposes `.backend`, `.reason`, and `.fallback`. `.backend` is the
exact selected input record, including its identity fields; it is `None` on
refusal. Reasons explain fallback or refusal so a caller can preserve the
original failure alongside any later attempt. This is local policy resolution,
not an allocation or an observed execution identity.

## Policy behavior

- `cpu` admits only ready, available CPU records.
- `gpu-required` admits only ready, available GPU records. It never falls back
  to CPU; absence, unavailability, engine mismatch, or failed initialization
  returns a refusal reason.
- `gpu-preferred` selects an eligible GPU ahead of CPU even when a CPU has a
  lower queued load. CPU is eligible only when `allow_cpu_fallback` is true.
  Any CPU choice is marked as fallback with a reason.
- An explicit `device` pins the requested device ID. A different GPU ID is not
  substituted, and a pinned GPU does not silently fall back to CPU. An absent
  or unavailable pinned device is reported as missing/unavailable; a matching
  record whose initialization failed is reported as an initialization
  failure.

All candidates must match the requested engine, be available, and have a
recorded `ready` state. `discovery='available'` alone never makes a candidate
eligible. Once policy and compatibility filters are applied, the adapter
delegates load ranking to `render3d_router.select_worker`; stable IDs provide
deterministic tie resolution. The router's work estimate and device
preferences are heuristics, not timing or performance measurements.

## Evidence boundary

The selector operates only on supplied local records. Unit fixtures can verify
policy filtering and deterministic selection, but do not show that an OS or
Blender found a physical device, that device initialization succeeds, or that
a small or full-scene render is ready. Those checks and physical-device tests
remain open for the Render3D hardware integration. A discovery result must not
be promoted to readiness without recorded initialization and render evidence.
This adapter does not implement GPU probing, device reservations, readiness
caching, or controlled render retries.
