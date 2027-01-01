"""Bounded, frame-rate contact diagnostics for validated rig clips."""
from __future__ import annotations

import math
import numpy as np
from rig_animation import contact_is_active, evaluate_animation, validate_animation
from rig_errors import RigError, object_hash, require
from rig_math import decompose, qangle
from rig_skeleton import evaluate_fk


def trace_contact_metrics(rig, clip, fps, *, max_frames=10000) -> dict:
    """Trace solved IK endpoints at frame-rate samples and contact boundaries."""
    require(isinstance(fps, (int, float)) and not isinstance(fps, bool)
            and math.isfinite(fps) and fps > 0,
            'RIG_CONTACT_TRACE_RATE', 'Trace frame rate must be finite and positive.')
    require(type(max_frames) is int and max_frames > 0,
            'RIG_CONTACT_TRACE_LIMIT', 'Trace frame limit must be a positive integer.')
    validate_animation(rig, clip)
    duration = float(clip['duration'])
    step = 1.0 / float(fps)
    if not clip['contacts']:
        return dict(schema_version=1, kind='hatch-3d-rig-contact-trace',
                    clip_id=clip['id'], clip_version=clip['version'],
                    clip_content_sha256=object_hash(clip), fps=float(fps),
                    evaluation_count=0, samples=0, contacts=[], unsampled_intervals=[])
    grid_count = int(math.floor(duration * float(fps) + 1e-12)) + 1
    require(grid_count <= max_frames, 'RIG_CONTACT_TRACE_LIMIT',
            'Requested frame grid exceeds the trace work limit.')
    times = {min(duration, frame / float(fps)) for frame in range(grid_count)}
    for contact in clip['contacts']:
        times.add(float(contact['start']))
        times.add(float(contact['end']))
    ordered_times = sorted(times)
    require(len(ordered_times) <= max_frames, 'RIG_CONTACT_TRACE_LIMIT',
            'Frame grid and contact boundaries exceed the trace work limit.')

    chains = {chain['id']: chain for chain in rig.manifest['controllers']['ik']}
    contacts = clip['contacts']
    ends = [chains[c['chain']]['bones'][-1] for c in contacts]
    goals = [c.get('orientation', chains[c['chain']].get('orientation')) for c in contacts]
    points = [[] for _ in contacts]
    errors = [[] for _ in contacts]
    drifts = [[] for _ in contacts]
    angles = [[] for _ in contacts]
    convergence = [[] for _ in contacts]
    first = [None for _ in contacts]

    for time in ordered_times:
        evaluated = evaluate_animation(rig, clip, time, _validated=True)
        world = evaluate_fk(rig.skeleton, evaluated['pose'])
        receipts = {(r['id'], r['chain']): r for r in evaluated['contacts']}
        for index, contact in enumerate(contacts):
            if not contact_is_active(contact, evaluated['time'], duration):
                continue
            receipt = receipts.get((contact['id'], contact['chain']))
            if receipt is None:
                raise RigError('RIG_CONTACT_TRACE_RECEIPT',
                               'An active contact has no final solver receipt.', asset=contact['id'])
            point = np.asarray(world[ends[index]][:3, 3], dtype=float)
            error = float(np.linalg.norm(point - np.asarray(receipt['target'], dtype=float)))
            if not math.isfinite(error):
                raise RigError('RIG_CONTACT_TRACE_VALUE', 'Contact endpoint error is not finite.', asset=contact['id'])
            if first[index] is None:
                first[index] = point.copy()
            points[index].append((time, time * float(fps)))
            errors[index].append(error)
            drifts[index].append(float(np.linalg.norm(point - first[index])))
            convergence[index].append(receipt.get('converged') is True)
            if goals[index] is not None:
                angle = float(qangle(decompose(world[ends[index]])['rotation'], goals[index]))
                if not math.isfinite(angle):
                    raise RigError('RIG_CONTACT_TRACE_VALUE', 'Contact orientation error is not finite.', asset=contact['id'])
                angles[index].append(angle)

    rows, unsampled = [], []
    for index, contact in enumerate(contacts):
        samples = points[index]
        if samples:
            worst = max(range(len(errors[index])), key=errors[index].__getitem__)
            worst_time, worst_frame = samples[worst]
            max_error, max_drift = errors[index][worst], max(drifts[index])
            max_angle = max(angles[index]) if angles[index] else None
            solver_converged = all(convergence[index])
            for (left, _), (right, _) in zip(samples, samples[1:]):
                if right-left > step + max(1e-12, step*1e-9):
                    unsampled.append(dict(id=contact['id'], start=left, end=right,
                                          duration=right-left))
            # A contact shorter than one frame interval can have its start
            # boundary evaluated while no interior frame can observe the slip.
            interval = float(contact['end']) - float(contact['start'])
            grid_inside = any(contact['start'] < t < contact['end']
                              and abs(t * float(fps) - round(t * float(fps))) < 1e-9
                              for t in ordered_times)
            if interval > 0 and interval <= step + max(1e-12, step*1e-9) and not grid_inside:
                unsampled.append(dict(id=contact['id'], start=float(contact['start']),
                                      end=float(contact['end']), duration=interval))
        else:
            worst_time = worst_frame = max_error = max_drift = max_angle = solver_converged = None
        rows.append(dict(id=contact['id'], samples=len(samples), worst_frame=worst_frame,
                         worst_time=worst_time, max_error_m=max_error, max_drift_m=max_drift,
                         max_orientation_error_rad=max_angle, converged=solver_converged))

    return dict(schema_version=1, kind='hatch-3d-rig-contact-trace',
                clip_id=clip['id'], clip_version=clip['version'],
                clip_content_sha256=object_hash(clip), fps=float(fps),
                evaluation_count=len(ordered_times), samples=sum(row['samples'] for row in rows), contacts=rows,
                unsampled_intervals=unsampled)
