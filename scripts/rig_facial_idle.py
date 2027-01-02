"""Seeded procedural eye and blink overlay in native AnimationClip form.

Only explicitly configured eyes and the authored ``blink`` expression are used.
Weight tracks contain all morphs of a mesh, as required by the native format;
other morphs on those meshes are held at their authored defaults. Compose with
an appropriate morph mask if another layer owns those channels. Eye rotations
are rest-relative, so callers should not apply this overlay over an explicit
eye look-at target without resolving ownership first. Eye aim/copy-rotation
constraints and multiple rotation constraints on one eye are not supported,
because their repeated application during playback may change the baked pose.
"""
from __future__ import annotations

import math
import random

import numpy as np

from rig_animation import evaluate_track, validate_animation
from rig_constraints import apply_constraints, constraint_order
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_facial import apply_expressions, refresh_gaze_eyelids
from rig_math import axis_angle, qmul, quaternion
from rig_skeleton import neutral_pose, rotate_bone


def _blink_curves(rig, blink, blinks, key_times, gaze_channels):
    """Share samples across meshes and identify tracks with nonzero blinks."""
    if not blinks:
        return {}, set()
    require(not blink.get('bones'), 'RIG_FACIAL_IDLE_BLINK',
            'The blink expression must use morph controls only.')
    amounts = []
    for time in key_times:
        amount = 0.
        for start in blinks:
            elapsed = time - start
            if 0 <= elapsed <= .08:
                amount = max(amount, elapsed / .08)
            elif .08 < elapsed <= .22:
                amount = max(amount, (.22 - elapsed) / .14)
        amounts.append(min(1., max(0., amount)))
    # Resolve and validate all targets at the largest sampled intensity.
    # Blink channels start at zero and cannot overlap gaze, so the same
    # authored weights can share one curve across all matching meshes.
    peak = apply_expressions(rig, {'morphs': {}}, {'blink': max(amounts)}, reset=False)
    blink_curves = {}
    active = set()
    curves = {}
    # A qualified morph can itself contain '::'. Only the first separator
    # identifies the mesh, just as in apply_expressions.
    weights = {}
    for key, weight in blink['morphs'].items():
        mesh, separator, morph = key.partition('::')
        target = (mesh, morph) if separator else (None, key)
        weights[target] = weight
    for mesh_id, channels in peak['morphs'].items():
        blink_curves[mesh_id] = {}
        for name in channels:
            target = mesh_id + '::' + name
            require((mesh_id, name) not in gaze_channels, 'RIG_FACIAL_IDLE_BLINK',
                    'Blink and gaze cannot drive the same eyelid morph.', asset=target)
            pair = (weights.get((None, name), 0.), weights.get((mesh_id, name), 0.))
            if pair not in curves:
                # Scale before adding, as in apply_expressions.
                samples = [pair[0] * amount + pair[1] * amount for amount in amounts]
                curves[pair] = samples, any(samples)
            samples, nonzero = curves[pair]
            blink_curves[mesh_id][name] = samples
            if nonzero:
                active.add(mesh_id)
    return blink_curves, active



def _speech_brow_curves(rig, envelope, expression_name, duration):
    """Validate speech samples and resolve an authored morph expression."""
    require((envelope is None) == (expression_name is None), 'RIG_FACIAL_IDLE_BROW',
            'A speech envelope and an authored brow expression must be supplied together.')
    if envelope is None:
        return ([], {}), set()
    require(isinstance(envelope, (list, tuple)) and envelope,
            'RIG_FACIAL_IDLE_ENVELOPE', 'Speech envelope must be a non-empty sequence of time and amplitude pairs.')
    points = []
    for point in envelope:
        require(isinstance(point, (list, tuple)) and len(point) == 2
                and all(type(value) in (int, float) and math.isfinite(value) for value in point),
                'RIG_FACIAL_IDLE_ENVELOPE', 'Speech envelope points must contain finite time and amplitude values.')
        time, amount = point
        require(0 <= time <= duration and 0 <= amount <= 1,
                'RIG_FACIAL_IDLE_ENVELOPE', 'Speech envelope times and amplitudes must be within their bounds.')
        require(not points or time > points[-1][0], 'RIG_FACIAL_IDLE_ENVELOPE',
                'Speech envelope times must be strictly increasing.')
        points.append((float(time), float(amount)))
    expressions = rig.manifest['facial'].get('expressions', {})
    require(type(expression_name) is str and expression_name in expressions, 'RIG_EXPRESSION_UNAVAILABLE',
            'The selected brow expression is not authored.', observed=[expression_name])
    expression = expressions[expression_name]
    require(not expression.get('bones'), 'RIG_FACIAL_IDLE_BROW',
            'Speech-driven brow emphasis supports morph controls only.')
    resolved = apply_expressions(rig, neutral_pose(rig.skeleton), {expression_name: 1.}, reset=False)
    targets = {mesh: dict(channels) for mesh, channels in resolved['morphs'].items() if channels}
    require(bool(targets), 'RIG_FACIAL_IDLE_BROW', 'The selected brow expression has no morph controls.')
    channels = {(mesh, morph) for mesh, values in targets.items() for morph in values}
    return (points, targets), channels


def _speech_brow_amount(time, points, duration):
    """Take the strongest smooth pulse around each local envelope peak."""
    amount = 0.
    for i, (peak_time, peak) in enumerate(points):
        if peak <= 0 or (i and peak < points[i-1][1]) or (i+1 < len(points) and peak < points[i+1][1]):
            continue
        if time <= peak_time:
            start = max(0., peak_time-.08)
            fraction = (time-start) / max(peak_time-start, 1e-12)
        else:
            end = min(float(duration), peak_time+.18)
            fraction = (end-time) / max(end-peak_time, 1e-12)
        if 0 <= fraction <= 1:
            amount = max(amount, peak*fraction*fraction*(3-2*fraction))
    return amount


def facial_idle_clip(rig, *, duration, fps=24, seed=0, blink_rate_hz=.25,
                     saccade_amplitude_deg=3., reduced_motion=False,
                     identifier='facial-idle', speech_envelope=None, brow_expression=None):
    """Generate a deterministic, non-looping overlay; times are in seconds.

    Blinks start at exponentially distributed intervals with a .08 second
    closure and .14 second reopening. Incomplete end events are sampled at the
    clip boundary. Eye targets change at low, irregular intervals. Reduced
    motion retains blinks but suppresses eye motion.
    """
    require(type(duration) in (int, float) and math.isfinite(duration) and duration > 0
            and type(fps) is int and fps > 0
            and type(seed) is int and type(reduced_motion) is bool
            and type(blink_rate_hz) in (int, float) and math.isfinite(blink_rate_hz)
            and 0 <= blink_rate_hz <= 100
            and type(saccade_amplitude_deg) in (int, float) and math.isfinite(saccade_amplitude_deg)
            and 0 <= saccade_amplitude_deg <= 30,
            'RIG_FACIAL_IDLE_RANGE', 'Invalid facial idle parameters.')
    limits = rig.manifest.get('limits', DEFAULT_LIMITS)
    require(duration <= limits['duration'] and fps <= limits['fps'],
            'RIG_LIMIT_ANIMATION', 'Clip duration/frame rate exceeds its budget.')
    facial = rig.manifest['facial']
    eyes = facial.get('eyes', [])
    blink = facial.get('expressions', {}).get('blink')
    rng = random.Random(seed)
    times = {0., float(duration)}
    blinks = []
    if blink and blink_rate_hz:
        start = rng.expovariate(blink_rate_hz)
        while start < duration:
            blinks.append(start)
            times.update(min(float(duration), start + phase) for phase in (0., .08, .22))
            start += .22 + rng.expovariate(blink_rate_hz)
    darts = [(0., 0., 0.)]
    if eyes and not reduced_motion and saccade_amplitude_deg:
        time = rng.uniform(.4, 1.2)
        amplitude = math.radians(saccade_amplitude_deg)
        while time < duration:
            angle = rng.uniform(0, math.tau)
            radius = amplitude * math.sqrt(rng.random())
            darts.append((time, radius * math.cos(angle), radius * math.sin(angle)))
            times.update((time - .04, time))
            time += rng.uniform(.4, 1.2)
    constraints = [c for c in rig.manifest.get('controllers', {}).get('constraints', [])
                   if c['bone'] in eyes]
    if len(darts) > 1:
        for eye in eyes:
            rotation_constraints = [c for c in constraints if c['bone'] == eye
                                    and c['type'] not in ('translation', 'copy-position')]
            require(len(rotation_constraints) <= 1 and all(
                c['type'] not in ('aim', 'copy-rotation') for c in rotation_constraints),
                'RIG_FACIAL_IDLE_CONSTRAINT',
                'Eye rotation constraints must be idempotent during playback.')
        constraints = constraint_order(rig.skeleton, constraints)
    gaze_channels = {(b['mesh'], b['morph']) for b in facial.get('eyelids', [])} if len(darts) > 1 else set()
    brow_data, brow_channels = _speech_brow_curves(rig, speech_envelope, brow_expression, float(duration))
    points, brow_targets = brow_data
    if brow_targets:
        require(not (brow_channels & gaze_channels), 'RIG_FACIAL_IDLE_BROW',
                'Brow expression and gaze cannot own the same morph channel.')
        peaks = [(i, point) for i, point in enumerate(points)
                 if point[1] > 0 and (i == 0 or point[1] >= points[i-1][1])
                 and (i == len(points)-1 or point[1] >= points[i+1][1])]
        for _, (peak_time, _) in peaks:
            start, end = max(0., peak_time-.08), min(float(duration), peak_time+.18)
            times.update((start, peak_time, end))
            frame_count = max(1, math.ceil((end-start)*fps))
            times.update(start+(end-start)*frame/frame_count for frame in range(1, frame_count))
    key_times = sorted(times)
    remaining = limits['keyframes']

    def reserve(count):
        nonlocal remaining
        require(count <= remaining, 'RIG_LIMIT_KEYFRAMES', 'Clip key budget exceeded.')
        remaining -= count

    gaze_meshes = {mesh_id for mesh_id, _ in gaze_channels}
    blink_curves, reserved_meshes = _blink_curves(rig, blink, blinks, key_times, gaze_channels)
    if brow_targets:
        require(not any((mesh, morph) in brow_channels for mesh, channels in blink_curves.items()
                        for morph in channels), 'RIG_FACIAL_IDLE_BROW',
                'Brow expression and blink cannot own the same morph channel.')
        reserved_meshes.update(brow_targets)
    for mesh in rig.geometry.meshes:
        if mesh.id not in blink_curves and mesh.id not in gaze_meshes:
            continue
        # An untouched nonzero default also requires a full-width track.
        if any(value and name not in blink_curves.get(mesh.id, {}) and (mesh.id, name) not in gaze_channels
               for name, value in mesh.morph_defaults.items()):
            reserved_meshes.add(mesh.id)
    reserve(len(reserved_meshes) * len(key_times))

    poses = []
    for time in key_times:
        pose = neutral_pose(rig.skeleton)
        if len(darts) > 1:
            previous = darts[0]
            pitch, yaw = previous[1:]
            for dart in darts[1:]:
                if time < dart[0] - .04:
                    break
                if time < dart[0]:
                    fraction = (time - (dart[0] - .04)) / .04
                    pitch = previous[1] + fraction * (dart[1] - previous[1])
                    yaw = previous[2] + fraction * (dart[2] - previous[2])
                    break
                previous = dart
                pitch, yaw = dart[1:]
            delta = qmul(axis_angle([1, 0, 0], pitch), axis_angle([0, 1, 0], yaw))
            for eye in eyes:
                pose = rotate_bone(rig.skeleton, pose, eye, delta)
            pose, _ = apply_constraints(rig.skeleton, pose, constraints, ordered=True)
        poses.append(pose)
    # Timestamp is fixed because this is generated content, not a receipt.
    provenance = dict(schema_version=1, tool_version='1.0.0', operation='Procedural facial idle',
                      created_at='2000-01-01T00:00:00Z', input_hashes={}, ancestry=[])
    tracks = []
    if len(darts) > 1:
        for bone in rig.skeleton['bones']:
            if bone['id'] not in eyes:
                continue
            values = np.array([pose['bones'].get(bone['id'], {}).get('rotation', bone['rest']['rotation'])
                               for pose in poses], dtype=float)
            for i in range(1, len(values)):
                if np.dot(values[i], values[i-1]) < 0:
                    values[i] *= -1
            # A lock may normalize rest. Compare both signs exactly so even
            # tiny rotations that drive sensitive eyelids retain their keys.
            rest = np.asarray(bone['rest']['rotation'])
            normalized = quaternion(rest)
            neutral = (np.all(values == rest, axis=1) | np.all(values == -rest, axis=1)
                       | np.all(values == normalized, axis=1) | np.all(values == -normalized, axis=1))
            if not np.all(neutral):
                reserve(len(key_times))
                tracks.append(dict(schema_version=1, target=bone['id'], path='rotation',
                                   interpolation='LINEAR', times=key_times, values=values.tolist()))
    if gaze_channels:
        # Playback samples the emitted tracks and reapplies eye limits. Even
        # a rounding change in that second projection can move a sensitive lid.
        # Convert arrays once so evaluate_track needn't copy them at every key.
        times = np.asarray(key_times)
        rotations = [dict(t, times=times, values=np.asarray(t['values'])) for t in tracks]
        for i, time in enumerate(key_times):
            pose = neutral_pose(rig.skeleton)
            for track in rotations:
                pose['bones'][track['target']] = dict(rotation=evaluate_track(track, time).tolist())
            pose, _ = apply_constraints(rig.skeleton, pose, constraints, ordered=True)
            poses[i] = refresh_gaze_eyelids(rig, pose)
    for mesh in rig.geometry.meshes:
        if mesh.id not in gaze_meshes and mesh.id not in blink_curves and mesh.id not in brow_targets:
            continue
        channels = blink_curves.get(mesh.id, {})
        track_times = key_times
        indices = range(len(key_times))
        if mesh.id not in reserved_meshes:
            # Only gaze can still contribute a nonzero sample.
            if mesh.id not in gaze_meshes or not any(
                    any(pose['morphs'].get(mesh.id, {}).values()) for pose in poses):
                if not any(mesh.morph_defaults.values()):
                    continue
                track_times = [key_times[0], key_times[-1]]
                indices = (0, -1)
            reserve(len(track_times))
        values = []
        for i in indices:
            row = []
            for name in mesh.morphs:
                if name in channels:
                    value = channels[name][i]
                else:
                    value = poses[i]['morphs'].get(mesh.id, {}).get(name, mesh.morph_defaults.get(name, 0.))
                if name in brow_targets.get(mesh.id, {}):
                    value = mesh.morph_defaults.get(name, 0.) + brow_targets[mesh.id][name] * _speech_brow_amount(
                        key_times[i], points, float(duration))
                row.append(value)
            values.append(row)
        tracks.append(dict(schema_version=1, target=mesh.id, path='weights',
                           interpolation='LINEAR', times=track_times, values=values))
    require(bool(tracks), 'RIG_FACIAL_IDLE_EMPTY', 'No active facial animation to generate.')
    clip = dict(schema_version=1, kind='hatch-3d-animation', id=identifier, version='1.0.0',
                rig_id=rig.manifest['id'], skeleton_version=rig.skeleton['version'], duration=float(duration),
                fps=fps, loop=False, tracks=tracks, events=[], contacts=[], root_motion='in-place',
                interruptible=True, reduced_motion_pose='neutral', provenance=provenance)
    validate_animation(rig, clip)
    return clip
