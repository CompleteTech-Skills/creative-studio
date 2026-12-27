"""Seeded procedural eye and blink overlay in native AnimationClip form.

Only explicitly configured eyes and the authored ``blink`` expression are used.
Weight tracks contain all morphs of a mesh, as required by the native format;
other morphs on those meshes are held at their authored defaults. Compose with
an appropriate morph mask if another layer owns those channels. Eye rotations
are rest-relative, so callers should not apply this overlay over an explicit
eye look-at target without resolving ownership first.
"""
from __future__ import annotations

import math
import random

from rig_animation import clip_from_poses, validate_animation
from rig_constraints import apply_constraints
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_facial import apply_expressions, refresh_gaze_eyelids
from rig_math import axis_angle, qmul
from rig_skeleton import neutral_pose, rotate_bone


def facial_idle_clip(rig, *, duration, fps=24, seed=0, blink_rate_hz=.25,
                     saccade_amplitude_deg=3., reduced_motion=False,
                     identifier='facial-idle'):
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
    require(not blink or not blink.get('bones'), 'RIG_FACIAL_IDLE_BLINK',
            'The blink expression must use morph controls only.')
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
    poses = []
    for time in sorted(times):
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
            pose, _ = apply_constraints(rig.skeleton, pose, constraints)
            pose = refresh_gaze_eyelids(rig, pose)
        amount = 0.
        for start in blinks:
            elapsed = time - start
            if 0 <= elapsed <= .08:
                amount = max(amount, elapsed / .08)
            elif .08 < elapsed <= .22:
                amount = max(amount, (.22 - elapsed) / .14)
        if blink:
            pose = apply_expressions(rig, pose, {'blink': min(1., max(0., amount))}, reset=False)
        poses.append(pose)
    # Timestamp is fixed because this is generated content, not a receipt.
    provenance = dict(schema_version=1, tool_version='1.0.0', operation='Procedural facial idle',
                      created_at='2000-01-01T00:00:00Z', input_hashes={}, ancestry=[])
    clip = clip_from_poses(rig, identifier, sorted(times), poses, fps=fps,
                           root_motion='in-place', provenance=provenance)
    owned_meshes = {b['mesh'] for b in facial.get('eyelids', [])} if len(darts) > 1 else set()
    if blink:
        for target in blink['morphs']:
            qualifier, name = target.split('::', 1) if '::' in target else (None, target)
            owned_meshes.update(mesh.id for mesh in rig.geometry.meshes
                                if name in mesh.morphs and (qualifier is None or qualifier == mesh.id))
    tracks = [track for track in clip['tracks']
              if (track['path'] == 'rotation' and track['target'] in eyes and len(darts) > 1)
              or (track['path'] == 'weights' and track['target'] in owned_meshes)]
    # Native clips require at least one track; retain the neutral fallback when
    # there are no available or active facial controls.
    if not tracks:
        bone = rig.skeleton['bones'][0]
        tracks = [dict(schema_version=1, target=bone['id'], path='rotation',
                       interpolation='LINEAR', times=[0., float(duration)],
                       values=[list(bone['rest']['rotation']) for _ in range(2)])]
    clip['tracks'] = tracks
    validate_animation(rig, clip)
    return clip
