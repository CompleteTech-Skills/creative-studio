"""Bake follow-through onto bone chains (tails, ears, scarves, hair), using NumPy only.

Each chain bone is one point at its tail, swinging on a stick of fixed length. A spring
pulls the point to where the source clip puts it, so authored motion on the chain is kept.
The integrator is a position (Verlet) step with implicit spring and damping terms: a step
divides by one plus those terms, so no setting or sudden jump can make it grow without bound.
"""
from __future__ import annotations

from copy import deepcopy
import math
import re

import numpy as np

from model3d_contracts import IDENTIFIER_PATTERN
from physics_spring_contracts import LIMITS, OUTPUTS, STAGE, validate_contract
from rig_animation import evaluate_animation, evaluate_track, validate_animation
from rig_constraints import apply_constraints, constraint_order
from rig_contracts import DEFAULT_LIMITS
from rig_errors import object_hash, require
from rig_jobs import provenance
from rig_math import IDENTITY_Q, qangle, qbetween, qinverse, qmatrix, qmul, slerp, transform_points
from rig_models import RigAsset, rig_signature
from rig_skeleton import evaluate_fk, hierarchy_order

COLLISION_PASSES = 8
CONTACT_TOLERANCE_M = 1e-7
# A looping clip must bring its own chain bones back within this angle.
LOOP_TOLERANCE_RAD = 1e-4


def _check(condition, code, message, asset=None, **details):
    require(condition, code, message, stage=STAGE, asset=asset, **details)


def _dependencies(skeleton, constraints):
    """Bones whose pose each bone reads directly: its parent and any constraint target."""
    graph = {bone['id']: [bone['parent']] if bone['parent'] else [] for bone in skeleton['bones']}
    for item in constraints:
        if 'target' in item and item['type'] in ('aim', 'copy-rotation', 'copy-position'):
            graph[item['bone']].append(item['target'])
    return graph


def _closure(graph, names):
    found, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name not in found:
            found.add(name)
            pending.extend(graph[name])
    return found


def _bind(rig, clip, config):
    """Check the chains against this rig and clip; return the constraints of each chain bone."""
    bones = {bone['id']: bone for bone in rig.skeleton['bones']}
    controllers = rig.manifest.get('controllers', {})
    constraints = constraint_order(rig.skeleton, controllers.get('constraints', []))
    simulated = {name for chain in config['chains'] for name in chain['bones']}
    for index, chain in enumerate(config['chains']):
        parent = None
        for place, name in enumerate(chain['bones']):
            where = f'/chains/{index}/bones/{place}'
            _check(name in bones, 'SPRING_BONE', 'The rig has no such bone.', where)
            _check(parent is None or bones[name]['parent'] == parent, 'SPRING_CHAIN',
                   'Each bone of a chain must be a child of the one before it.', where)
            parent = name
    for index, collider in enumerate(config['colliders']):
        _check(collider['bone'] in bones, 'SPRING_BONE', 'The rig has no such bone.', f'/colliders/{index}/bone')
    limits = {name: [item for item in constraints if item['bone'] == name and item['type'] != 'translation']
              for name in simulated}
    for index, chain in enumerate(config['chains']):
        for place, name in enumerate(chain['bones']):
            _check(all(item['type'] not in ('aim', 'copy-rotation', 'copy-position') for item in limits[name]),
                   'SPRING_CONTROL', 'An aim or copy constraint already drives this bone.',
                   f'/chains/{index}/bones/{place}')
    graph = _dependencies(rig.skeleton, constraints)
    for name, items in (('chains', [bones[chain['bones'][0]]['parent'] for chain in config['chains']]),
                        ('colliders', [item['bone'] for item in config['colliders']])):
        for index, bone in enumerate(items):
            _check(bone is None or not simulated & _closure(graph, [bone]), 'SPRING_ORDER',
                   'Chains and colliders must hang from bones that no chain moves.', f'/{name}/{index}')
    solved = {item['chain'] for item in clip['contacts']}
    for item in controllers.get('ik', []):
        _check(item['id'] not in solved or not simulated.intersection(item['bones']), 'SPRING_CONTROL',
               'A contact of this clip already drives a bone of a chain.')
    return limits


def _key_times(duration, fps):
    """Every whole frame of the clip, then its end when that falls between frames."""
    times = [index / fps for index in range(int(duration * fps + 1e-6) + 1)]
    if len(times) > 1 and abs(times[-1] - duration) <= 1e-6:
        times[-1] = duration
    elif times[-1] < duration:
        times.append(duration)
    return times


def _sample(rig, clip, times, names):
    """Local translation, rotation and scale of the source clip at every key time."""
    rest = {bone['id']: bone['rest'] for bone in rig.skeleton['bones']}
    result = {name: {path: [] for path in ('translation', 'rotation', 'scale')} for name in names}
    for time in times:
        pose = evaluate_animation(rig, clip, time, _validated=True)['pose']['bones']
        for name, channels in result.items():
            for path, values in channels.items():
                values.append(pose.get(name, {}).get(path, rest[name][path]))
    return {name: {path: np.array(values, dtype=float) for path, values in channels.items()}
            for name, channels in result.items()}


def _substeps(values, count, *, rotation=False):
    """Values at every substep: lines between keys, or arcs for rotations."""
    start, end = values[:-1, None], values[1:, None]
    part = (np.arange(1, count + 1) / count)[None, :, None]
    if rotation:
        end = np.where(np.sum(start * end, axis=2, keepdims=True) < 0, -end, end)
        angle = np.arccos(np.clip(np.sum(start * end, axis=2, keepdims=True), -1, 1))
        # Below this angle the arc and the normalized line agree to rounding.
        near = angle < 1e-4
        sine = np.sin(np.where(near, 1., angle))
        steps = (np.where(near, 1 - part, np.sin((1 - part) * angle) / sine) * start
                 + np.where(near, part, np.sin(part * angle) / sine) * end)
        steps = steps / np.linalg.norm(steps, axis=2, keepdims=True)
    else:
        steps = start + (end - start) * part
    return np.concatenate([values[:1], steps.reshape(-1, values.shape[1])])


class _Drive:
    """World frames, at every substep, of the bones that carry chains and colliders."""

    def __init__(self, skeleton, local, names):
        bones = {bone['id']: bone for bone in skeleton['bones']}
        count = len(next(iter(local.values()))['translation'])
        self.frames = {None: (np.tile(np.eye(3), (count, 1, 1)), np.tile(np.eye(3), (count, 1, 1)),
                              np.zeros((count, 3)))}
        for name in (name for name in hierarchy_order(skeleton) if name in names):
            matrix, inverse, origin = self.frames[bones[name]['parent']]
            channels = local[name]
            turn = np.array([qmatrix(value) for value in channels['rotation']])
            scale = channels['scale']
            self.frames[name] = (matrix @ (turn * scale[:, None, :]),
                                 (turn.transpose(0, 2, 1) / scale[:, :, None]) @ inverse,
                                 origin + np.einsum('nij,nj->ni', matrix, channels['translation']))

    def points(self, name, point):
        matrix, _, origin = self.frames[name]
        return origin + matrix @ np.array(point, dtype=float)


class _Chain:
    """One simulated chain: a point and a velocity for each bone, plus its last rotation."""

    def __init__(self, rig, chain, local, drive, colliders, limits):
        self.skeleton, self.bones, self.limits = rig.skeleton, chain['bones'], limits
        self.stiffness, self.drag = chain['stiffness'], chain['drag']
        # A damping of 1 is critical: the bone returns as fast as it can without swinging past.
        self.damping = 2 * chain['damping'] * math.sqrt(chain['stiffness'])
        self.gravity, self.maximum = np.array(chain['gravity'], dtype=float), chain['max_angle_rad']
        self.radius, self.colliders = chain['radius_m'], colliders
        self.base = [dict(local[name], turn=np.array([qmatrix(value) for value in local[name]['rotation']]))
                     for name in self.bones]
        bones = {bone['id']: bone for bone in rig.skeleton['bones']}
        self.parent = drive.frames[bones[self.bones[0]]['parent']]
        rest = evaluate_fk(rig.skeleton)
        self.tails = [transform_points(np.linalg.inv(rest[name]), np.array([bones[name]['tail']]))[0]
                      for name in self.bones]
        self.rotations = [base['rotation'][0] for base in self.base]
        self.points = self.targets = self.tails_at(0, self.rotations)
        self.velocity = None

    def _frame(self, step):
        matrix, inverse, origin = self.parent
        return matrix[step], inverse[step], origin[step]

    def tails_at(self, step, rotations):
        """World positions of the bone tails for these local rotations."""
        matrix, _, origin = self._frame(step)
        result = []
        for base, rotation, tail in zip(self.base, rotations, self.tails):
            origin = origin + matrix @ base['translation'][step]
            matrix = matrix @ (qmatrix(rotation) * base['scale'][step])
            result.append(origin + matrix @ tail)
        return result

    def shift(self, offset):
        """Move the whole state back by one cycle of root travel."""
        self.points = [point - offset for point in self.points]
        self.targets = [point - offset for point in self.targets]

    def limit(self, index, rotation, step):
        """Keep within the chain's angle of the source pose and within the rig's own limits."""
        name, base = self.bones[index], self.base[index]['rotation'][step]

        def constrained(value):
            if not self.limits[name]:
                return value
            pose, _ = apply_constraints(self.skeleton, dict(bones={name: dict(rotation=value.tolist())}),
                                        self.limits[name], ordered=True)
            return np.array(pose['bones'][name]['rotation'])

        rotation = constrained(rotation)
        angle = qangle(base, rotation)
        return constrained(slerp(base, rotation, self.maximum / angle)) if angle > self.maximum else rotation

    def _overlap(self, point, collider, step):
        """How deep a point sits inside one collider, and the shortest way out."""
        start, end, radius = collider
        axis = end[step] - start[step]
        length = float(axis @ axis)
        part = min(1., max(0., float((point - start[step]) @ axis) / length)) if length else 0.
        away = point - (start[step] + part * axis)
        distance = float(np.linalg.norm(away))
        if distance > 1e-9:
            return radius + self.radius - distance, away / distance
        # On the collider's axis every way out is equally short, so take a fixed one.
        return radius + self.radius, np.eye(3)[int(np.argmin(np.abs(axis)))]

    def penetration(self, point, step):
        """Deepest overlap of a point with any collider, or zero."""
        return max([0., *(self._overlap(point, collider, step)[0] for collider in self.colliders)])

    def _push(self, point, step):
        for collider in self.colliders:
            overlap, side = self._overlap(point, collider, step)
            if overlap > 0:
                point = point + overlap * side
        return point

    def advance(self, step, interval):
        matrix, inverse, origin = self._frame(step)
        if self.velocity is None:
            # Start with the motion the source clip already has, not from a standstill.
            after = self.tails_at(step, [base['rotation'][step] for base in self.base])
            self.velocity = [(end - start) / interval for start, end in zip(self.points, after)]
        points, targets, velocity, rotations = [], [], [], []
        for index, (base, tail) in enumerate(zip(self.base, self.tails)):
            origin = origin + matrix @ base['translation'][step]
            scale = base['scale'][step]
            straight = base['turn'][step] @ (scale * tail)  # In the parent's frame.
            target = origin + matrix @ straight
            # Damping acts on motion relative to the parent, drag on motion through still air.
            force = (self.stiffness * (target - self.points[index]) + self.gravity
                     + self.damping * (target - self.targets[index]) / interval)
            speed = (self.velocity[index] + interval * force) / (
                1 + interval * (self.damping + self.drag) + interval**2 * self.stiffness)

            def aim(point):
                """The nearest allowed rotation toward a world point, its matrix and the tail it gives."""
                toward = inverse @ (point - origin)
                rotation = self.rotations[index]
                if np.linalg.norm(toward) > 1e-6 * np.linalg.norm(straight):
                    rotation = qmul(qbetween(straight, toward), base['rotation'][step])
                rotation = self.limit(index, rotation, step)
                turn = qmatrix(rotation)
                return rotation, turn, origin + matrix @ (turn @ (scale * tail))

            rotation, turn, point = aim(self.points[index] + interval * speed)
            for _ in range(COLLISION_PASSES if self.colliders else 0):
                if self.penetration(point, step) <= CONTACT_TOLERANCE_M:
                    break
                rotation, turn, point = aim(self._push(point, step))
            points.append(point)
            targets.append(target)
            rotations.append(rotation)
            velocity.append((point - self.points[index]) / interval)
            matrix, inverse = matrix @ (turn * scale), (turn.T / scale[:, None]) @ inverse
        self.points, self.targets, self.velocity, self.rotations = points, targets, velocity, rotations


def _close_loop(chain, keys, times, fraction, substeps):
    """Blend the end of each track onto its first key; return the gap before the blend."""
    duration, gap = times[-1], 0.
    for index, values in enumerate(keys):
        gap = max(gap, qangle(values[-1], values[0]))
        if not fraction:
            continue
        correction = qmul(qinverse(values[-1]), values[0])
        start = duration * (1 - fraction)
        for key, time in enumerate(times[1:-1], 1):
            if time > start:
                part = (time - start) / (duration - start)
                turned = qmul(values[key], slerp(IDENTITY_Q, correction, part * part * (3 - 2 * part)))
                values[key] = chain.limit(index, turned, key * substeps)
        values[-1] = values[0].copy()
    return gap


def _track(name, times, values):
    for index in range(1, len(values)):
        if values[index - 1] @ values[index] < 0:
            values[index] = -values[index]
    return dict(schema_version=1, target=name, path='rotation', interpolation='LINEAR', times=list(times),
                values=[(value / np.linalg.norm(value)).tolist() for value in values])


def bake_spring_chains(rig: RigAsset, clip: dict | str, config: dict, *, fps: int | None = None,
                       output: str = 'baked', identifier: str | None = None) -> dict:
    """Simulate every chain over one clip and return a new clip with a measured report.

    'baked' is the source clip with the rotation tracks of the chain bones replaced.
    'additive' holds only those tracks, relative to the source, for
    blend_poses(..., additive=True). Neither input is changed.
    """
    validate_contract(config)
    _check(output in OUTPUTS, 'SPRING_OUTPUT', 'Choose a supported output.', expected=list(OUTPUTS))
    if isinstance(clip, str):
        _check(clip in rig.clips, 'SPRING_CLIP', 'The rig has no such clip.')
        clip = rig.clips[clip]
    validate_animation(rig, clip)
    fps = clip['fps'] if fps is None else fps
    maximum = rig.manifest.get('limits', DEFAULT_LIMITS)['fps']
    _check(type(fps) is int and 1 <= fps <= maximum, 'SPRING_FPS', 'The frame rate is outside its range.',
           expected=[1, maximum])
    identifier = identifier or clip['id'] + ('.spring' if output == 'baked' else '.spring-additive')
    _check(isinstance(identifier, str) and re.match(IDENTIFIER_PATTERN, identifier), 'SPRING_ID',
           'Choose a clip ID of 1 to 128 letters, digits, dots, colons, dashes or underscores.')
    limits = _bind(rig, clip, config)

    # Cost first: nothing is evaluated for a request that is too large.
    substeps, times = config['substeps'], _key_times(clip['duration'], fps)
    cycles = 1 + (config['preroll_loops'] if clip['loop'] else 0)
    parents = {bone['id']: bone['parent'] for bone in rig.skeleton['bones']}
    simulated = [name for chain in config['chains'] for name in chain['bones']]
    carriers = {parents[chain['bones'][0]] for chain in config['chains']} | {
        item['bone'] for item in config['colliders']}
    carriers = _closure({name: [parent] if parent else [] for name, parent in parents.items()}, carriers - {None})
    steps = (len(times) - 1) * substeps
    work = steps * (len(carriers) + cycles * len(simulated) * (1 + len(config['colliders'])))
    _check(work <= LIMITS['work'], 'SPRING_LIMIT',
           'This bake is too long. Use fewer substeps, warm-up loops, colliders or frames.',
           expected=LIMITS['work'], observed=work)

    keyed = _sample(rig, clip, times, [*simulated, *carriers])
    if clip['loop']:
        for name in simulated:
            ends = keyed[name]['rotation'][[0, -1]]
            _check(qangle(*ends) <= LOOP_TOLERANCE_RAD, 'SPRING_LOOP',
                   'This looping clip does not bring its own chain bones back to where they start.', name)
    local = {name: {path: _substeps(values, substeps, rotation=path == 'rotation')
                    for path, values in channels.items()} for name, channels in keyed.items()}
    drive = _Drive(rig.skeleton, local, carriers)
    colliders = []
    for item in config['colliders']:
        start = drive.points(item['bone'], item['start_m'])
        end = start if item['end_m'] is None else drive.points(item['bone'], item['end_m'])
        colliders.append((start, end, item['radius_m']))
    travel = np.zeros(3)
    if clip['root_motion'] == 'embedded':
        for track in clip['tracks']:
            if track['target'] == rig.skeleton['root'] and track['path'] == 'translation':
                travel = evaluate_track(track, clip['duration']) - evaluate_track(track, 0)

    tracks, gaps, angle, depth = [], [], 0., 0.
    for settings in config['chains']:
        chain = _Chain(rig, settings, local, drive, colliders, limits)
        for _ in range(cycles):
            keys = [[rotation.copy()] for rotation in chain.rotations]
            for frame in range(len(times) - 1):
                interval = (times[frame + 1] - times[frame]) / substeps
                for step in range(frame * substeps + 1, (frame + 1) * substeps + 1):
                    chain.advance(step, interval)
                for values, rotation in zip(keys, chain.rotations):
                    values.append(rotation)
            chain.shift(travel)
        if clip['loop']:
            gaps.append(_close_loop(chain, keys, times, config['seam_blend'], substeps))
        # Measure what the tracks now hold, which the loop blend may have changed.
        for key in range(len(times)):
            rotations = [values[key] for values in keys]
            angle = max([angle, *(qangle(keyed[name]['rotation'][key], rotation)
                                  for name, rotation in zip(chain.bones, rotations))])
            for point in chain.tails_at(key * substeps, rotations):
                depth = max(depth, chain.penetration(point, key * substeps))
        for name, values in zip(chain.bones, keys):
            if output == 'additive':
                rest = next(bone['rest']['rotation'] for bone in rig.skeleton['bones'] if bone['id'] == name)
                values = [qmul(rest, qmul(qinverse(base), value))
                          for base, value in zip(keyed[name]['rotation'], values)]
            tracks.append(_track(name, times, values))

    result = deepcopy(clip)
    if output == 'additive':
        result.update(tracks=tracks, events=[], contacts=[], root_motion='in-place')
    else:
        moved = {(name, 'rotation') for name in simulated}
        result['tracks'] = [track for track in result['tracks']
                            if (track['target'], track['path']) not in moved] + tracks
    source = object_hash(clip)
    result.update(id=identifier, version='1.0.0', fps=fps, provenance=provenance(
        'Spring-chain bake', {'source-clip': source, 'spring-chain': object_hash(config),
                              'rig': rig_signature(rig.manifest)},
        [*clip['provenance']['ancestry'], source][-1000:]))
    validate_animation(rig, result)
    loop = None
    if clip['loop']:
        loop = dict(preroll_loops=config['preroll_loops'], residual_rad=max(gaps),
                    seam_rad=max(qangle(track['values'][-1], track['values'][0]) for track in tracks))
    return dict(clip=result, report=dict(
        output=output, chains=len(config['chains']), bones=len(simulated), frames=len(times), fps=fps,
        solver_steps=steps * cycles, max_angle_rad=angle, loop=loop,
        max_penetration_m=depth if colliders else None))
