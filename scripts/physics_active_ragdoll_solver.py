"""Active-ragdoll solver: jointed rigid limbs pulled toward a clip by springs, using NumPy only.

Each simulated bone is a solid rod on a ball joint at its head. The unknowns of a step are the
world angular velocities of all bones in one tree. A step takes the velocity each rod had and
finds the closest motion that keeps the joints together, by one symmetric positive definite
system, so a hit passes between limbs with the right leverage.

The closest motion never has more energy than the rods had, and the spring and damper of each
joint are implicit. A hard hit or an extreme gain can therefore be damped too much by a long
step, but it cannot blow up.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import re

import numpy as np

from model3d_contracts import IDENTIFIER_PATTERN
from physics_active_ragdoll import LIMITS, SOLVERS, STAGE, validate_contract
from rig_animation import evaluate_animation, validate_animation
from rig_constraints import apply_constraints, constraint_order
from rig_contracts import DEFAULT_LIMITS
from rig_errors import MAX_JSON_BYTES, RigError, object_hash, require
from rig_jobs import provenance
from rig_math import qangle, slerp, transform_points
from rig_models import RigAsset, rig_signature
from rig_skeleton import evaluate_fk, hierarchy_order

TOO_LARGE = 'The new clip would be too large to load. Use a lower frame rate or fewer bones.'
UNSTABLE = 'The simulation lost its precision. Use less extreme masses, sizes or impulses.'
# A joint at its torque limit is solved again with a weaker spring until it obeys the limit.
TORQUE_PASSES = 64
TORQUE_AIM = .999
STOP_TOLERANCE_RAD = 1e-9


def _check(condition, code, message, asset=None, **details):
    require(condition, code, message, stage=STAGE, asset=asset, **details)


# Quaternions are XYZW, one per row.

def _multiply(left, right):
    x, y, z, w = np.moveaxis(left, -1, 0)
    a, b, c, d = np.moveaxis(right, -1, 0)
    return np.stack([w*a + x*d + y*c - z*b, w*b - x*c + y*d + z*a,
                     w*c + x*b - y*a + z*d, w*d - x*a - y*b - z*c], axis=-1)


def _inverse(value):
    return value * [-1, -1, -1, 1]


def _turn(vector):
    """The rotation about each vector by its length in radians."""
    half = np.linalg.norm(vector, axis=-1, keepdims=True) / 2
    return np.concatenate([vector * np.sinc(half / math.pi) / 2, np.cos(half)], axis=-1)


def _vector(value):
    """The shortest rotation vector of each quaternion; the inverse of _turn."""
    value = np.where(value[..., 3:] < 0, -value, value)
    sine = np.linalg.norm(value[..., :3], axis=-1, keepdims=True)
    near = sine < 1e-8
    return value[..., :3] * np.where(near, 2., 2 * np.arctan2(sine, value[..., 3:]) / np.where(near, 1., sine))


def _matrix(value):
    x, y, z, w = np.moveaxis(value, -1, 0)
    return np.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
                     2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
                     2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)], axis=-1).reshape(*value.shape[:-1], 3, 3)


def _apply(matrix, vector):
    return np.einsum('...ij,...j->...i', matrix, vector)


def _bind(rig, clip, config):
    """Check the bones against this rig and clip; return their trees and their joint limits."""
    bones = {bone['id']: bone for bone in rig.skeleton['bones']}
    driven = {item['bone'] for item in config['bones']}
    for index, item in enumerate(config['bones']):
        _check(item['bone'] in bones, 'RAGDOLL_BONE', 'The rig has no such bone.', f'/bones/{index}/bone')
    controllers = rig.manifest.get('controllers', {})
    constraints = constraint_order(rig.skeleton, controllers.get('constraints', []))
    limits = {name: [item for item in constraints if item['bone'] == name and item['type'] != 'translation']
              for name in driven}
    graph = {name: [bone['parent']] if bone['parent'] else [] for name, bone in bones.items()}
    for item in constraints:
        if 'target' in item and item['type'] in ('aim', 'copy-rotation', 'copy-position'):
            graph[item['bone']].append(item['target'])

    def reads_driven(name):
        found, pending = set(), [name]
        while pending:
            name = pending.pop()
            if name not in found:
                found.add(name)
                pending.extend(graph[name])
        return bool(found & driven)

    for index, item in enumerate(config['bones']):
        name, where = item['bone'], f'/bones/{index}/bone'
        _check(all(limit['type'] not in ('aim', 'copy-rotation', 'copy-position') for limit in limits[name]),
               'RAGDOLL_CONTROL', 'An aim or copy constraint already drives this bone.', where)
        parent = bones[name]['parent']
        _check(parent is None or parent in driven or not reads_driven(parent), 'RAGDOLL_CHAIN',
               'A bone between two listed bones must be listed too.', where)
    solved = {item['chain'] for item in clip['contacts']}
    for item in controllers.get('ik', []):
        _check(item['id'] not in solved or not driven.intersection(item['bones']), 'RAGDOLL_CONTROL',
               'A contact of this clip already drives a listed bone.')
    trees = {}
    for name in hierarchy_order(rig.skeleton):
        if name in driven:
            parent = bones[name]['parent']
            root = next((key for key, names in trees.items() if parent in names), name)
            trees.setdefault(root, []).append(name)
    return list(trees.values()), limits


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


def _fill(values, count, *, rotation=False):
    """Values at every solver step: lines between keys, or arcs for rotations."""
    start, part = values[:-1, None], (np.arange(1, count + 1) / count)[None, :, None]
    if rotation:
        change = _vector(_multiply(values[1:], _inverse(values[:-1])))[:, None]
        steps = _multiply(_turn(change * part), np.broadcast_to(start, (len(start), count, 4)))
        steps = steps / np.linalg.norm(steps, axis=2, keepdims=True)
    else:
        steps = start + (values[1:, None] - start) * part
    return np.concatenate([values[:1], steps.reshape(-1, values.shape[1])])


class Tree:
    """Everything the solvers need about one group of connected bones, for every step."""

    def __init__(self, rig, names, settings, limits, keyed, times, substeps, gravity, impulses):
        bones, rest = {bone['id']: bone for bone in rig.skeleton['bones']}, evaluate_fk(rig.skeleton)
        self.skeleton, self.names, self.gravity = rig.skeleton, names, np.array(gravity, dtype=float)
        self.limits = [limits[name] for name in names]
        self.parents = np.array([names.index(bones[name]['parent']) if index else -1
                                 for index, name in enumerate(names)])
        for field in ('kp', 'kd', 'max_torque_nm', 'mass_kg', 'radius_m'):
            setattr(self, field, np.array([settings[name][field] for name in names], dtype=float))
        self.steps = np.repeat(np.diff(times) / substeps, substeps)
        local = {name: {path: _fill(values, substeps, rotation=path == 'rotation')
                        for path, values in channels.items()} for name, channels in keyed.items()}
        self.targets = np.stack([local[name]['rotation'] for name in names], axis=1)
        # The bones above the tree follow the clip exactly.
        above, parent = [], bones[names[0]]['parent']
        while parent is not None:
            above.append(parent)
            parent = bones[parent]['parent']
        count = len(self.steps) + 1
        self.anchor, origin, scale = np.tile([0., 0., 0., 1.], (count, 1)), np.zeros((count, 3)), np.ones((count, 1))
        for name in reversed(above):
            origin = origin + scale * _apply(_matrix(self.anchor), local[name]['translation'])
            self.anchor = _multiply(self.anchor, local[name]['rotation'])
            self.anchor /= np.linalg.norm(self.anchor, axis=1, keepdims=True)
            scale = scale * local[name]['scale'][:, :1]
        self.origin = origin + scale * _apply(_matrix(self.anchor), local[names[0]]['translation'])
        # In meters: the head of each bone in the frame of its parent, and its own head to tail.
        self.offsets, self.rods, scales = np.zeros((count, len(names), 3)), np.zeros((count, len(names), 3)), []
        for index, name in enumerate(names):
            before = scales[self.parents[index]] if index else scale
            if index:
                self.offsets[:, index] = before * local[name]['translation']
            scales.append(before * local[name]['scale'][:, :1])
            tail = transform_points(np.linalg.inv(rest[name]), np.array([bones[name]['tail']]))[0]
            self.rods[:, index] = scales[index] * tail
        # Each impulse belongs to the step that contains its time.
        ends = _fill(np.array(times)[:, None], substeps)[1:, 0]
        self.impulses = {}
        for item in impulses:
            step = min(int(np.searchsorted(ends, item['time_s'], side='right')), len(ends) - 1)
            self.impulses.setdefault(step, []).append((names.index(item['bone']), item['along'],
                                                       np.array(item['impulse_n_s'], dtype=float)))

    def limit(self, index, rotation):
        """The nearest local rotation that the rig's own joint limits allow."""
        name = self.names[index]
        pose, _ = apply_constraints(self.skeleton, dict(bones={name: dict(rotation=rotation.tolist())}),
                                    self.limits[index], ordered=True)
        return np.array(pose['bones'][name]['rotation'])


def solve_numpy(tree, stride):
    """World rotations of the tree's bones at every stride-th step, and what the joints did."""
    size, parents, eye = len(tree.names), tree.parents, np.eye(3)
    above = np.eye(size, dtype=bool)  # above[j, k]: bone k is bone j or carries it.
    for index in range(1, size):
        above[index] |= above[parents[index]]
    # Where the lever arm of bone k on the center of bone j ends: the next head on the way
    # from k to j, or the center itself when k is j. Any other bone gets an arm of zero.
    arm_ends = np.tile(np.arange(size), (size, 1))
    for index in range(size):
        arm_ends[index, index], child = size + index, index
        while parents[child] >= 0:
            arm_ends[index, parents[child]], child = child, parents[child]
    every, children = np.arange(size), np.arange(1, size)
    weight = np.sqrt(tree.mass_kg)[:, None, None]
    limited = [index for index in range(size) if tree.limits[index]]
    largest, saturated = 0., 0

    rotation = np.empty((size, 4))
    for index in range(size):
        parent = rotation[parents[index]] if index else tree.anchor[0]
        rotation[index] = _multiply(parent, tree.targets[0, index])
    result, spin, carried = [rotation], None, None

    for step, interval in enumerate(tree.steps):
        matrix = _matrix(rotation)
        joints = np.concatenate([rotation, tree.anchor[step][None]])[parents]
        frames = _matrix(joints)
        moves = _apply(frames, tree.offsets[step])
        moves[0] = tree.origin[step]
        heads = above @ moves
        rods = _apply(matrix, tree.rods[step])
        arms = np.concatenate([heads, heads + rods / 2])[arm_ends] - heads

        # What the joints pull toward: the clip's local rotation and its own speed.
        wanted = _apply(frames, _vector(_multiply(tree.targets[step + 1], _inverse(tree.targets[step])))) / interval
        error = _vector(_multiply(_multiply(joints, tree.targets[step]), _inverse(rotation)))
        turning = _vector(_multiply(tree.anchor[step + 1], _inverse(tree.anchor[step]))) / interval
        moving = (tree.origin[step + 1] - tree.origin[step]) / interval
        if spin is None:
            spin = above @ wanted + turning  # Start with the motion the clip already has.
            carried = np.cross(spin, arms).sum(axis=1) + moving

        length = np.linalg.norm(rods, axis=1, keepdims=True)
        axis = rods / length
        along = tree.mass_kg[:, None] * tree.radius_m[:, None]**2 / 2
        across = along / 2 + tree.mass_kg[:, None] * length**2 / 12
        inertia = across[..., None] * eye + (along - across)[..., None] * axis[:, :, None] * axis[:, None, :]
        # A free rod's spin circles its own axis at this rate and keeps its energy.
        rate = (along / across - 1) * np.sum(spin * axis, axis=1, keepdims=True)
        spin = _apply(_matrix(_turn(interval * rate * axis)), spin)

        push = tree.mass_kg[:, None] * (carried - moving + interval * tree.gravity)
        momentum = np.cross(arms, push[:, None]).sum(axis=0) + _apply(inertia, spin)
        for index, part, impulse in tree.impulses.get(step, ()):
            reach = arms[index] + (every == index)[:, None] * (part - .5) * rods[index]
            momentum += np.cross(reach, impulse)

        levers = (arms * weight).reshape(size, -1)
        product = (levers.T @ levers).reshape(size, 3, size, 3)
        mass = np.einsum('kxlx->kl', product)[:, None, :, None] * eye[None, :, None, :] - product.transpose(0, 3, 2, 1)
        mass[every, :, every] += inertia
        stiff = 1e6 * np.trace(mass.reshape(3 * size, -1))
        damping = tree.kp * interval + tree.kd

        def solve(stops):
            """The joint speeds and torques of this step. A joint cannot turn along its stops."""
            factor = np.ones(size)
            for attempt in range(TORQUE_PASSES):
                # The torque on a bone is factor * (kp * error + damping * (wanted - speed)); its
                # parent gets the opposite. A stop is a damper too strong to turn.
                block = interval * ((factor * damping)[:, None, None] * eye) + stiff * stops
                system = mass.copy()
                system[every, :, every] += block
                np.add.at(system, (parents[1:], slice(None), parents[1:]), block[1:])
                system[children, :, parents[1:]] -= block[1:]
                system[parents[1:], :, children] -= block[1:]
                drive = interval * factor[:, None] * (tree.kp[:, None] * error + damping[:, None] * wanted)
                side = momentum + drive
                side[0] += block[0] @ turning
                np.subtract.at(side, parents[1:], drive[1:])
                try:
                    speed = np.linalg.solve(system.reshape(3 * size, -1), side.reshape(-1)).reshape(size, 3)
                except np.linalg.LinAlgError:
                    break
                relative = speed - np.concatenate([speed, turning[None]])[parents]
                torque = np.linalg.norm(tree.kp[:, None] * error + damping[:, None] * (wanted - relative), axis=1)
                if not np.any(factor * torque > tree.max_torque_nm):
                    return speed, float(np.max(factor * torque)), bool(np.any(factor < 1))
                weaker = np.minimum(1, TORQUE_AIM * tree.max_torque_nm / np.maximum(torque, 1e-300))
                # Joints can keep pushing each other over the limit; then only ever go down.
                factor = weaker if attempt < TORQUE_PASSES // 2 else .6 * np.minimum(factor, weaker)
            raise RigError('RAGDOLL_UNSTABLE', UNSTABLE, stage=STAGE)

        def advance(speed):
            """The rotations after this step, and how far each one must turn back to be allowed."""
            after = _multiply(_turn(interval * speed), rotation)
            after /= np.linalg.norm(after, axis=1, keepdims=True)
            _check(np.isfinite(after).all(), 'RAGDOLL_UNSTABLE', UNSTABLE)
            back = np.zeros((size, 3))
            for index in limited:
                parent = after[parents[index]] if index else tree.anchor[step + 1]
                local = _multiply(_inverse(parent), after[index])
                allowed = _multiply(parent, tree.limit(index, local))
                back[index] = _vector(_multiply(allowed, _inverse(after[index])))
                after[index] = allowed
            return after, back

        speed, torque, weakened = solve(np.zeros((size, 3, 3)))
        after, back = advance(speed)
        over = np.linalg.norm(back, axis=1, keepdims=True)
        if np.any(over > STOP_TOLERANCE_RAD):
            # A joint turned further than the rig allows. Solve again with a stop in that direction,
            # so that the rest of the hit moves the limb that carries this one.
            way = np.where(over > STOP_TOLERANCE_RAD, back / np.maximum(over, 1e-300), 0.)
            speed, torque, weakened = solve(way[:, :, None] * way[:, None, :])
            after, back = advance(speed)
        largest, saturated, rotation = max(largest, torque), saturated + weakened, after
        spin, carried = speed, moving + np.cross(speed, arms).sum(axis=1)
        if (step + 1) % stride == 0:
            result.append(rotation)
    return np.stack(result), largest, saturated


def _track(name, times, values):
    for index in range(1, len(values)):
        if values[index - 1] @ values[index] < 0:
            values[index] = -values[index]
    return dict(schema_version=1, target=name, path='rotation', interpolation='LINEAR', times=list(times),
                values=[(value / np.linalg.norm(value)).tolist() for value in values])


def bake(rig: RigAsset, clip: dict | str, config: dict, *, fps: int | None = None, identifier: str | None = None,
         solver: str = 'numpy', interpreter: str | None = None) -> dict:
    """Simulate the listed bones over one clip and return a new clip with a measured report.

    The new clip is the source with the rotation tracks of the listed bones replaced. It plays
    once, because a reaction to a hit does not repeat. Neither input is changed.
    """
    validate_contract(config)
    _check(solver in SOLVERS, 'RAGDOLL_SOLVER', 'Choose a supported solver.', expected=list(SOLVERS))
    if isinstance(clip, str):
        _check(clip in rig.clips, 'RAGDOLL_CLIP', 'The rig has no such clip.')
        clip = rig.clips[clip]
    validate_animation(rig, clip)
    fps = clip['fps'] if fps is None else fps
    maximum = rig.manifest.get('limits', DEFAULT_LIMITS)['fps']
    _check(type(fps) is int and 1 <= fps <= maximum, 'RAGDOLL_FPS', 'The frame rate is outside its range.',
           expected=[1, maximum])
    identifier = clip['id'] + '.ragdoll' if identifier is None else identifier
    _check(isinstance(identifier, str) and re.match(IDENTIFIER_PATTERN, identifier), 'RAGDOLL_ID',
           'Choose a clip ID of 1 to 128 letters, digits, dots, colons, dashes or underscores.')
    for index, item in enumerate(config['impulses']):
        _check(item['time_s'] < clip['duration'], 'RAGDOLL_IMPULSE', 'An impulse must come before the clip ends.',
               f'/impulses/{index}/time_s')
    trees, limits = _bind(rig, clip, config)

    # Cost first: nothing is evaluated for a request that is too large.
    substeps, times = config['substeps'], _key_times(clip['duration'], fps)
    settings = {item['bone']: item for item in config['bones']}
    _check(len(times) * len(settings) <= LIMITS['keys'], 'RAGDOLL_LIMIT', TOO_LARGE,
           expected=LIMITS['keys'], observed=len(times) * len(settings))
    work = (len(times) - 1) * substeps * len(settings)
    _check(work <= LIMITS['work'], 'RAGDOLL_LIMIT', 'This bake is too long. Use fewer substeps, bones or frames.',
           expected=LIMITS['work'], observed=work)
    parents = {bone['id']: bone['parent'] for bone in rig.skeleton['bones']}
    needed = dict.fromkeys(settings)
    for names in trees:
        parent = parents[names[0]]
        while parent is not None:
            needed[parent] = None
            parent = parents[parent]
    keyed = _sample(rig, clip, times, needed)
    for name in needed:
        scale = keyed[name]['scale']
        _check(np.ptp(scale, axis=1).max() <= 1e-6 * scale.max(), 'RAGDOLL_SCALE',
               'The listed bones and the bones above them need the same scale on all three axes.', name)

    run = solve_numpy
    if solver == 'pybullet':
        from physics_active_ragdoll_pybullet import Motors
        run = Motors(interpreter).solve
    tracks, largest, saturated, deviation, final = [], 0., 0, 0., 0.
    for names in trees:
        tree = Tree(rig, names, settings, limits, keyed, times, substeps, config['gravity'],
                    [item for item in config['impulses'] if item['bone'] in names])
        world, torque, limited = run(tree, substeps)
        largest, saturated = max(largest, torque), saturated + limited
        anchor = tree.anchor[::substeps]
        for index, name in enumerate(names):
            local = _multiply(_inverse(world[:, tree.parents[index]] if index else anchor), world[:, index])
            source, values = keyed[name]['rotation'], []
            for before, after in zip(source, local):
                value = slerp(before, after, settings[name]['alpha'])
                values.append(tree.limit(index, value) if tree.limits[index] else value)
            turns = [qangle(before, after) for before, after in zip(source, values)]
            deviation, final = max(deviation, *turns), max(final, turns[-1])
            tracks.append(_track(name, times, values))

    result, moved = deepcopy(clip), {(name, 'rotation') for name in settings}
    result['tracks'] = [track for track in result['tracks'] if (track['target'], track['path']) not in moved] + tracks
    source = object_hash(clip)
    result.update(id=identifier, version='1.0.0', fps=fps, loop=False, provenance=provenance(
        f'Physics-baked active ragdoll ({solver})',
        {'source-clip': source, 'active-ragdoll-config': object_hash(config), 'rig': rig_signature(rig.manifest)},
        [*clip['provenance']['ancestry'], source][-1000:]))
    validate_animation(rig, result)
    # A rig run stores the clip in this form and cannot be loaded once a file passes the limit.
    size = len(json.dumps(result, indent=2, ensure_ascii=False).encode('utf-8')) + 1
    _check(size <= MAX_JSON_BYTES, 'RAGDOLL_LIMIT', TOO_LARGE, expected=MAX_JSON_BYTES, observed=size)
    return dict(clip=result, report=dict(
        solver=solver, bones=len(settings), impulses=len(config['impulses']), frames=len(times), fps=fps,
        solver_steps=(len(times) - 1) * substeps, max_deviation_rad=deviation, final_deviation_rad=final,
        max_torque_nm=largest, torque_limited_steps=saturated))
