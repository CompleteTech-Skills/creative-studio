#!/usr/bin/env python3
"""Procedural walk, trot and tripod clips for four- and six-legged rigs.

`generate_gait` moves a rig along an XZ path, over an optional terrain height
y(x, z). Every foot gets one fixed world target per stance and travels to the
next one on a cycloid; `rig_ik.solve_ik` bends the legs to those targets. The
result is an ordinary native AnimationClip whose keys already contain the solved
legs. The finished channels are measured between keys as well: a clip whose
planted feet slip or sink into the ground is refused, never returned.

Coordinates are canonical: right-handed, +Y up, +Z forward, meters, seconds.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from rig_animation import clip_from_poses, evaluate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, atomic_json, read_json, require
from rig_ik import solve_ik
from rig_math import axis_angle, compose, decompose, qangle, qbetween, qmatrix, qmul, slerp
from rig_skeleton import evaluate_fk, neutral_pose

SIDES = ('left', 'right')
QUADRUPED = ('front', 'rear')
HEXAPOD = ('front', 'middle', 'rear')
# Fraction of a cycle at which each foot lands, the fraction it then stays
# planted, and stride, lift and cycle time in proportion to the leg.
GAITS = {
    # Rear to front along one side, then the other: 4 beats, or 6 with middle legs.
    'walk': dict(duty=.7, stride=.7, pace=3.6, lift=.13, phase={
        'rear.left': 0., 'middle.left': .125, 'front.left': .25,
        'rear.right': .5, 'middle.right': .625, 'front.right': .75}),
    # Diagonal pairs; each middle leg joins the pair of the opposite front leg.
    'trot': dict(duty=.5, stride=.9, pace=2., lift=.18, phase={
        'front.left': 0., 'middle.right': 0., 'rear.right': 0.,
        'front.right': .5, 'middle.left': .5, 'rear.left': .5}),
    # Front and rear of one side with the middle of the other: always three planted.
    'tripod': dict(duty=.5, stride=.7, pace=2.6, lift=.18, phase={
        'front.left': 0., 'middle.right': 0., 'rear.left': 0.,
        'front.right': .5, 'middle.left': .5, 'rear.right': .5}),
}
MAX_SLIP_M = .002           # planted feet, measured on the finished channels
MAX_PATH_POINTS = 10_000
MAX_COORDINATE_M = 1e5
MAX_SOLE_POINTS = 256
_EXTENSION = .98            # longest leg used; a straight knee snaps between keys
_MAX_CROUCH = .35           # of the leg height
_TERRAIN_SAMPLES = 4        # per frame of a swing
_MIN_SWING_FRAMES = 2
_UP = np.array([0., 1., 0.])


def _require(condition, message, code='GAIT_INPUT', **details):
    require(condition, code, message, stage='rig-procedural-gait', **details)


def _number(value, name, low, high):
    # Comparison alone rejects NaN and infinity, and is safe for huge integers.
    _require(isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high,
             f'{name} must be a finite number in [{low:g},{high:g}].')
    return float(value)


class _Path:
    """An XZ polyline walked at constant speed and continued straight past both ends."""

    def __init__(self, points):
        _require(isinstance(points, (list, tuple)) and 2 <= len(points) <= MAX_PATH_POINTS,
                 f'path_m must list 2 to {MAX_PATH_POINTS} [x,z] points.')
        rows = []
        for point in points:
            _require(isinstance(point, (list, tuple)) and len(point) == 2, 'Each path_m point must be [x,z] meters.')
            row = [_number(value, 'path_m', -MAX_COORDINATE_M, MAX_COORDINATE_M) for value in point]
            if not rows or math.dist(row, rows[-1]) > 1e-9:
                rows.append(row)
        _require(len(rows) >= 2, 'path_m must have a length.', 'GAIT_PATH')
        self.points = np.array(rows)
        steps = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        self.directions = steps/lengths[:, None]
        self.starts = np.concatenate(([0.], np.cumsum(lengths)))
        self.length = float(self.starts[-1])

    def at(self, distance):
        index = int(np.clip(np.searchsorted(self.starts, distance, side='right')-1, 0, len(self.directions)-1))
        return self.points[index]+self.directions[index]*(distance-self.starts[index])


class _Leg:
    def __init__(self, rig, chain, name, part, rest, children):
        self.name, self.chain, self.end, self.kind = name, chain, chain['bones'][-1], part
        points = [rest[bone][:3, 3] for bone in chain['bones']]
        self.hip, self.ankle = points[0], points[-1]
        self.reach = _EXTENSION*sum(map(math.dist, points, points[1:]))
        self.rotation = decompose(rest[self.end])['rotation']
        self.sole = _sole(rig, self.end, children)-self.ankle
        self.offset = 0             # landing frame within the cycle
        self.skeleton, self.constraints = _solver_view(rig, chain['bones'])


def _solver_view(rig, names):
    """The bones and joint limits that can influence one leg, so that each solve stays small."""
    bones, limits = {b['id']: b for b in rig.skeleton['bones']}, rig.manifest['controllers']['constraints']
    needed, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name is not None and name not in needed:
            needed.add(name)
            pending += [bones[name]['parent'], *(c['target'] for c in limits if c['bone'] == name and 'target' in c)]
    return (dict(rig.skeleton, bones=[b for b in rig.skeleton['bones'] if b['id'] in needed]),
            [c for c in limits if c['bone'] in needed])


def _sole(rig, end, children):
    """Rest vertices that move with the foot bone or its toes."""
    names, pending = set(), [end]
    while pending:
        names.add(pending[-1])
        pending.extend(children.get(pending.pop(), ()))
    found = []
    for mesh in rig.geometry.meshes:
        skin = rig.weights.get(mesh.id)
        if skin is None:
            continue
        joints = np.array([joint in names for joint in skin.joints])
        found.append(mesh.positions[(np.asarray(skin.weights)*joints[np.asarray(skin.indices)]).sum(axis=1) > .5])
    points = np.concatenate(found) if found else np.empty((0, 3))
    _require(len(points), 'A foot has no skinned vertices to stand on.', 'GAIT_RIG', asset=end,
             correction='Bind the mesh with skin weights before generating a gait.')
    if len(points) > MAX_SOLE_POINTS:
        # Keep what can touch the ground first when the foot tilts up to 75 degrees.
        tilt, turn = np.meshgrid(np.radians(np.arange(0, 76, 5)), np.radians(np.arange(0, 360, 22.5)))
        down = np.stack((np.sin(tilt)*np.cos(turn), -np.cos(tilt), np.sin(tilt)*np.sin(turn)), axis=-1).reshape(-1, 3)
        points = points[np.unique(np.argmax(points @ down.T, axis=0))]
    return points


def _legs(rig, gait):
    """The limb chains ending in a paw or foot, found by role: paw.front.left and so on."""
    skeleton, controllers = rig.skeleton, rig.manifest['controllers']
    _require(skeleton is not None and controllers['ik'], 'The rig has no IK leg chains.', 'GAIT_RIG')
    bones, rest, children = {b['id']: b for b in skeleton['bones']}, evaluate_fk(skeleton), {}
    for bone in skeleton['bones']:
        children.setdefault(bone['parent'], []).append(bone['id'])
    legs = {}
    for chain in controllers['ik']:
        part, _, name = bones[chain['bones'][-1]]['role'].partition('.')
        if part in ('paw', 'foot') and name in GAITS['walk']['phase']:
            _require(name not in legs, 'Two IK chains control the same leg.', 'GAIT_RIG', asset=name)
            legs[name] = _Leg(rig, chain, name, part, rest, children)
    rows = HEXAPOD if any(name.startswith('middle') for name in legs) else QUADRUPED
    expected = {f'{row}.{side}' for row in (HEXAPOD if gait == 'tripod' else rows) for side in SIDES}
    _require(set(legs) == expected, 'The rig does not have the legs this gait needs.', 'GAIT_RIG',
             expected=sorted(expected), observed=sorted(legs),
             correction='Use a quadruped or winged-creature rig; tripod needs six legs.')
    result = [legs[name] for name in sorted(legs)]
    _require(np.mean([leg.ankle[2] for leg in result if 'front' in leg.name])
             > np.mean([leg.ankle[2] for leg in result if 'rear' in leg.name]),
             'The rig must face +Z: its front feet are not ahead of its rear feet.', 'GAIT_RIG')
    # Everything below the lowest shared ancestor of the legs tilts and crouches as one body.
    def ancestors(name):
        while name is not None:
            yield name
            name = bones[name]['parent']
    shared = set.intersection(*(set(ancestors(bones[leg.chain['bones'][0]]['parent'])) for leg in result))
    body = next(name for name in ancestors(result[0].chain['bones'][0]) if name in shared)
    return result, rest, body


def _ground(terrain):
    """Height query as a plain function; None is the flat ground y = 0."""
    if terrain is None:
        return lambda x, z: 0.
    sample = getattr(terrain, 'sample', None)
    _require(callable(sample) or callable(terrain), 'terrain must be a function y(x, z) or a Heightfield.')

    def height(x, z):
        x, z = float(x), float(z)
        try:
            value = sample(x, z)['height'] if callable(sample) else terrain(x, z)
        except ValueError as exc:
            raise RigError('GAIT_TERRAIN', 'The terrain has no height where a foot goes: '+str(exc),
                           stage='rig-procedural-gait', observed=[x, z],
                           correction='Extend the terrain one stride and one body length past both path ends.') from exc
        _require(isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= MAX_COORDINATE_M,
                 'The terrain height is not a finite number.', 'GAIT_TERRAIN', observed=[x, z])
        return float(value)
    return height


class _Stepper:
    """Exact foot and body placement at any frame number, whole or between two frames."""

    def __init__(self, legs, rest, root, body, path, ground, advance, cycle, stance, lift):
        self.legs, self.rest, self.root, self.body, self.path, self.ground = legs, rest, root, body, path, ground
        self.advance, self.cycle, self.stance, self.lift = advance, cycle, stance, lift    # meters, frames, frames, meters
        self.skin = self.crouch = 0.
        # The path is that of the root bone, projected on the ground the feet rest on.
        base = min(float((leg.sole+leg.ankle)[:, 1].min()) for leg in legs)
        self.origin = np.array([rest[root][0, 3], base, rest[root][2, 3]])
        self.center = np.mean([leg.hip for leg in legs], axis=0)
        offsets = np.array([leg.ankle-self.origin for leg in legs])
        self.half = np.ptp(offsets[:, 2])/2
        self.plane = np.linalg.pinv(np.column_stack((np.ones(len(legs)), offsets[:, 0], offsets[:, 2])))
        self.plants, self.arcs = {}, {}

    def heading(self, distance):
        """Path position, and the turn that keeps both hips and shoulders near the path."""
        x, z = self.path.at(distance+self.half)-self.path.at(distance-self.half)
        _require(math.hypot(x, z) > .5*self.half, 'The path doubles back within one body length.', 'GAIT_PATH',
                 observed=self.path.at(distance).tolist(), correction='Widen the turn.')
        px, pz = self.path.at(distance)
        return np.array([px, 0., pz]), axis_angle(_UP, math.atan2(x, z))

    def rest_height(self, leg, x, z, rotation):
        """Lowest ankle height at which no point of the foot is below the ground."""
        return max(self.ground(x+dx, z+dz)-dy for dx, dy, dz in (leg.sole @ qmatrix(rotation).T).tolist())

    def plant(self, leg, step):
        """The fixed ankle position and foot turn of one stance."""
        key = leg.name, step
        if key not in self.plants:
            # Halfway through its stance the foot is straight below its rest place on the body.
            position, turn = self.heading(self.advance*(step*self.cycle+leg.offset+self.stance/2))
            x, _, z = position+qmatrix(turn) @ (leg.ankle-self.origin)
            size = max(float(np.ptp(leg.sole[:, 2]))/2, 1e-3)
            slope = [(self.ground(x+dx, z+dz)-self.ground(x-dx, z-dz))/(2*size) for dx, dz in ((size, 0.), (0., size))]
            rotation = qmul(qbetween(_UP, [-slope[0], 1., -slope[1]]), turn)
            self.plants[key] = np.array([x, self.rest_height(leg, x, z, rotation), z]), rotation
        return self.plants[key]

    def arc(self, leg, step):
        """Travel (0 to 1) and ankle height at each frame of the swing after one stance."""
        key = leg.name, step
        if key in self.arcs:
            return self.arcs[key]
        (start, first), (end, last) = self.plant(leg, step), self.plant(leg, step+1)
        frames = self.cycle-self.stance

        def lowest(s):
            x, _, z = start+(end-start)*s
            return self.rest_height(leg, x, z, slerp(first, last, s))

        def cycloid(u):
            return u-math.sin(math.tau*u)/math.tau
        travel = [cycloid(j/frames) for j in range(frames+1)]
        heights = [float(start[1]+(end[1]-start[1])*s) for s in travel]
        if any(abs(lowest(s)-start[1]-(end[1]-start[1])*s) > 1e-6 for s in np.linspace(0, 1, _TERRAIN_SAMPLES*frames+1)):
            # Uneven ground: lift straight up in the first frame, down in the last one, and be
            # at both ends of every frame above all the ground crossed in it. Then so is the
            # line between them, even over the edge of a step.
            if frames > 2:
                travel = [0., *(cycloid(j/(frames-2)) for j in range(frames-1)), 1.]
            peaks = [max(map(lowest, np.linspace(a, b, _TERRAIN_SAMPLES+1))) for a, b in zip(travel, travel[1:])]
            heights[1:-1] = map(max, peaks, peaks[1:])
            # Rise and fall like a string pulled tight over those heights.
            hull = []
            for point in enumerate(heights):
                while len(hull) > 1 and ((hull[-1][1]-hull[-2][1])*(point[0]-hull[-2][0])
                                         <= (point[1]-hull[-2][1])*(hull[-1][0]-hull[-2][0])):
                    hull.pop()
                hull.append(point)
            heights = np.interp(range(frames+1), *zip(*hull)).tolist()
        self.arcs[key] = [(s, y+self.lift*(1-math.cos(math.tau*j/frames))/2)
                          for j, (s, y) in enumerate(zip(travel, heights))]
        return self.arcs[key]

    def foot(self, leg, frame):
        """Ankle target, foot turn, the stance it belongs to or None, and the ground height felt by the body.

        Between two frames only a planted foot has a target.
        """
        step, part = divmod(frame-leg.offset, self.cycle)
        first = self.plant(leg, step)
        level = first[0][1]-(leg.ankle[1]-self.origin[1])
        if part <= self.stance:
            return first[0]+_UP*self.skin, first[1], step, level
        if part != int(part):
            return None, None, None, None
        s, height = self.arc(leg, step)[int(part)-self.stance]
        target, last = self.plant(leg, step+1)
        x, y, z = first[0]+(target-first[0])*s
        return np.array([x, height+self.skin, z]), slerp(first[1], last, s), None, level+y-first[0][1]

    def carry(self, frame, feet):
        """Rest-to-world motions of the root and of the body, before crouching."""
        position, turn = self.heading(self.advance*frame)
        # The plane through the ground under all feet carries the body; it moves smoothly over steps.
        height, across, along = self.plane @ [foot[3] for foot in feet]
        root = compose(position+_UP*height, turn) @ compose(-self.origin)
        tilt = qbetween(_UP, [-across, 1., -along])
        x, y, z = self.center-self.origin
        center = position+qmatrix(turn) @ [x, 0., z]+_UP*(height+across*x+along*z+y)
        return root, compose(center, qmul(turn, tilt)) @ compose(-self.center)

    def fit_crouch(self, frames):
        """The least constant drop of the body that brings every foot within reach."""
        worst = 0.
        for frame in range(frames+1):
            feet = [self.foot(leg, frame) for leg in self.legs]
            _, body = self.carry(frame, feet)
            for leg, foot in zip(self.legs, feet):
                across, up, along = (body @ [*leg.hip, 1.])[:3]-foot[0]
                spare = leg.reach**2-across**2-along**2
                needed = up-math.sqrt(spare) if spare > 0 else math.inf
                _require(needed <= _MAX_CROUCH*(self.center[1]-self.origin[1]),
                         'A leg cannot reach its footholds.', 'GAIT_REACH', asset=leg.name,
                         observed=dict(frame=frame, stride_m=round(self.advance*self.cycle, 4)),
                         correction='Take shorter strides with a lower cycle_s, or choose a wider turn or gentler terrain.')
                worst = max(worst, needed)
        self.crouch = float(worst)

    def pose(self, rig, frame):
        skeleton, pose = rig.skeleton, neutral_pose(rig.skeleton, 'gait')
        feet = [self.foot(leg, frame) for leg in self.legs]
        root, body = self.carry(frame, feet)
        body = compose(-self.crouch*_UP) @ body
        pose['bones'][self.root] = decompose((body if self.body == self.root else root) @ self.rest[self.root])
        if self.body != self.root:
            parent = next(b['parent'] for b in skeleton['bones'] if b['id'] == self.body)
            pose['bones'][self.body] = decompose(
                np.linalg.inv(root @ self.rest[parent]) @ body @ self.rest[self.body])
        carried = dict(pose, bones=dict(pose['bones']))
        for leg, (target, rotation, _, _) in zip(self.legs, feet):
            # The knee's pole travels with the body, or the knee would flip once the body passes it.
            result = solve_ik(leg.skeleton, carried, leg.chain, target, constraints=leg.constraints,
                              pole=(body @ [*leg.chain['pole'], 1.])[:3], orientation=qmul(rotation, leg.rotation))
            _require(result.converged, 'A leg could not be bent to its foot target.', 'GAIT_REACH', asset=leg.name,
                     observed=dict(frame=frame, residual_m=result.residual_m,
                                   orientation_residual_rad=result.orientation_residual_rad),
                     correction='Take shorter strides, or check the joint limits of this leg.')
            pose['bones'].update(result.pose['bones'])
        return pose


def _schedule(stepper, times, loop):
    """Landing and lift-off events, and every stance as (leg, step, first frame, last frame)."""
    last, events, stances = len(times)-1, [], []
    for leg in stepper.legs:
        for step in range(-2, last//stepper.cycle+1):
            land = step*stepper.cycle+leg.offset
            leave = land+stepper.stance
            for frame, kind in ((land, 'foot_contact'), (leave, 'foot_release')):
                # A loop plays its last instant as the first one of the next round.
                if 0 <= frame < last or frame == last and not loop:
                    events.append(dict(schema_version=1, time=times[frame], type=kind, target=leg.end))
            if max(land, 0) < min(leave, last):
                stances.append((leg, step, max(land, 0), min(leave, last)))
    return sorted(events, key=lambda e: (e['time'], e['type'], e['target'])), stances


def _measure(rig, clip, stepper, times):
    """Slip and ground clearance of the finished channels between keys."""
    slip, clearance = 0., math.inf
    for frame, (before, after) in enumerate(zip(times, times[1:])):
        for part in (.25, .5, .75):
            pose = evaluate_animation(rig, clip, before+part*(after-before), contacts=False, _validated=True)['pose']
            world = evaluate_fk(rig.skeleton, pose)
            for leg in stepper.legs:
                ankle = world[leg.end][:3, 3]
                foot = world[leg.end][:3, :3] @ np.linalg.inv(stepper.rest[leg.end][:3, :3])
                clearance = min(clearance, min(y-stepper.ground(x, z) for x, y, z in (leg.sole @ foot.T+ankle).tolist()))
                target, _, step, _ = stepper.foot(leg, frame+part)
                if step is not None:
                    slip = max(slip, math.dist(ankle, target))
    return slip, clearance


def generate_gait(rig, identifier, path_m, *, gait='walk', terrain=None, speed_mps=None, cycle_s=None,
                  duty=None, lift_m=None, fps=24, loop=False) -> dict:
    """One clip that walks the root bone along `path_m`, a list of [x,z] points.

    `terrain` is a function y(x, z) or a `scene3d_terrain.Heightfield`; the default
    is flat ground at y = 0. Speed, cycle time, stance fraction (`duty`) and foot
    lift default to values in proportion to the leg. Speed, cycle and stance are then
    rounded to whole frames, and for a `loop` to whole cycles; `metrics` has the values
    used. A `loop` needs a straight path on level or evenly sloping ground.

    Returns `clip` (AnimationClip), `contacts` (ContactTarget records of every
    stance) and `metrics`. The clip itself lists no contacts: they would re-solve
    the legs around knee poles that stay behind at the start of the path.
    """
    _require(isinstance(gait, str) and gait in GAITS, 'gait must be walk, trot or tripod.', observed=str(gait)[:64])
    _require(type(loop) is bool, 'loop must be true or false.')
    limits = rig.manifest.get('limits', DEFAULT_LIMITS)
    _require(type(fps) is int and 1 <= fps <= limits['fps'], f"fps must be a whole number from 1 to {limits['fps']}.")
    preset, path, ground = GAITS[gait], _Path(path_m), _ground(terrain)
    legs, rest, body = _legs(rig, gait)
    height = float(np.mean([leg.hip[1]-leg.ankle[1] for leg in legs]))
    _require(height > 1e-4, 'The hips must be above the feet in the rest pose.', 'GAIT_RIG')
    natural, stride = preset['pace']*math.sqrt(height/9.81), preset['stride']*height
    if speed_mps is None:
        speed_mps = stride/(natural if cycle_s is None else _number(cycle_s, 'cycle_s', .05, 60))
    speed = _number(speed_mps, 'speed_mps', 1e-4, 100)
    if cycle_s is None:
        # Slower than natural means shorter and slower steps; faster only means quicker ones.
        ratio = stride/natural/speed
        cycle_s = min(max(natural*(math.sqrt(ratio) if ratio > 1 else ratio), .05), 60)
    cycle = _number(cycle_s, 'cycle_s', .05, 60)
    duty = _number(preset['duty'] if duty is None else duty, 'duty', .2, .9)
    lift = _number(preset['lift']*height if lift_m is None else lift_m, 'lift_m', 1e-4, 10)
    # Whole frames for the clip, the cycle and every landing: exports resample clips
    # at their frame rate, and a landing between two frames would be cut off.
    frames = round(min(path.length/speed, 2*limits['duration'])*fps)
    _require(frames >= 1, 'The path is shorter than one frame of motion.', 'GAIT_PATH')
    period = round(cycle*fps)
    if loop:
        rounds = max(1, round(frames/max(1, period)))
        period = round(frames/rounds)
        frames = period*rounds
    stance = max(1, round(duty*period))
    _require(period-stance >= _MIN_SWING_FRAMES, 'One step takes too few frames.', 'GAIT_LIMIT',
             observed=dict(cycle_frames=period, stance_frames=stance), correction='Raise fps or cycle_s, or lower duty.')
    duration = frames/fps
    if math.ceil(duration*fps) > frames:            # rounding up would add a frame to an export
        duration = math.nextafter(duration, 0)
    _require(duration <= limits['duration'], 'The path takes longer than a clip may last.', 'GAIT_LIMIT',
             expected=limits['duration'], observed=path.length/speed, correction='Split the path or raise speed_mps.')
    _require((frames+1)*(3*len(legs)+4) <= limits['keyframes'], 'The clip needs too many keys.', 'GAIT_LIMIT',
             expected=limits['keyframes'], correction='Split the path or lower fps.')
    for leg in legs:
        leg.offset = round(preset['phase'][leg.name]*period)
    stepper = _Stepper(legs, rest, rig.skeleton['root'], body, path, ground, path.length/frames, period, stance, lift)
    times = np.linspace(0, duration, frames+1).tolist()
    events, stances = _schedule(stepper, times, loop)
    # Channels turn joints evenly between keys, so a planted foot sags a hair below
    # its target there. Raise the feet by that much to keep them out of the ground.
    stepper.skin = min(stepper.advance**2/(2*min(leg.reach for leg in legs)), MAX_SLIP_M/2)
    for _ in range(3):
        stepper.fit_crouch(frames)
        poses = [stepper.pose(rig, frame) for frame in range(frames+1)]
        clip = clip_from_poses(rig, identifier, times, poses, fps=fps, loop=loop, events=events)
        clip['provenance']['operation'] = f'Procedural {gait} gait'
        slip, clearance = _measure(rig, clip, stepper, times)
        missing = .05*stepper.skin-clearance        # the lowest point may lie in between
        if missing <= 0 or stepper.skin+1.1*missing > MAX_SLIP_M:
            break
        stepper.skin += 1.1*missing
    _require(slip <= MAX_SLIP_M, 'Planted feet slip between keys.', 'GAIT_SLIP', expected=MAX_SLIP_M, observed=slip,
             correction='Raise fps, lower speed_mps or widen sharp turns.')
    _require(clearance >= 0, 'A foot sinks into the ground between keys.', 'GAIT_GROUND', expected=0., observed=clearance,
             correction='Raise fps or lift_m, or smooth the terrain.')
    if loop:
        first, last = ({b: (v['rotation'], v.get('translation')) for b, v in p['bones'].items() if b != rig.skeleton['root']}
                       for p in (poses[0], poses[-1]))
        root = [p['bones'][rig.skeleton['root']]['rotation'] for p in (poses[0], poses[-1])]
        gap = max(qangle(*root), *(qangle(first[b][0], last[b][0]) for b in first),
                  *(math.dist(first[b][1], last[b][1]) for b in first if first[b][1] is not None))
        _require(gap <= 1e-5, 'This path or terrain does not end the way it begins, so the clip cannot loop.', 'GAIT_LOOP',
                 observed=gap, correction='Use a straight path on level or evenly sloping ground, or loop=False.')
    contacts = []
    for leg, step, start, end in stances:
        target, rotation = stepper.plant(leg, step)
        contacts.append(dict(schema_version=1, id=f'{leg.name}-{step+2}', chain=leg.chain['id'],
                             start=times[start], end=times[end],
                             target=(target+_UP*stepper.skin).tolist(), kind=leg.kind,
                             orientation=qmul(rotation, leg.rotation).tolist()))
    return dict(clip=clip, contacts=contacts, metrics=dict(
        gait=gait, legs=len(legs), duration_s=duration, speed_mps=path.length/duration, cycle_s=period/fps,
        duty=stance/period, lift_m=lift,
        crouch_m=stepper.crouch, foot_gap_m=stepper.skin, max_stance_slip_m=slip, min_ground_clearance_m=clearance))


REQUEST_KEYS = {'id', 'path_m', 'gait', 'terrain', 'speed_mps', 'cycle_s', 'duty', 'lift_m', 'fps', 'loop'}


def _run(args):
    from rig_models import load_rig
    request = read_json(args.request)
    _require(isinstance(request, dict) and {'id', 'path_m'} <= set(request) <= REQUEST_KEYS,
             'The request needs id and path_m and accepts only: '+', '.join(sorted(REQUEST_KEYS))+'.')
    options = {key: value for key, value in request.items() if key not in ('id', 'path_m')}
    if options.get('terrain') is not None:
        from scene3d_terrain import Heightfield
        grid = options['terrain']
        _require(isinstance(grid, dict) and set(grid) == {'width_m', 'depth_m', 'heights_m'}
                 and isinstance(grid['heights_m'], list), 'terrain needs exactly width_m, depth_m and heights_m rows.')
        options['terrain'] = Heightfield(grid['width_m'], grid['depth_m'], len(grid['heights_m']),
                                         elevation=10000, heights=grid['heights_m'])
    result = generate_gait(load_rig(args.run_dir), request['id'], request['path_m'], **options)
    atomic_json(args.destination, result['clip'])
    return dict(ok=True, clip=result['clip']['id'], events=len(result['clip']['events']), metrics=result['metrics'])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Write a procedural gait clip; store it with rig.py animate --file.')
    parser.add_argument('--run-dir', required=True, help='A rigged run with skin weights.')
    parser.add_argument('--request', required=True, help='JSON: id, path_m and the optional settings.')
    parser.add_argument('--destination', required=True, help='Where to write the clip JSON.')
    try:
        print(json.dumps(_run(parser.parse_args(argv)), indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2, default=str), file=sys.stderr)
    except OSError as exc:
        print(json.dumps(dict(ok=False, error=dict(code='GAIT_IO', message=str(exc))), indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
