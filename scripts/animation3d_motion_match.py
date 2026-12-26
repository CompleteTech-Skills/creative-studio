"""Pose-database motion matching and inertialized transitions between rig clips.

`index_motions` describes every playable frame of a set of native rig clips by a
short feature vector: pelvis velocity, foot positions and velocities relative to the
pelvis, and where the character will be 0.2 s and 0.4 s later. `find_match` returns
the frame that best continues a current pose along a wanted trajectory, and
`transition_clip` joins the two clips without a step in position or in velocity.

Features are measured in the character's ground frame: +Y up, with the root bone's XZ
position as origin and its heading as +Z. Units are meters, seconds and radians.
"""
from __future__ import annotations

import cmath
from copy import deepcopy
import math

import numpy as np

from rig_animation import clip_from_poses, evaluate_animation, validate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_errors import object_hash, require, timestamp
from rig_math import qinverse, qmul, swing_twist
from rig_skeleton import evaluate_fk, neutral_pose

HORIZONS_S = (.2, .4)
MAX_FRAMES = 10_000             # indexed frames over all clips
MAX_EVENTS = 10_000
MIN_BLEND_S, MAX_BLEND_S = .1, .4
GROUPS = ('pelvis_velocity', 'foot_position', 'foot_velocity', 'trajectory_position', 'trajectory_facing')
_POSE_GROUPS = GROUPS[:3]
# The wish picks the clip and the pose picks the frame in it. With equal weights a character
# at rest would stay there: its three pose groups all agree with standing still.
DEFAULT_WEIGHTS = dict(pelvis_velocity=1., foot_position=1., foot_velocity=1., trajectory_position=10., trajectory_facing=10.)
_MICRO_S = 2.5e-4               # step for one-sided velocities at the switch
_EPSILON = 1e-9


def _require(condition, message, code='MOTION_INPUT', **details):
    require(condition, code, message, stage='motion-match', **details)


def _number(value, name, low, high):
    # Comparison alone rejects NaN and infinity, and is safe for huge integers.
    _require(isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high,
             f'{name} must be a finite number in [{low:g},{high:g}].')
    return float(value)


# Ground frames -------------------------------------------------------------
# A ground frame is (z + ix, yaw): turning by yaw about +Y multiplies z + ix by e^(i yaw).

def _compose(a, b):
    return a[0]+cmath.exp(1j*a[1])*b[0], a[1]+b[1]


def _relative(a, b):
    """Frame b seen from frame a, turned the shorter way."""
    return cmath.exp(-1j*a[1])*(b[0]-a[0]), math.remainder(b[1]-a[1], math.tau)


def _power(frame, count):
    if count < 0:
        frame, count = _relative(frame, (0j, 0.)), -count
    result = (0j, 0.)
    while count:
        if count & 1:
            result = _compose(result, frame)
        frame, count = _compose(frame, frame), count >> 1
    return result


def _yaw_quaternion(yaw):
    return np.array([0., math.sin(yaw/2), 0., math.cos(yaw/2)])


# Rotation vectors, vectorized over bones -----------------------------------

def _log(q):
    q = np.where(q[:, 3:] < 0, -q, q)
    sine = np.linalg.norm(q[:, :3], axis=1, keepdims=True)
    # sin(x)/x stays usable down to zero, unlike dividing by a vanished sine.
    half = np.arctan2(sine, q[:, 3:])
    return 2*q[:, :3]/np.sinc(half/math.pi)


def _exp(vectors):
    half = np.linalg.norm(vectors, axis=1, keepdims=True)/2
    return np.hstack((vectors/2*np.sinc(half/math.pi), np.cos(half)))


def _multiply(a, b):
    return qmul(a.T, b.T).T


def _conjugate(q):
    return q*[-1, -1, -1, 1]


def _rate_from_angular(x, omega):
    """d/dt of rotation vector x while exp(x) turns at world rate omega (inverse left Jacobian)."""
    square = (x*x).sum(axis=1, keepdims=True)
    half = np.sqrt(square)/2
    small = half < 1e-3
    safe = np.where(small, 1., half)
    factor = np.where(small, 1/12, (1-safe/np.tan(safe))/np.where(small, 1., square))
    turned = np.cross(x, omega)
    return omega-turned/2+factor*np.cross(x, turned)


# One clip on an endless time axis ------------------------------------------

class _Pose:
    """Root-relative channels: `q` per bone, and everything that blends linearly in `v`."""
    __slots__ = ('ground', 'v', 'q')

    def __init__(self, ground, v, q):
        self.ground, self.v, self.q = ground, v, q


class _Motion:
    def __init__(self, rig, clip):
        validate_animation(rig, clip)
        name = clip['id']
        _require(clip['root_motion'] == 'embedded', 'An in-place clip has no trajectory to match.', 'MOTION_IN_PLACE',
                 asset=name, correction='Author the root travel into the clip and mark it embedded.')
        self.rig, self.clip, self.duration = rig, deepcopy(clip), float(clip['duration'])
        self.loop, self.fps = clip['loop'], clip['fps']
        _require(self.duration*self.fps >= 2-_EPSILON, 'A clip needs at least two frame intervals.', 'MOTION_TOO_SHORT', asset=name)
        bones = rig.skeleton['bones']
        self.names = [bone['id'] for bone in bones]
        self.index = {bone: i for i, bone in enumerate(self.names)}
        self.root = self.index[rig.skeleton['root']]
        self.rest = [np.array([bone['rest'][path] for bone in bones], dtype=float) for path in ('translation', 'rotation', 'scale')]
        self.morphs = [(mesh.id, name, mesh.morph_defaults.get(name, 0.)) for mesh in rig.geometry.meshes for name in mesh.morphs]
        chains = {chain['id']: chain['bones'] for chain in rig.manifest.get('controllers', {}).get('ik', [])}
        self._contacts_move_root = any(rig.skeleton['root'] in chains[contact['chain']] for contact in clip['contacts'])
        self.cycle, self.climb = (0j, 0.), 0.
        if self.loop:
            first, last = self._evaluate(0.), self._evaluate(self.duration)
            # The step that carries the first ground frame onto the last one.
            self.cycle = _compose(last.ground, _relative(first.ground, (0j, 0.)))
            self.cycle = self.cycle[0], math.remainder(self.cycle[1], math.tau)
            self.climb = last.v[3*self.root+1]-first.v[3*self.root+1]

    def _evaluate(self, time, contacts=True):
        pose = evaluate_animation(self.rig, self.clip, time, contacts=contacts, _validated=True)['pose']
        translation, rotation, scale = (part.copy() for part in self.rest)
        for name, values in pose['bones'].items():
            i = self.index[name]
            for path, part in (('translation', translation), ('rotation', rotation), ('scale', scale)):
                if path in values:
                    part[i] = values[path]
        rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
        # Heading is the turn about +Y since the rest pose, whatever way the root bone points.
        twist = swing_twist(qmul(rotation[self.root], qinverse(self.rest[1][self.root])))[1]
        yaw = math.remainder(2*math.atan2(twist[1], twist[3]), math.tau)
        x, height, z = translation[self.root]
        translation[self.root] = 0., height, 0.
        rotation[self.root] = qmul(_yaw_quaternion(-yaw), rotation[self.root])
        weights = [pose['morphs'].get(mesh, {}).get(name, default) for mesh, name, default in self.morphs]
        # Logarithms keep a blended scale positive.
        return _Pose((complex(z, x), yaw), np.concatenate((translation.ravel(), np.log(scale).ravel(), weights)), rotation)

    def ground(self, time):
        """Only the ground frame, without solving limb contacts that cannot change it."""
        return self.sample(time, contacts=self._contacts_move_root).ground

    def sample(self, time, contacts=True):
        """The pose at any time: a loop repeats and keeps traveling, any other clip holds its ends."""
        if not self.loop:
            return self._evaluate(min(max(time, 0.), self.duration), contacts)
        count = math.floor(time/self.duration+_EPSILON)
        result = self._evaluate(min(max(time-count*self.duration, 0.), self.duration), contacts)
        if count:
            result.ground = _compose(_power(self.cycle, count), result.ground)
            result.v[3*self.root+1] += count*self.climb
        return result

    def velocity(self, time, side):
        """Ground velocity, linear rates and angular rates just before (-1) or after (+1) a time."""
        if not self.loop and time < 2*_MICRO_S:
            side = 1                                # nothing comes before the first key
        points = [self.sample(time+side*k*_MICRO_S) for k in range(3)]
        steps = []
        for a, b in zip(points, points[1:]):
            a, b = (a, b) if side > 0 else (b, a)
            move, turn = _relative(a.ground, b.ground)
            steps.append((np.array([[move.real, move.imag, turn]]), (b.v-a.v)[:, None], _log(_multiply(b.q, _conjugate(a.q)))))
        # The slower of two adjacent steps, so a contact or STEP key at this very moment is not read as speed.
        slower = [np.where((np.linalg.norm(a, axis=1) <= np.linalg.norm(b, axis=1))[:, None], a, b)/_MICRO_S for a, b in zip(*steps)]
        return slower[0][0], slower[1][:, 0], slower[2]

    def pose(self, ground, v, q):
        """A native pose with this ground frame under the root-relative channels."""
        count = len(self.names)
        translation, scale = v[:3*count].reshape(-1, 3).copy(), np.exp(v[3*count:6*count]).reshape(-1, 3)
        translation[self.root, ::2] = ground[0].imag, ground[0].real
        q = q/np.linalg.norm(q, axis=1, keepdims=True)
        q[self.root] = qmul(_yaw_quaternion(ground[1]), q[self.root])
        result = neutral_pose(self.rig.skeleton, 'transition')
        for i, name in enumerate(self.names):
            result['bones'][name] = dict(translation=translation[i].tolist(), rotation=q[i].tolist(), scale=scale[i].tolist())
        for (mesh, name, _), weight in zip(self.morphs, v[6*count:]):
            result['morphs'].setdefault(mesh, {})[name] = min(max(float(weight), -2.), 2.)
        return result


# Features ------------------------------------------------------------------

def _trajectory_features(targets):
    positions = [value for x, z, _ in targets for value in (x, z)]
    facings = [value for _, _, yaw in targets for value in (math.sin(yaw), math.cos(yaw))]
    return np.array(positions), np.array(facings)


class MotionDatabase:
    """Features of every entry frame of some clips. Build it with `index_motions`."""

    def __init__(self, rig, clip_ids, pelvis, feet):
        self.rig, self.pelvis, self.feet = rig, pelvis, feet
        bones = {bone['id']: bone for bone in rig.skeleton['bones']}
        needed = set()
        for name in (pelvis, *feet):
            while name is not None and name not in needed:
                needed.add(name)
                name = bones[name]['parent']
        # Forward kinematics of the pelvis and feet needs only their ancestors.
        self._skeleton = dict(rig.skeleton, bones=[bone for bone in rig.skeleton['bones'] if bone['id'] in needed])
        self._motions = {name: _Motion(rig, rig.clips[name]) for name in sorted(clip_ids)}
        times = {}
        for name, motion in self._motions.items():
            # A clip that ends can only be entered while a whole horizon of it is left to play.
            span = motion.duration-_EPSILON if motion.loop else motion.duration-HORIZONS_S[-1]+_EPSILON
            _require(span >= 0, f'A clip that does not loop must last at least {HORIZONS_S[-1]} s.', 'MOTION_TOO_SHORT', asset=name)
            times[name] = math.floor(span*motion.fps)+1
        total = sum(times.values())
        _require(total <= MAX_FRAMES, 'The clips have too many frames to index.', 'MOTION_LIMIT', expected=MAX_FRAMES, observed=total)
        self.entries = [(name, frame) for name, count in times.items() for frame in range(count)]
        rows = []
        for name, motion in self._motions.items():
            cache = {}
            rows.extend(self._features(motion, frame/motion.fps, cache) for frame in range(times[name]))
        self._values = {group: np.array([row[group] for row in rows]) for group in GROUPS}
        # Each group counts by how much it varies in this set. The floors, relative to the
        # character's size, stop rounding noise in a group that never varies from deciding.
        heads = np.array([bone['head'] for bone in rig.skeleton['bones']])
        size = max(float(np.ptp(heads, axis=0).max()), 1e-6)
        floors = dict(pelvis_velocity=.02*size, foot_position=.005*size, foot_velocity=.02*size,
                      trajectory_position=.005*size, trajectory_facing=.02)
        self._scales = {group: max(float(np.sqrt(np.var(values, axis=0).mean())), floors[group]) for group, values in self._values.items()}

    def motion(self, clip):
        """The indexed copy of a clip, or a new one for a clip that was not indexed."""
        if isinstance(clip, str):
            if clip in self._motions:
                return self._motions[clip]
            _require(clip in self.rig.clips, 'The rig has no such clip.', 'MOTION_CLIP', asset=clip[:128])
            clip = self.rig.clips[clip]
        _require(isinstance(clip, dict), 'A clip must be a clip ID or a native rig clip.')
        return _Motion(self.rig, clip)

    def _joints(self, motion, time):
        """The ground frame at a time, with pelvis and foot positions seen from it."""
        sample = motion.sample(time)
        pose = motion.pose((0j, 0.), sample.v, sample.q)
        world = evaluate_fk(self._skeleton, dict(bones={bone['id']: pose['bones'][bone['id']] for bone in self._skeleton['bones']}))
        return sample.ground, np.array([world[name][:3, 3] for name in (self.pelvis, *self.feet)])

    def _features(self, motion, time, cache=None):
        cache = {} if cache is None else cache

        def joints(moment):
            key = round(moment, 9)
            if key not in cache:
                cache[key] = self._joints(motion, moment)
            return cache[key]
        step = 1/motion.fps
        before, after = time-step, time+step
        if not motion.loop:
            before, after = max(before, 0.), min(after, motion.duration)
        now, span = joints(time)[0], after-before

        def pelvis(moment):
            ground, (place, *_) = joints(moment)
            spot = _compose(_relative(now, ground), (complex(place[2], place[0]), 0.))[0]
            return np.array([spot.imag, place[1], spot.real])

        def feet(moment):
            points = joints(moment)[1]
            return (points[1:]-points[0]).ravel()
        targets = []
        for horizon in HORIZONS_S:
            move, yaw = _relative(now, motion.ground(time+horizon))
            targets.append((move.imag, move.real, yaw))
        position, facing = _trajectory_features(targets)
        result = dict(pelvis_velocity=(pelvis(after)-pelvis(before))/span, foot_position=feet(time),
                      foot_velocity=(feet(after)-feet(before))/span, trajectory_position=position, trajectory_facing=facing)
        for key in [key for key in cache if key < before-_EPSILON]:
            del cache[key]
        return result


def _by_role(rig, prefixes):
    return [bone['id'] for bone in rig.skeleton['bones'] if any(bone['role'] == p or bone['role'].startswith(p+'.') for p in prefixes)]


def index_motions(rig, clip_ids, *, pelvis=None, feet=None):
    """Index clips of one rig for `find_match`.

    `clip_ids` names 1..64 clips in `rig.clips` with embedded root motion. A clip made
    for another rig or skeleton version is refused: retarget it first. The pelvis and the
    feet are found by their roles (`pelvis`, `foot.*`, `paw.*`); name bones to override
    them. The clips are copied, so index again after changing one.
    """
    _require(isinstance(clip_ids, (list, tuple)) and 1 <= len(clip_ids) <= DEFAULT_LIMITS['clips']
             and all(isinstance(name, str) for name in clip_ids) and len(set(clip_ids)) == len(clip_ids),
             f"clip_ids must list 1..{DEFAULT_LIMITS['clips']} different clip IDs.")
    for name in clip_ids:
        _require(name in rig.clips, 'The rig has no such clip.', 'MOTION_CLIP', asset=name[:128])
    bones = {bone['id'] for bone in rig.skeleton['bones']}
    if pelvis is None:
        pelvis = (_by_role(rig, ['pelvis']) or [rig.skeleton['root']])[0]
    if feet is None:
        feet = _by_role(rig, ['foot', 'paw'])
        _require(feet, 'The rig has no bone with a foot or paw role.', 'MOTION_FEET', correction='Name the feet with feet=[...].')
    _require(isinstance(pelvis, str) and pelvis in bones, 'pelvis must name an existing bone.')
    _require(isinstance(feet, (list, tuple)) and feet and all(isinstance(name, str) and name in bones for name in feet)
             and len(set(feet)) == len(feet), 'feet must list different existing bones.')
    return MotionDatabase(rig, clip_ids, pelvis, tuple(feet))


def steady_trajectory(speed_mps, turn_rad_s=0.):
    """Trajectory targets for walking forward at one speed while turning at one rate.

    A positive turn is about +Y, from +Z towards +X.
    """
    speed, turn = _number(speed_mps, 'speed_mps', -1000, 1000), _number(turn_rad_s, 'turn_rad_s', -1000, 1000)
    result = []
    for time in HORIZONS_S:
        # The chord of the arc walked so far.
        half = turn*time/2
        chord = speed*time*float(np.sinc(half/math.pi))
        result.append(dict(position_m=[chord*math.sin(half), chord*math.cos(half)], facing_rad=turn*time))
    return result


def _targets(trajectory):
    _require(isinstance(trajectory, (list, tuple)) and len(trajectory) == len(HORIZONS_S),
             f'trajectory needs one target for each of {HORIZONS_S} seconds ahead.')
    result = []
    for item in trajectory:
        _require(isinstance(item, dict) and set(item) == {'position_m', 'facing_rad'}
                 and isinstance(item['position_m'], (list, tuple)) and len(item['position_m']) == 2,
                 'Each trajectory target needs exactly position_m [x,z] and facing_rad.')
        x, z = (_number(value, 'position_m', -1e4, 1e4) for value in item['position_m'])
        result.append((x, z, _number(item['facing_rad'], 'facing_rad', -1e4, 1e4)))
    return result


def find_match(database, source, source_time, trajectory, *, weights=None):
    """The indexed frame that best continues `source` at `source_time` along `trajectory`.

    `trajectory` holds the wanted position [x, z] and facing 0.2 s and 0.4 s from now in
    the character's present ground frame, such as `steady_trajectory` returns. `weights`
    can override any of `DEFAULT_WEIGHTS`.

    Returns `clip_id`, `frame_index` (at that clip's own fps), `blend_duration_s`, `cost`
    and `clip_costs`, the least cost inside each indexed clip. Among equal costs the
    source clip itself comes first, then the first clip by ID and its first frame.
    """
    _require(isinstance(database, MotionDatabase), 'database must come from index_motions.')
    motion = database.motion(source)
    time = _number(source_time, 'source_time', 0, motion.duration)
    targets = _targets(trajectory)
    chosen = dict(DEFAULT_WEIGHTS)
    if weights is not None:
        _require(isinstance(weights, dict) and all(name in chosen for name in weights), 'weights may only name '+', '.join(GROUPS)+'.')
        chosen.update({name: _number(value, name, 0, 1000) for name, value in weights.items()})
        _require(any(chosen.values()), 'At least one weight must be positive.')
    query = database._features(motion, time)
    query['trajectory_position'], query['trajectory_facing'] = _trajectory_features(targets)
    errors = {group: ((database._values[group]-query[group])**2).mean(axis=1)/database._scales[group]**2 for group in GROUPS}
    costs = sum(chosen[group]*errors[group] for group in GROUPS)

    def first(rows):
        # Rounding must not decide between frames that are the same.
        least = costs[rows].min()
        return int(rows[np.flatnonzero(costs[rows] <= least+1e-9*(1+least))[0]])
    owners = np.array([name for name, _ in database.entries])
    best = first(np.arange(len(costs)))
    # Nothing is gained by leaving a clip for an equal, such as rest for the start of a wave.
    own = np.flatnonzero(owners == motion.clip['id'])
    if len(own) and costs[own].min() <= costs[best]+1e-9*(1+costs[best]):
        best = first(own)
    name, frame = database.entries[best]
    # A pose that is further away gets more time, but never more than an entry frame has left.
    distance = math.sqrt(sum(float(errors[group][best]) for group in _POSE_GROUPS)/len(_POSE_GROUPS))
    return dict(clip_id=name, frame_index=frame,
                blend_duration_s=round(MIN_BLEND_S+(MAX_BLEND_S-MIN_BLEND_S)*distance/(1+distance), 6),
                cost=float(costs[best]), clip_costs={clip: float(costs[owners == clip].min()) for clip in database._motions})


# Transitions ---------------------------------------------------------------

def _transition(source, source_time, target, target_time, blend, times):
    """Poses at increasing `times` after the switch; the first time is 0."""
    a, b = source.sample(source_time), target.sample(target_time)
    ground_a, linear_a, angular_a = source.velocity(source_time, -1)
    ground_b, linear_b, angular_b = target.velocity(target_time, 1)
    offset_v, rate_v = a.v-b.v, linear_a-linear_b
    offset_q = _log(_multiply(a.q, _conjugate(b.q)))
    # Angular rates only subtract in one frame: turn the target's rate by the present offset.
    turned = _multiply(_multiply(_exp(offset_q), np.hstack((angular_b, np.zeros((len(angular_b), 1))))), _conjugate(_exp(offset_q)))[:, :3]
    rate_q = _rate_from_angular(offset_q, angular_a-turned)
    slip = ground_a-ground_b
    ground, previous, eased = a.ground, b.ground, 0.
    result = []
    for time in times:
        u = min(time/blend, 1.)
        # Quintic with value and rate given at 0, no added acceleration there, and rest at 1.
        fade, push = 1-u**3*(10-15*u+6*u*u), blend*(u-u**3*(6-8*u+3*u*u))
        now = target.sample(target_time+time)
        # On the ground the difference in speed fades, not the distance: catching up would overshoot.
        ease = blend*(u-u**3+u**4/2)
        extra, eased = slip*(ease-eased), ease
        move, yaw = _relative(previous, now.ground)
        ground = _compose(ground, (cmath.exp(.5j*extra[2])*(move+complex(extra[0], extra[1])), yaw+extra[2]))
        previous = now.ground
        result.append(target.pose(ground, now.v+offset_v*fade+rate_v*push, _multiply(_exp(offset_q*fade+rate_q*push), now.q)))
    return result


def _events(motion, start, end, shift, *, closed):
    """Events of a motion inside a stretch of its endless time axis, moved to output time."""
    result = []
    cycles = range(math.floor(start/motion.duration)-1, math.floor(end/motion.duration)+1) if motion.loop else (0,)
    _require(len(cycles)*len(motion.clip['events']) <= MAX_EVENTS, 'The transition repeats too many events.', 'MOTION_LIMIT')
    for cycle in cycles:
        for event in motion.clip['events']:
            time = cycle*motion.duration+event['time']
            if start-_EPSILON <= time and (time <= end+_EPSILON if closed else time < end-_EPSILON):
                result.append(dict(deepcopy(event), time=min(max(time-start, 0.), end-start)+shift))
    return result


def transition_clip(database, source, source_time, match, clip_id, *, lead_s=0., duration_s=None, fps=None):
    """Leave `source` at `source_time` for a match, as one validated native rig clip.

    The clip holds `lead_s` seconds of the source, then the target from the matched frame
    for `duration_s` seconds, by default only the blend. It starts where the source
    stands, and the target continues from wherever the character has got to. Every pose
    channel keeps its value and velocity across the switch, and the difference fades out
    over `match['blend_duration_s']`.
    """
    _require(isinstance(database, MotionDatabase), 'database must come from index_motions.')
    before = database.motion(source)
    leave = _number(source_time, 'source_time', 0, before.duration)
    _require(isinstance(match, dict) and {'clip_id', 'frame_index', 'blend_duration_s'} <= set(match),
             'match needs clip_id, frame_index and blend_duration_s.')
    name, frame = match['clip_id'], match['frame_index']
    _require(isinstance(name, str) and type(frame) is int and (name, frame) in set(database.entries),
             'The match is not an entry frame of this database.', 'MOTION_MATCH')
    after = database.motion(name)
    enter = frame/after.fps
    limits = database.rig.manifest.get('limits', DEFAULT_LIMITS)
    blend = _number(match['blend_duration_s'], 'blend_duration_s', .01, 2)
    length = blend if duration_s is None else _number(duration_s, 'duration_s', .01, limits['duration'])
    _require(blend <= length+_EPSILON, 'duration_s must cover the whole blend.')
    _require(after.loop or enter+length <= after.duration+_EPSILON, 'The target clip ends before the transition does.', 'MOTION_TOO_SHORT',
             asset=name, expected=length, observed=after.duration-enter, correction='Ask for a shorter blend_duration_s or duration_s.')
    lead = _number(lead_s, 'lead_s', 0, leave)
    _require(lead+length <= limits['duration'], 'The transition is longer than a clip may be.', 'MOTION_LIMIT')
    if fps is None:
        fps = max(before.fps, after.fps)
    _require(type(fps) is int and 1 <= fps <= limits['fps'], f"fps must be an integer in [1,{limits['fps']}].")

    def grid(span, *extra):
        times = sorted({k/fps for k in range(math.floor(span*fps+_EPSILON)+1)} | {span, *extra})
        # A key closer than a microsecond to the one before it says nothing new.
        kept = [times[0]]
        for time in times[1:]:
            if time-kept[-1] > 1e-6:
                kept.append(time)
        return kept
    back = [time for time in reversed(grid(lead)) if time > 0]
    ahead = grid(length, blend)
    poses = [before.pose(sample.ground, sample.v, sample.q) for sample in (before.sample(leave-time) for time in back)]
    poses += _transition(before, leave, after, enter, blend, ahead)
    times = [lead-time for time in back]+[lead+time for time in ahead]
    times[0] = 0.
    events = _events(before, leave-lead, leave, 0., closed=False) if lead else []
    events += _events(after, enter, enter+length, lead, closed=True)
    # The span may round past the last key by one unit in the last place.
    events = [dict(event, time=min(event['time'], times[-1])) for event in events]
    provenance = dict(schema_version=1, tool_version='1.0.0', operation='Motion-matched transition', created_at=timestamp(),
                      input_hashes={'source': object_hash(before.clip), 'target': object_hash(after.clip)}, ancestry=[])
    return clip_from_poses(database.rig, clip_id, times, poses, fps=fps, events=events, provenance=provenance)
