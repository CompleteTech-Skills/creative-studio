# Exact-clock adapter revision: native integral stepping restrictions recorded in timing.json.
"""Package-owned Blender physics worker. Not an entry point for arbitrary scenes.

The parent snapshots this exact file into a private workspace and supplies only
validated primitive geometry/configuration. This worker never imports user
Python, opens an uploaded .blend, loads an add-on, or evaluates a scene string.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector


PROTOCOL = 1
LAST_VALID_FRAME = None
# Least share of the material's rebound speed that a dropped sphere must keep.
BOUNCE_SPEED_SHARE = .5
# Energy a gravity-only world may gain, as a share of the energy it released.
ENERGY_GAIN_LIMIT = .03
INITIAL_SEPARATION_SPEED = .05  # m/s per pair, weighted by participating mass
BASIS = Matrix(((1., 0., 0., 0.), (0., 0., -1., 0.),
                (0., 1., 0., 0.), (0., 0., 0., 1.)))


class NativeFailure(ValueError):
    def __init__(self,code,message,*,body_ids=None):
        super().__init__(message)
        self.code=code
        self.body_ids=body_ids


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def emit(root, value):
    (root / 'worker-report.json').write_bytes(canonical(value))


def checked_job(path):
    path = Path(path)
    if path.name != 'worker-job.json' or path.is_symlink():
        raise ValueError('Expected the private worker-job.json.')
    if path.resolve().parent != Path(__file__).resolve().parent:
        raise ValueError('Worker job must be beside the exact privately copied worker.')
    payload = path.read_bytes()
    if len(payload) > 32 * 1024 * 1024:
        raise ValueError('Worker job exceeds 32 MiB.')
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError('Duplicate worker input key.')
            value[key] = item
        return value
    value = json.loads(payload, object_pairs_hook=pairs)
    keys = {'protocol', 'mode', 'world', 'world_sha256', 'meshes', 'worker_sha256', 'fixture'}
    if value.get('mode') in ('render-replay', 'reopen-replay'):
        keys.add('replay')
    if set(value) != keys:
        raise ValueError('Unknown or missing worker input.')
    if value['protocol'] != PROTOCOL or value['mode'] not in ('simulate', 'reopen', 'consumption-control', 'render-replay', 'reopen-replay'):
        raise ValueError('Unsupported worker operation.')
    if hashlib.sha256(canonical(value['world'])).hexdigest() != value['world_sha256']:
        raise ValueError('World digest differs from admitted configuration.')
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != value['worker_sha256']:
        raise ValueError('Worker digest differs from admitted package bytes.')
    world = value['world']
    if len(world['bodies']) > 32 or not 1 <= world['frame_range']['end'] <= 1024:
        raise ValueError('Worker body/frame bound exceeded.')
    if world['frame_range']['start'] != 0 or world['components'] or world['joints'] or world['events']:
        raise ValueError('This worker supports only zero-origin, uncoupled rigid-body jobs.')
    return path.resolve().parent, value


def backend_identity():
    devices = []
    discovery = 'not-available'
    try:
        addon = bpy.context.preferences.addons.get('cycles')
        if addon is not None:
            addon.preferences.get_devices()
            devices = [dict(name=str(device.name)[:256], type=str(device.type))
                       for device in addon.preferences.devices][:64]
            discovery = 'executed-device-enumeration-only'
    except Exception as exc:
        discovery = 'discovery-failed:' + type(exc).__name__
    return dict(application_version=bpy.app.version_string,
                application_build=bpy.app.build_hash.decode('ascii'),
                solver_name='Blender Bullet rigid-body world',
                solver_version='not exposed separately by Blender',
                platform=sys.platform, precision='mixed', device='cpu',
                render_device_discovery=discovery, render_devices=devices,
                physics_gpu_support='unsupported', render_gpu_execution='not-executed')


def consumption_control(root, job):
    """Separate in-memory control; never saves/changes the retained .blend.

    Baked seeking under reversed gravity is compared with an explicit official
    Free Bake + clean recomputation. A matching pose alone is not consumption
    evidence. The pinned source explains why OUTDATED may coexist with BAKED.
    """
    world = job['world']
    dynamic = next(body for body in world['bodies'] if body['mode'] == 'dynamic')
    original = Vector(world['gravity'])
    altered = -10 * original if original.length > .01 else Vector((0, 100., 0))
    altered_native = BASIS.to_3x3() @ altered
    bpy.ops.wm.open_mainfile(filepath=str(root/'scene.blend'), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    cache = scene.rigidbody_world.point_cache
    before = dict(is_baked=cache.is_baked, is_outdated=cache.is_outdated)
    scene.gravity = altered_native
    frame = int(world['frame_range']['end'])-1
    baked = samples(scene, [dynamic], [frame])[0]['bodies'][0]['translation']
    bpy.ops.wm.open_mainfile(filepath=str(root/'scene.blend'), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    cache = scene.rigidbody_world.point_cache
    with bpy.context.temp_override(scene=scene, point_cache=cache):
        outcome = bpy.ops.ptcache.free_bake()
    if outcome != {'FINISHED'} or cache.is_baked:
        raise ValueError('Independent Free Bake control failed.')
    scene.gravity = altered_native
    recomputed = samples(scene, [dynamic], range(frame+1))[-1]['bodies'][0]['translation']
    distance = (Vector(recomputed)-Vector(baked)).length
    reference = json.loads((root/'states.json').read_bytes())['samples'][frame]['bodies']
    expected = next(body for body in reference if body['id'] == dynamic['id'])['translation']
    cache_error = (Vector(expected)-Vector(baked)).length
    return dict(ok=True, operation='consumption-control', backend=backend_identity(),
        source_file_modified=False, control_is_separate_in_memory=True,
        baked_flags=before, after_free_bake_flags=dict(is_baked=cache.is_baked, is_outdated=cache.is_outdated),
        changed_gravity_canonical=list(altered), body=dynamic['id'], frame=frame,
        baked_under_changed_gravity=baked, clean_recompute_under_changed_gravity=recomputed,
        baked_pose_error=cache_error, changed_gravity_displacement=distance,
        consumption_demonstrated=cache_error <= 1e-5 and distance > .01)


def sample_bodies(bodies, *, initial):
    graph = bpy.context.evaluated_depsgraph_get()
    states = []
    for body in bodies:
        obj = bpy.data.objects.get(body['id'])
        if obj is None:
            raise ValueError('A physical object disappeared during simulation.')
        native_matrix = obj.evaluated_get(graph).matrix_world
        matrix = BASIS.transposed() @ native_matrix @ BASIS
        translation, rotation, scale = matrix.decompose()
        if initial:
            # Bullet takes the object origin and extracts its quaternion in
            # native coordinates. Rotate the vector part back to Y-up exactly.
            q = native_matrix.to_quaternion()
            rotation = [q.x, q.z, -q.y, q.w]
        else:
            rotation = [rotation.x, rotation.y, rotation.z, rotation.w]
        if not all(math.isfinite(v) for v in (*translation, *rotation, *scale)) or max(map(abs, translation)) > 1_000_000:
            raise NativeFailure('PHYSICS_NUMERICAL_INSTABILITY','Nonfinite or excessive physical state.')
        if any(abs(s - 1.) > 1e-5 for s in scale):
            raise NativeFailure('PHYSICS_NUMERICAL_INSTABILITY','Unexpected body scale after native evaluation.')
        states.append(dict(id=body['id'], translation=list(translation), rotation=rotation))
    return states


def samples(scene, bodies, frames):
    global LAST_VALID_FRAME
    result = []
    for frame in frames:
        scene.frame_set(frame + 1)
        states = sample_bodies(bodies, initial=frame == 0)
        result.append(dict(frame=frame, bodies=states))
        LAST_VALID_FRAME=frame
    return result


def slab_faces(start, end, half):
    """The (axis, side) faces by which a segment enters and leaves a centered box.

    None means the segment never reaches the interior. An empty face list
    means that end of the segment is strictly inside.
    """
    low, high, entry, leave = 0., 1., [], []
    for axis in range(3):
        delta = end[axis]-start[axis]
        if delta == 0.:
            if abs(start[axis]) >= half[axis]:
                return None
            continue
        side = -1 if delta > 0 else 1
        first = (side*half[axis]-start[axis])/delta
        last = (-side*half[axis]-start[axis])/delta
        if first > low:
            low, entry = first, []
        if last < high:
            high, leave = last, []
        if first == low:
            entry.append((axis, side))
        if last == high:
            leave.append((axis, -side))
    return (entry, leave) if low < high else None


def slab_detour(start, end, half, inner, axis):
    """Lower bound for travel around an edge between opposite faces."""
    around = math.inf
    for other in {0, 1, 2}-{axis}:
        along = end[3-axis-other]-start[3-axis-other]
        for edge in (half[other]+inner, -half[other]-inner):
            path = (math.hypot(start[other]-edge, start[axis]) +
                    math.hypot(end[other]-edge, end[axis]))
            around = min(around, math.hypot(path, along))
    return around


def can_reach_slab_side(start, end, half, axis, travel):
    """Test whether travel can reach a side plane perpendicular to the exit face."""
    for other in {0, 1, 2}-{axis}:
        if max(abs(start[other]), abs(end[other])) >= half[other]:
            return True
        remaining = 3-axis-other
        for edge in (half[other], -half[other]):
            # The shortest route via the side plane has this much normal
            # travel and can take a straight line in the other dimensions.
            across = abs(start[other]-edge)+abs(end[other]-edge)
            if math.hypot(across, end[axis]-start[axis], end[remaining]-start[remaining]) <= travel:
                return True
    return False


def trajectory_motion(world, tracks, half_extents, overlapping):
    """Bound interval travel, including energy transferred by passive impacts."""
    dt = world['fps']['denominator']/world['fps']['numerator']
    mass = {b['id']: b['mass']['kilograms'] for b in world['bodies'] if b['mode'] == 'dynamic'}
    radius = {name: math.hypot(*half) for name, half in half_extents.items()}
    gravity = math.hypot(*world['gravity'])
    intervals = len(next(iter(tracks.values())))-1
    # Blender applies each wind field to all dynamic bodies on [start, end).
    force = [0.0]*intervals
    for field in world['forces']:
        frames = field['frame_range']
        magnitude = math.hypot(*field['vector'])*abs(field['strength'])
        for k in range(int(frames['start']), min(intervals, int(frames['end']))):
            force[k] += magnitude
    acceleration = {name: [gravity+value/kg for value in force] for name, kg in mass.items()}
    travel = {}
    chords = {}
    for name in mass:
        track = tracks[name]
        chords[name] = [math.dist(a, b) for a, b in zip(track, track[1:])]
        # Contact groups must depend only on motion up to this interval.
        travel[name] = [max(distance, chords[name][max(0, k-1)]) + acceleration[name][k]*dt*dt
                        for k, distance in enumerate(chords[name])]

    # From rest, sqrt(2 * total kinetic energy) grows at most at the
    # mass-weighted norm of the accelerations. Passive contacts can redirect
    # all that energy (including spin) into any single member of the group.
    group = {name: name for name in mass}
    started = {name: 0 for name in mass}
    periods = []

    def close_group(root, stop):
        # A merger can transfer energy in its own interval, never earlier.
        start = started.pop(root)
        if start < stop:
            periods.append((start, stop, [name for name in mass if group[name] == root]))

    speed = {name: 0.0 for name in mass}
    names = list(mass)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i+1:]]
    for k in range(intervals):
        # Add this interval's acceleration once, even if several contacts
        # merge groups below. Speed acquired from earlier forces persists.
        rate = {}
        for name, kg in mass.items():
            root = group[name]
            rate[root] = math.hypot(rate.get(root, 0), math.sqrt(kg)*acceleration[name][k])

        # A newly reachable contact can extend the reach of another body
        # in this same interval. Recheck until no more groups can join.
        changed = True
        while changed:
            changed = False
            for name, kg in mass.items():
                root = group[name]
                bound = (speed[root]+rate[root]*dt)*dt/math.sqrt(kg)
                travel[name][k] = max(travel[name][k], bound)
            for a, b in pairs:
                left, right = group[a], group[b]
                if left == right:
                    continue
                gap = math.dist(tracks[a][k], tracks[b][k])-radius[a]-radius[b]
                if gap <= travel[a][k]+travel[b][k]:
                    close_group(left, k)
                    close_group(right, k)
                    started[left] = k
                    # Allow energy transfer at the start of the interval,
                    # before the current forces act on the merged group.
                    speed[left] = math.hypot(speed[left], speed.pop(right))
                    rate[left] = math.hypot(rate[left], rate.pop(right))
                    group = {name: left if value == right else value for name, value in group.items()}
                    changed = True
        for root, value in rate.items():
            speed[root] += value*dt

    for root in sorted(set(group.values())):
        close_group(root, intervals)

    # Match Blender's substeps_per_frame. With one step the observed
    # segment is the entire path, so no detour estimate applies.
    solver = world['solver']
    step = solver['fixed_step']['numerator']/solver['fixed_step']['denominator']
    if round(solver['substeps']*dt/step) == 1:
        return dt, dict.fromkeys(mass), periods

    # A fast departure can suggest a detour, unless the next interval
    # itself supplies the push. Establish kinematic reach before looking
    # ahead so later displacement cannot move the first push earlier.
    uncertain = 0 if overlapping else first_possible_push(world, tracks, radius, travel)
    for name, distances in chords.items():
        for k, following in enumerate(distances[1:]):
            if uncertain is not None and k+1 >= uncertain:
                break
            if not force[k+1]:
                travel[name][k] = max(travel[name][k], following + acceleration[name][k]*dt*dt)
        if uncertain is not None:
            travel[name][uncertain:] = [math.inf]*(intervals-uncertain)
    return dt, travel, periods


def first_possible_push(world, tracks, radius, travel):
    """First interval where a moving boundary could supply unknown energy."""
    pushers = [b['id'] for b in world['bodies'] if b['mode'] == 'kinematic']
    if not pushers:
        return None
    for k in range(len(tracks[pushers[0]])-1):
        for pusher in pushers:
            # Blender interpolates the kinematic frame transforms across
            # Bullet substeps. Test the whole sweep against each body's reach.
            start, end = tracks[pusher][k:k+2]
            delta = tuple(b-a for a, b in zip(start, end))
            squared = _dot(delta, delta)
            if not squared:
                continue
            for name, bounds in travel.items():
                offset = tuple(a-b for a, b in zip(tracks[name][k], start))
                t = min(1., max(0., _dot(offset, delta)/squared))
                distance = math.hypot(*(a-t*b for a, b in zip(offset, delta)))
                if distance <= radius[name]+radius[pusher]+bounds[k]:
                    return k
    return None


def box_crossing_frame(track, half, inner, travel):
    """Return the first crossing interval, once the center is beyond an opposite face."""
    entered, pending = [], []
    pending_frame = None
    from_inside = False
    for k, (start, end) in enumerate(zip(track, track[1:])):
        if pending:
            if travel is None:
                # A straight departure beyond the face exits immediately.
                # Sliding along it to an edge instead ends the crossing.
                pending = [(axis, side) for axis, side in pending
                           if side*end[axis] != half[axis] or
                           all(abs(end[i]) < half[i] for i in range(3) if i != axis)]
            else:
                pending = [(axis, side) for axis, side in pending
                           if not can_reach_slab_side(start, end, half, axis, travel[k])]
            if not pending:
                entered = []
            elif any(side*end[axis] > half[axis] for axis, side in pending):
                return pending_frame

        in_closed_box = all(abs(value) <= limit for value, limit in zip(end, half))
        faces = slab_faces(start, end, half)
        if faces is None:
            # A center can stay on the exit face for more than one sample.
            # Leaving along that face via a side ends the pending crossing.
            if in_closed_box:
                pending = [(axis, side) for axis, side in pending if side*end[axis] == half[axis]]
            else:
                entered, pending = [], []
                from_inside = False
            continue

        entry, leave = faces
        # Turning on a face is not an entry from outside, even when a
        # possible side detour has invalidated the original approach.
        if from_inside:
            entry = []
        from_inside = in_closed_box
        # An interval through the interior cancels the previous pending exit,
        # but the original entry still applies if the center only turned back.
        pending = []
        opposite = [(axis, side) for axis, side in leave if (axis, -side) in (entered or entry)]
        if opposite and travel is not None:
            if entered:
                opposite = [(axis, side) for axis, side in opposite
                            if not can_reach_slab_side(start, end, half, axis, travel[k])]
            else:
                opposite = [(axis, side) for axis, side in opposite
                            if slab_detour(start, end, half, inner, axis) > travel[k]]
            if not opposite:
                entered = []
                continue
        if any(side*end[axis] > half[axis] for axis, side in opposite):
            return k
        if in_closed_box:
            entered = entered or entry
            pending = [(axis, side) for axis, side in opposite if side*end[axis] == half[axis]]
            pending_frame = k
        else:
            entered = []
    return None


def static_box_crossing(bodies, half_extents, tracks, travel):
    """First dynamic center that went through a static box to its opposite face.

    Rolling off an edge or falling through a gap can also put two successive
    samples on opposite sides, so a crossing between two samples counts only
    when the body could not have gone around the box in that time.
    """
    found = None
    slabs = [(b['id'], b['transform']['translation'], _axes(b['transform']['rotation']))
             for b in bodies if b['mode'] == 'static' and b['colliders'][0]['shape']['type'] == 'box']
    for body in bodies:
        if body['mode'] != 'dynamic':
            continue
        inner = min(half_extents[body['id']])
        for slab, origin, axes in slabs:
            half = half_extents[slab]
            relative = [tuple(a-b for a, b in zip(point, origin)) for point in tracks[body['id']]]
            local = [tuple(_dot(point, axis) for axis in axes) for point in relative]
            frame = box_crossing_frame(local, half, inner, travel[body['id']])
            if frame is not None and (found is None or frame < found[0]):
                found = (frame, 'Dynamic body '+body['id']+' passed through static box '+slab,
                         'use a smaller solver step or thicker geometry', [body['id'], slab])
    return found


def initial_overlaps(bodies):
    """Return native float32 penetration depths for admitted dynamic contacts."""
    depths = {}
    for left, right in combinations(bodies, 2):
        if left['mode'] != 'dynamic' and right['mode'] != 'dynamic':
            continue
        depth = overlap(left, right, float32_contact=True)
        if depth > 0:
            depths[frozenset((left['id'], right['id']))] = depth
    return depths


def energy_gain(world, tracks, dt, periods, overlapping):
    """First unexplained energy gain in a world that only gravity drives.

    Every body starts at rest, so bodies that never come near another group
    keep a fixed energy budget. For any path between two samples, the average
    kinetic plus potential energy per kilogram is at least
    |chord/dt|^2/2 + mean end potential - (g*dt)^2/24, whatever it hit.
    """
    gravity = world['gravity']
    pull = math.hypot(*gravity)
    if not pull or world['forces'] or world['joints'] or any(body['mode'] == 'kinematic' for body in world['bodies']):
        return None
    mass = {body['id']: body['mass']['kilograms'] for body in world['bodies'] if body['mode'] == 'dynamic'}
    solver = world['solver']
    step = solver['fixed_step']['numerator']/solver['fixed_step']['denominator']/solver['substeps']
    step_allowance = pull*step
    half_gravity_interval = pull*dt/2
    speed_scale = math.sqrt(1+ENERGY_GAIN_LIMIT)
    speed_offset = half_gravity_interval*speed_scale

    def chord_squared(start, end):
        # Subtract the float32 endpoint uncertainty on each axis before
        # squaring. It can only reduce that component of this body's motion.
        return sum(max(0., abs(b-a)-2.**-22*max(1., abs(a), abs(b)))**2
                   for a, b in zip(start, end))

    found = None
    for start, stop, members in periods:
        if found and start >= found[0]:
            continue
        total = sum(mass[name] for name in members)
        weights = [(tracks[name], mass[name]/total) for name in members]
        # Allow the larger dynamic mass in each admitted pair to rise by the
        # full depth: a support can hold the other body in place. Against a
        # static body use the dynamic mass. Divide this work by group mass
        # to express the allowance in J/kg. Summing unique
        # native pairs accounts for correction work accumulating up a stack.
        # Filtering to dynamic members means a later group merge inherits
        # only its own pair work, with no duplicate or unrelated allowance.
        member_ids = set(members)
        separation_work = 0.
        contact_pairs = []
        up = tuple(-component/pull for component in gravity)
        for pair, depth in overlapping.items():
            dynamic_pair = [name for name in pair if name in mass]
            if not dynamic_pair or not set(dynamic_pair).issubset(member_ids):
                continue
            pair_mass = sum(mass[name] for name in dynamic_pair)
            separation_work += max(mass[name] for name in dynamic_pair)*pull*depth
            # Order distinct contacts from the bottom of the stack upward.
            # Each successive correction can add another ~0.05 m/s, so the
            # speed allowance grows with stack height, not just pair count.
            midpoint = [sum(tracks[name][0][axis] for name in pair)/len(pair)
                        for axis in range(3)]
            height = sum(component*coordinate for component, coordinate in zip(up, midpoint))
            contact_pairs.append((height, pair_mass))
        separation_speed_energy = sum(
            .5*(pair_mass/total)*(rank*INITIAL_SEPARATION_SPEED)**2
            for rank, (_, pair_mass) in enumerate(sorted(contact_pairs), 1))
        separation_energy = separation_work/total+separation_speed_energy
        # The merged group inherits its members' drop history from rest.
        # Only judge intervals during which this group could share energy.
        potential = [-sum(share*sum(g*(a-b) for g, a, b in zip(gravity, track[k], track[0]))
                          for track, share in weights) for k in range(stop+1)]
        sampled_release = -min(potential[:start+1])
        # Bound the potential error of both endpoints using the largest
        # mass-weighted projection seen so far. Only coordinates along
        # gravity can affect the work done by gravity.
        def potential_error(k):
            return 2.**-22*sum(share*sum(abs(g)*max(1., abs(v)) for g,v in zip(gravity, track[k]))
                               for track, share in weights)

        rounding = max(map(potential_error, range(start+1)))
        for k in range(start, stop):
            rounding = max(rounding, potential_error(k+1))
            kinetic = sum(share*chord_squared(track[k], track[k+1]) for track, share in weights)/(2*dt*dt)
            energy = max(potential[k+1], kinetic+(potential[k]+potential[k+1])/2-(pull*dt)**2/24)
            sampled_release = max(sampled_release, -potential[k+1])
            # If the trajectory stays within budget, its center-of-mass speed
            # is at most speed_scale*sqrt(2*release) + speed_padding, obtained
            # by adding the gain and solver allowances to the released energy.
            # The deepest drop is within half an interval of a sampled pose.
            # Solve release <= sampled_release + g*dt/2 * speed_bound for
            # sqrt(2*release) to allow for a drop hidden between samples.
            speed_padding = step_allowance/speed_scale+math.sqrt(2*(rounding+separation_energy))
            speed = speed_offset+math.sqrt(speed_offset**2+2*(sampled_release+separation_energy+half_gravity_interval*speed_padding))
            released = speed**2/2
            tolerance = ENERGY_GAIN_LIMIT*released+separation_energy+step_allowance*speed+rounding
            if energy > tolerance:
                if found is None or k < found[0]:
                    found = (k, f'Bodies gained at least {energy:.3g} J/kg in a world with gravity only',
                             'lower the restitution', members)
                break
    return found


def lost_bounce(world, bodies, half_extents, tracks, dt, periods):
    """First sphere that falls from rest onto a static box without its rebound.

    Bullet makes a sphere's contact slightly before the surfaces touch and
    takes gap/step from the rebound speed. Fine steps can use up all of it.
    Each limit below is the lowest path of a sphere that kept
    BOUNCE_SPEED_SHARE of that speed, so only a weaker rebound stays under it.
    """
    gravity = world['gravity']
    pull = math.hypot(*gravity)
    if not pull or world['forces'] or world['joints'] or any(body['mode'] == 'kinematic' for body in world['bodies']):
        return None
    materials = {item['id']: item for item in world['materials']}
    material = {body['id']: materials[body['colliders'][0]['material']] for body in world['bodies']}
    spheres = {body['id'] for body in bodies if body['colliders'][0]['shape']['type'] == 'sphere'}
    statics = []
    for body in bodies:
        if body['mode'] == 'static':
            half = half_extents[body['id']]
            # A cube around a static sphere is enough to stay clear of it.
            statics.append((body['id'], body['transform']['translation'], _axes(body['transform']['rotation']),
                            half if len(half) == 3 else half*3, len(half) == 3))

    def local(point, origin, axes):
        relative = tuple(a-b for a, b in zip(point, origin))
        return tuple(_dot(relative, axis) for axis in axes)

    solver = world['solver']
    step = solver['fixed_step']['numerator']/solver['fixed_step']['denominator']/solver['substeps']
    steps_per_frame = round(dt/step)
    found = None
    for start, stop, members in periods:
        name = members[0]
        # Another dynamic body may take or stop the rebound once it is in reach.
        if start or len(members) != 1 or name not in spheres:
            continue
        track, radius = tracks[name], half_extents[name][0]
        # Without initial speed the fall is a straight line along gravity.
        length = pull*(stop*dt)**2
        far = tuple(a+g/pull*length for a, g in zip(track[0], gravity))
        landing = None
        for identifier, origin, axes, half, is_box in statics:
            begin, end = local(track[0], origin, axes), local(far, origin, axes)
            faces = slab_faces(begin, end, tuple(value+radius for value in half))
            if faces is None:
                continue
            entry = faces[0]
            share = 0.
            if entry:
                axis, side = entry[0]
                share = (side*(half[axis]+radius)-begin[axis])/(end[axis]-begin[axis])
            if landing is None or share < landing[0]:
                landing = (share, identifier, entry if is_box else [], begin, end, origin, axes, half)
        if landing is None or len(landing[2]) != 1:
            continue
        share, slab, ((axis, side),), begin, end, origin, axes, half = landing

        # Repeat Bullet's fixed steps, damping included, up to the contact.
        damping = 1-material[name]['linear_damping']
        keep = damping**step
        speed = fallen = 0.
        for contact in range(1, stop*steps_per_frame+1):
            speed = (speed+pull*step)*keep
            fallen += speed*step
            if fallen >= share*length:
                break
        else:
            continue
        touch = tuple(a+share*(b-a) for a, b in zip(begin, end))
        # Near an edge the normal depends on where the last step ended.
        if any(abs(touch[i])+speed*step > half[i] for i in range(3) if i != axis):
            continue
        slope = abs(end[axis]-begin[axis])/length
        rebound = (BOUNCE_SPEED_SHARE*material[name]['restitution']*material[slab]['restitution'] *
                   speed*slope)
        center = tuple(a+share*(b-a) for a, b in zip(track[0], far))
        clearance = math.inf
        for identifier, other_origin, other_axes, other_half, _ in statics:
            if identifier != slab:
                point = local(center, other_origin, other_axes)
                clearance = min(clearance, math.hypot(*(max(0., abs(value)-limit) for value, limit in
                                                        zip(point, other_half)))-radius)
        # The rebound can start one step early or late, and up to one step of
        # travel inside the face. Its height is concave in time, so the lower
        # end of that window bounds every start in it.
        inside = speed*slope*step+2.**-22*max(1., *map(abs, (*track[0], *center, *origin)))
        for k in range((contact-1)//steps_per_frame+1, stop+1):
            elapsed = [(k*steps_per_frame-contact+offset)*step for offset in (-1, 1)]
            if elapsed[0] <= 0:
                continue
            # A gain in speed is judged elsewhere. Allow for one half as fast again.
            if 1.5*speed*elapsed[1]+pull*elapsed[1]**2/2 >= clearance:
                break
            limit = min(rebound*damping**t*t-pull*slope*t*t/2 for t in elapsed)-inside
            if limit <= 0:
                continue
            height = side*local(track[k], origin, axes)[axis]-half[axis]-radius
            # Sinking further is no lost bounce. The crossing check judges it.
            if height < -inside:
                break
            if height < limit:
                frame = (contact-1)//steps_per_frame
                if found is None or frame < found[0]:
                    found = (frame, 'Sphere '+name+' lost over half of its rebound speed on static box '+slab,
                             'use a larger solver step or lower the restitution', [name, slab])
                break
    return found


def check_trajectories(world, states, native):
    """Refuse a completed bake whose samples cannot be a rigid-body motion."""
    global LAST_VALID_FRAME
    half_extents = {b['id']: tuple(size/2 for size in _dimensions(b)) for b in native}
    tracks = {body['id']: [] for body in world['bodies']}
    for sample in states:
        for pose in sample['bodies']:
            tracks[pose['id']].append(pose['translation'])
    overlapping = initial_overlaps(native)
    dt, travel, periods = trajectory_motion(world, tracks, half_extents, overlapping)
    faults = [fault for fault in (static_box_crossing(native, half_extents, tracks, travel),
                                  energy_gain(world, tracks, dt, periods, overlapping),
                                  lost_bounce(world, native, half_extents, tracks, dt, periods)) if fault is not None]
    if faults:
        frame, message, advice, body_ids = min(faults, key=lambda fault: fault[0])
        LAST_VALID_FRAME = frame
        raise NativeFailure('PHYSICS_NUMERICAL_INSTABILITY', message+' between frames '+str(frame)+
                            ' and '+str(frame+1)+'; '+advice+'.', body_ids=body_ids)


def preview(root,scene,bodies, replay_framing=None):
    """A small, explicitly neutral diagnostic render, never art approval."""
    points=[bpy.data.objects[body['id']].evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation.copy() for body in bodies]
    center=sum(points,Vector())/len(points)
    extent=max(1.,max((point-center).length for point in points))
    # Include actual mesh extents, so a broad floor is not cropped to its origin.
    extent=max(extent,max(max(bpy.data.objects[body['id']].dimensions) for body in bodies))
    if replay_framing is not None:
        center, extent, replay_ortho_scale = replay_framing
    camera_data=bpy.data.cameras.new('physics-diagnostic-camera')
    camera=bpy.data.objects.new('physics-diagnostic-camera',camera_data)
    scene.collection.objects.link(camera)
    camera.location=center+Vector((1.,-1.4,1.1)).normalized()*extent*2
    camera.rotation_euler=(center-camera.location).to_track_quat('-Z','Y').to_euler()
    camera_data.type='ORTHO';camera_data.ortho_scale=extent*1.8
    if replay_framing is not None:
        camera_data.ortho_scale=replay_ortho_scale
        camera_data.clip_end=max(1000., extent*10.)
    scene.camera=camera
    light_data=bpy.data.lights.new('physics-diagnostic-light','AREA')
    light=bpy.data.objects.new('physics-diagnostic-light',light_data)
    scene.collection.objects.link(light)
    light.location=center+Vector((2.,-2.,4.)).normalized()*extent
    light.rotation_euler=(center-light.location).to_track_quat('-Z','Y').to_euler()
    light_data.energy=1000.;light_data.shape='DISK';light_data.size=extent
    environment=bpy.data.worlds.new('physics-diagnostic-world')
    environment.use_nodes=True
    environment.node_tree.nodes['Background'].inputs['Color'].default_value=(.3,.3,.3,1)
    environment.node_tree.nodes['Background'].inputs['Strength'].default_value=.8
    scene.world=environment
    for body in bodies:
        material=bpy.data.materials.new(body['id']+'-neutral-diagnostic')
        material.diffuse_color=(.1,.4,.8,1) if body['mode']=='dynamic' else (.35,.35,.35,1)
        if replay_framing is not None:
            material.diffuse_color=(.005,.02,.65,1) if body['mode']=='dynamic' else (.22,.22,.22,1)
            material.use_nodes=True
            surface=material.node_tree.nodes.get('Principled BSDF')
            surface.inputs['Base Color'].default_value=material.diffuse_color
            surface.inputs['Roughness'].default_value=.8
            surface.inputs['Specular IOR Level'].default_value=.15
        bpy.data.objects[body['id']].data.materials.append(material)
    if replay_framing is not None:
        scene.view_settings.view_transform='Standard'
        scene.view_settings.look='None'
        scene.view_settings.exposure=0.
        scene.view_settings.gamma=1.
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=4
    scene.render.resolution_x=128;scene.render.resolution_y=128;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA'
    scene.render.film_transparent=True;scene.render.filepath=str(root/'preview.png')
    if bpy.ops.render.render(write_still=True)!={'FINISHED'} or not (root/'preview.png').is_file():
        raise ValueError('Actual diagnostic render did not complete.')
    return dict(path='preview.png',sha256=hashlib.sha256((root/'preview.png').read_bytes()).hexdigest(),
                engine='Cycles',device='CPU',width=128,height=128,samples=4,
                scope='neutral solver diagnostic only',visual_review='not-performed')


def create(root, job):
    world = job['world']
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = int(world['frame_range']['end'])
    scene.render.fps = int(world['fps']['numerator'])
    scene.render.fps_base = float(world['fps']['denominator'])
    scene.gravity = (BASIS.to_3x3() @ Vector(world['gravity']))[:]
    materials = {item['id']: item for item in world['materials']}
    for body in world['bodies']:
        if body['category'] != 'rigid-body' or body['mode'] not in ('static', 'dynamic', 'kinematic'):
            raise ValueError('Unsupported body authority or category.')
        proxy = body['colliders'][0]
        if len(body['colliders']) != 1 or proxy['shape']['type'] not in ('sphere', 'box'):
            raise ValueError('Unsupported collision proxy.')
        source = job['meshes'][body['id']]
        if len(source['vertices']) > 4096 or len(source['triangles']) > 8192:
            raise ValueError('Worker geometry bound exceeded.')
        mesh = bpy.data.meshes.new(body['id'] + '-mesh')
        vertices = [tuple(BASIS.to_3x3() @ Vector(v)) for v in source['vertices']]
        mesh.from_pydata(vertices, [], source['triangles'])
        if mesh.validate(verbose=False):
            raise ValueError('Native mesh validation modified admitted geometry.')
        mesh.update()
        obj = bpy.data.objects.new(body['id'], mesh)
        scene.collection.objects.link(obj)
        obj.location = BASIS.to_3x3() @ Vector(body['transform']['translation'])
        x, y, z, w = body['transform']['rotation']
        rotation = Quaternion((w, x, y, z)).to_matrix().to_4x4()
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = (BASIS @ rotation @ BASIS.transposed()).to_quaternion()
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.rigidbody.object_add()
        rb = obj.rigid_body
        rb.type = 'PASSIVE' if body['mode'] == 'static' else 'ACTIVE'
        rb.kinematic = body['mode'] == 'kinematic'
        rb.collision_shape = 'SPHERE' if proxy['shape']['type'] == 'sphere' else 'BOX'
        rb.use_margin = True
        material = materials[proxy['material']]
        rb.friction = material['dynamic_friction']
        rb.restitution = material['restitution']
        rb.linear_damping = material['linear_damping']
        rb.angular_damping = material['angular_damping']
        rb.collision_margin = material['collision_margin']
        sleep = body.get('sleep',dict(enabled=False,initially_sleeping=False,linear_threshold=.4,angular_threshold=.5))
        rb.use_deactivation = sleep['enabled']
        rb.use_start_deactivated = sleep['initially_sleeping']
        rb.deactivate_linear_velocity = sleep.get('linear_threshold',.4)
        rb.deactivate_angular_velocity = sleep.get('angular_threshold',.5)
        if body['mode'] == 'kinematic':
            motion=source['motion']
            for key in motion['keys']:
                frame=1+key['frame']*world['fps']['numerator']*motion['fps']['denominator']/(world['fps']['denominator']*motion['fps']['numerator'])
                obj.location=BASIS.to_3x3() @ Vector(key['value'])
                obj.keyframe_insert(data_path='location',frame=frame)
            for curve in obj.animation_data.action.fcurves:
                for key in curve.keyframe_points:key.interpolation='LINEAR' if motion['interpolation']=='linear' else 'CONSTANT'
            obj.location=BASIS.to_3x3() @ Vector(body['transform']['translation'])
        if body['mode'] == 'dynamic':
            rb.mass = body['mass']['kilograms']
        obj.select_set(False)
    effectors=[]
    for force in world['forces']:
        vector=BASIS.to_3x3() @ Vector([x*force['strength'] for x in force['vector']])
        bpy.ops.object.effector_add(type='WIND', location=(0,0,0))
        effector=bpy.context.object;effector.name='physical-force-'+force['id']
        effector.rotation_euler=vector.to_track_quat('Z','Y').to_euler() if vector.length else (0,0,0)
        field=effector.field;field.shape='PLANE';field.flow=0;field.noise=0;field.falloff_power=0
        for frame,strength in [(1,0),(force['frame_range']['start']+2,vector.length*scene.render.fps),(force['frame_range']['end']+2,0)]:
            field.strength=strength;field.keyframe_insert(data_path='strength',frame=frame)
        for curve in effector.animation_data.action.fcurves:
            for key in curve.keyframe_points:key.interpolation='CONSTANT'
        effectors.append(dict(id=force['id'],object=effector.name,type=field.type,shape=field.shape,flow=field.flow,falloff_power=field.falloff_power,strength_per_newton=scene.render.fps))
    physics = scene.rigidbody_world
    if physics is None:
        raise ValueError('Native rigid-body world was not created.')
    fps = world['fps']['numerator'] / world['fps']['denominator']
    step = world['solver']['fixed_step']['numerator'] / world['solver']['fixed_step']['denominator']
    physics.substeps_per_frame = round(world['solver']['substeps'] / (fps * step))
    physics.solver_iterations = int(world['solver']['iterations'])
    cache = physics.point_cache
    cache.frame_start = 1
    cache.frame_end = scene.frame_end
    scene.frame_set(1)
    bpy.context.view_layer.update()
    starting_poses = sample_bodies(world['bodies'], initial=True)
    # The adapter packages physics_rigid's geometry helpers with this worker.
    native = blender_collision_bodies(world, starting_poses, job['meshes'])
    failure = initial_overlap_message(world, blender_bodies=native)
    if failure is not None:
        raise NativeFailure('PHYSICS_INITIAL_OVERLAP', failure)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'scene.blend'))
    with bpy.context.temp_override(scene=scene, point_cache=cache):
        outcome = bpy.ops.ptcache.bake(bake=True)
    if outcome != {'FINISHED'} or not cache.is_baked:
        raise ValueError('Native rigid-body point cache bake did not complete.')
    values = samples(scene, world['bodies'], range(scene.frame_end))
    check_trajectories(world, values, native)
    (root / 'states.json').write_bytes(canonical(dict(schema_version=1,
        kind='hatch-physics-samples', world_sha256=job['world_sha256'],
        frame_range=world['frame_range'], fps=world['fps'],
        fixture=job['fixture'], samples=values)))
    image=preview(root,scene,world['bodies'])
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'scene.blend'))
    return dict(ok=True, operation='simulate', backend=backend_identity(),
        native_bake_completed=True, native_cache_is_baked=cache.is_baked,
        native_cache_is_outdated=cache.is_outdated,
        cache_storage='embedded Blender point cache',
        sample_count=len(values), object_count=sum(obj.rigid_body is not None for obj in scene.objects),
        diagnostic_render=image,
        actual_substeps_per_frame=physics.substeps_per_frame,
        actual_solver_iterations=physics.solver_iterations,
        actual_fps=dict(numerator=scene.render.fps, denominator=scene.render.fps_base),
        actual_gravity_canonical=list(BASIS.to_3x3().transposed() @ scene.gravity),
        effective_mass_policy='explicit body mass; material density does not override body mass',
        seed_policy='recorded identity only; no stochastic parameter is used by this adapter',
        quality_policy='explicit admitted substeps/iterations; quality label does not retune solver',
        sphere_margin_policy='analytic sphere radius is inherent; nonzero additional skin is rejected',
        rigid_controls=dict(version=1,force_policy='Blender native WIND plane effector central force only',forces=world['forces'],effectors=effectors,
            bodies=[dict(id=body['id'],mode=body['mode'],kinematic=bpy.data.objects[body['id']].rigid_body.kinematic,
                sleep=dict(enabled=bpy.data.objects[body['id']].rigid_body.use_deactivation,
                    initially_sleeping=bpy.data.objects[body['id']].rigid_body.use_start_deactivated,
                    linear_threshold=bpy.data.objects[body['id']].rigid_body.deactivate_linear_velocity,
                    angular_threshold=bpy.data.objects[body['id']].rigid_body.deactivate_angular_velocity)) for body in world['bodies']]),
        actual_bodies=[dict(id=body['id'], type=bpy.data.objects[body['id']].rigid_body.type,
            shape=bpy.data.objects[body['id']].rigid_body.collision_shape,
            effective_mass=body['mass']['kilograms'] if body['mode']!='dynamic' else bpy.data.objects[body['id']].rigid_body.mass,
            friction=bpy.data.objects[body['id']].rigid_body.friction,
            restitution=bpy.data.objects[body['id']].rigid_body.restitution,
            linear_damping=bpy.data.objects[body['id']].rigid_body.linear_damping,
            angular_damping=bpy.data.objects[body['id']].rigid_body.angular_damping,
            collision_margin=bpy.data.objects[body['id']].rigid_body.collision_margin) for body in world['bodies']])


def reopen(root, job):
    # This exact path is generated by create() in the same private workspace.
    # The public adapter never accepts arbitrary .blend input files.
    bpy.ops.wm.open_mainfile(filepath=str(root / 'scene.blend'), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    cache = scene.rigidbody_world.point_cache
    if not cache.is_baked or cache.frame_end != job['world']['frame_range']['end']:
        raise ValueError('Saved native baked cache is missing or incomplete.')
    source = json.loads((root / 'states.json').read_bytes())
    count = len(source['samples'])
    # Reverse order proves cached seeking, rather than another sequential run.
    reread = samples(scene, job['world']['bodies'], reversed(range(count)))
    maximum = 0.
    for actual in reread:
        expected = source['samples'][actual['frame']]
        for left, right in zip(actual['bodies'], expected['bodies']):
            if left['id'] != right['id']:
                raise ValueError('Reopened body identity differs.')
            maximum = max(maximum, *(abs(a-b) for a, b in zip(left['translation'], right['translation'])))
            dot = abs(sum(a*b for a, b in zip(left['rotation'], right['rotation'])))
            maximum = max(maximum, abs(1. - dot))
    if maximum > 1e-5:
        raise ValueError('Reopened baked state differs from actual solver samples.')
    return dict(ok=True, operation='reopen', backend=backend_identity(),
                native_bake_completed=True, native_cache_is_baked=cache.is_baked,
                native_cache_is_outdated=cache.is_outdated, reversed_samples=count,
                maximum_replay_error=maximum, replay_tolerance=1e-5)


def replay_byte_count(value):
    """JSON Schema integer also permits finite integral-valued JSON floats."""
    if (type(value) not in (int, float) or not 0 <= value <= 256*1024*1024 or
        (type(value) is float and (not math.isfinite(value) or not value.is_integer()))):
        raise ValueError('Unbounded or nonintegral replay source size.')
    return int(value)


def replay_inputs(root, job):
    """Reject substitutions before loading our own generated .blend."""
    replay = job['replay']
    if set(replay) != {'cache_manifest_sha256', 'states_sha256', 'source_files',
                       'project_manifest', 'source_backend', 'meshes_sha256'}:
        raise ValueError('Unexpected replay binding.')
    source = root/'source-cache'
    payloads = {}
    # Descriptor relative, no-follow reads, including every ancestor.
    for item in replay['source_files']:
        if set(item) != {'path', 'bytes', 'sha256'}:
            raise ValueError('Invalid replay inventory.')
        byte_count = replay_byte_count(item['bytes'])
        parts = item['path'].split('/')
        if any(part in ('', '.', '..') for part in parts) or item['path'].startswith('/'):
            raise ValueError('Invalid replay source path.')
        fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd); fd = child
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            with os.fdopen(file_fd, 'rb') as stream:
                import stat
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size != byte_count:
                    raise ValueError('Unbounded replay source.')
                data = stream.read(byte_count+1)
                after = os.fstat(stream.fileno())
                if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) or len(data) != byte_count or hashlib.sha256(data).hexdigest() != item['sha256']:
                    raise ValueError('Replay source changed.')
        finally:
            os.close(fd)
        if item['path'] in payloads:
            raise ValueError('Duplicate replay source.')
        payloads[item['path']] = data
    manifest = json.loads(payloads['cache.json'])
    if (hashlib.sha256(payloads['cache.json']).hexdigest() != replay['cache_manifest_sha256'] or
        hashlib.sha256(payloads['states.json']).hexdigest() != replay['states_sha256'] or
        manifest['backend'] != replay['source_backend'] or manifest['backend']['id'] != 'pybullet' or
        manifest['world_sha256'] != job['world_sha256'] or
        hashlib.sha256(payloads['world.json']).hexdigest() != job['world_sha256'] or
        hashlib.sha256(canonical(job['meshes'])).hexdigest() != replay['meshes_sha256'] or
        {item['path'] for item in manifest['files']} | {'cache.json'} != set(payloads)):
        raise ValueError('Replay source identity mismatch.')
    for item in manifest['files']:
        if hashlib.sha256(payloads[item['path']]).hexdigest() != item['sha256'] or len(payloads[item['path']]) != item['bytes']:
            raise ValueError('Replay manifest mismatch.')
    states = json.loads(payloads['states.json'])
    if states['world_sha256'] != job['world_sha256']:
        raise ValueError('Replay states world mismatch.')
    expected = list(range(job['world']['frame_range']['end']))
    if [sample['frame'] for sample in states['samples']] != expected:
        raise ValueError('Replay requires every integer cached frame.')
    ids = [body['id'] for body in job['world']['bodies']]
    for sample in states['samples']:
        if [body['id'] for body in sample['bodies']] != ids:
            raise ValueError('Replay body identity mismatch.')
        for body in sample['bodies']:
            if not all(math.isfinite(v) for v in body['translation']+body['rotation']):
                raise ValueError('Nonfinite replay pose.')
    return states


def replay_scene(root, job):
    states = replay_inputs(root, job)
    bodies = job['world']['bodies']
    images = []
    if job['mode'] == 'render-replay':
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.preferences.filepaths.save_version = 0
        scene = bpy.context.scene
        scene.frame_start = 1
        scene.frame_end = len(states['samples'])
        scene['physics_scope'] = 'DIRECT solved-state replay; Blender rendering only'
        scene['source_cache_sha256'] = job['replay']['cache_manifest_sha256']
        scene['states_sha256'] = job['replay']['states_sha256']
        scene['source_backend'] = canonical(job['replay']['source_backend']).decode('utf-8')
        scene['interpolation_accuracy'] = 'not-established; only integer cached frames verified'
        scene.render.fps = int(job['world']['fps']['numerator'])
        scene.render.fps_base = float(job['world']['fps']['denominator'])
        for body in bodies:
            source = job['meshes'][body['id']]
            if len(source['vertices']) > 4096 or len(source['triangles']) > 8192:
                raise ValueError('Replay geometry bound exceeded.')
            mesh = bpy.data.meshes.new(body['id']+'-mesh')
            mesh.from_pydata([tuple(BASIS.to_3x3() @ Vector(v)) for v in source['vertices']], [], source['triangles'])
            if mesh.validate(verbose=False):
                raise ValueError('Replay mesh changed during native validation.')
            mesh.update()
            obj = bpy.data.objects.new(body['id'], mesh)
            scene.collection.objects.link(obj)
            obj.rotation_mode = 'QUATERNION'
            for sample in states['samples']:
                pose = next(item for item in sample['bodies'] if item['id'] == body['id'])
                obj.location = BASIS.to_3x3() @ Vector(pose['translation'])
                x,y,z,w = pose['rotation']
                obj.rotation_quaternion = (BASIS @ Quaternion((w,x,y,z)).to_matrix().to_4x4() @ BASIS.transposed()).to_quaternion()
                obj.keyframe_insert(data_path='location', frame=sample['frame']+1)
                obj.keyframe_insert(data_path='rotation_quaternion', frame=sample['frame']+1)
        scene.frame_set(1)
        # Setup camera, lights and neutral materials exactly once.
        # Transform all eight corners of each admitted mesh's local bounds at
        # every solved pose. Thin floors retain their actual vertical extent.
        import itertools
        corners = {}
        for body in bodies:
            vertices = job['meshes'][body['id']]['vertices']
            bounds = [(min(v[axis] for v in vertices), max(v[axis] for v in vertices)) for axis in range(3)]
            corners[body['id']] = [Vector(point) for point in itertools.product(*bounds)]
        view_rotation = (-Vector((1.,-1.4,1.1)).normalized()).to_track_quat('-Z','Y')
        view_inverse = view_rotation.inverted()
        projected_low = Vector((math.inf, math.inf, math.inf))
        projected_high = Vector((-math.inf, -math.inf, -math.inf))
        low = Vector((math.inf, math.inf, math.inf))
        high = Vector((-math.inf, -math.inf, -math.inf))
        for sample in states['samples']:
            for pose in sample['bodies']:
                origin = Vector(pose['translation'])
                x,y,z,w = pose['rotation']
                rotation = Quaternion((w,x,y,z))
                for corner in corners[pose['id']]:
                    point = BASIS.to_3x3() @ (origin + rotation @ corner)
                    projected = view_inverse @ point
                    for axis in range(3):
                        projected_low[axis] = min(projected_low[axis], projected[axis])
                        projected_high[axis] = max(projected_high[axis], projected[axis])
                        low[axis] = min(low[axis], point[axis])
                        high[axis] = max(high[axis], point[axis])
        center = view_rotation @ ((projected_low+projected_high)*.5)
        # Fixed square orthographic camera fits every transformed corner in
        # screen space, with 12 percent margin across the full trajectory.
        screen_span = max(projected_high.x-projected_low.x, projected_high.y-projected_low.y, 1.)
        ortho_scale = screen_span*1.12
        extent = max(1., (high-low).length*.5)
        scene['replay_camera_scope'] = 'complete cached trajectory and transformed actual mesh bounds'
        image = preview(root, scene, bodies, replay_framing=(center, extent, ortho_scale))
        frames = sorted({0, len(states['samples'])//2, len(states['samples'])-1})
        image['frame'] = 0; image['scope'] = 'DIRECT solved-state replay; neutral diagnostic only'
        images.append(image)
        for frame in frames[1:]:
            scene.frame_set(frame+1)
            name = 'preview-%04d.png' % frame
            scene.render.filepath = str(root/name)
            if bpy.ops.render.render(write_still=True) != {'FINISHED'}:
                raise ValueError('Replay render failed.')
            images.append(dict(image, frame=frame, path=name, sha256=hashlib.sha256((root/name).read_bytes()).hexdigest()))
        bpy.ops.wm.save_as_mainfile(filepath=str(root/'scene.blend'))
    else:
        if (root/'scene.blend').is_symlink():
            raise ValueError('Unsafe replay scene.')
        bpy.ops.wm.open_mainfile(filepath=str(root/'scene.blend'), load_ui=False, use_scripts=False)
        scene = bpy.context.scene
    if (scene.rigidbody_world is not None or scene.get('source_cache_sha256') != job['replay']['cache_manifest_sha256'] or
        scene.get('states_sha256') != job['replay']['states_sha256'] or
        scene.get('source_backend') != canonical(job['replay']['source_backend']).decode('utf-8') or
        {obj.name for obj in scene.objects if obj.type == 'MESH'} != {body['id'] for body in bodies}):
        raise ValueError('Saved replay native identity differs.')
    for body in bodies:
        obj = bpy.data.objects[body['id']]
        source = job['meshes'][body['id']]
        if obj.rigid_body is not None or len(obj.data.vertices) != len(source['vertices']) or len(obj.data.polygons) != len(source['triangles']):
            raise ValueError('Replay geometry/native solver identity differs.')
        for vertex, expected in zip(obj.data.vertices, source['vertices']):
            if (vertex.co - BASIS.to_3x3() @ Vector(expected)).length > 1e-6:
                raise ValueError('Reopened actual mesh vertices differ.')
        if [list(face.vertices) for face in obj.data.polygons] != source['triangles']:
            raise ValueError('Reopened actual mesh topology differs.')
    actual = samples(scene, bodies, reversed(range(len(states['samples']))))
    maximum = 0.
    for sample in actual:
        reference = states['samples'][sample['frame']]
        for pose, expected in zip(sample['bodies'], reference['bodies']):
            maximum = max(maximum, max(abs(a-b) for a,b in zip(pose['translation'], expected['translation'])))
            # q and -q encode the identical rotation.
            maximum = max(maximum, min(max(abs(a-b) for a,b in zip(pose['rotation'], expected['rotation'])),
                                       max(abs(a+b) for a,b in zip(pose['rotation'], expected['rotation']))))
    if maximum > 1e-5:
        raise ValueError('Native replay cached poses differ.')
    return dict(ok=True, operation=job['mode'], backend=backend_identity(),
                verified_frames=len(actual), maximum_replay_error=maximum,
                source_cache_sha256=job['replay']['cache_manifest_sha256'],
                states_sha256=job['replay']['states_sha256'], previews=images,
                worker_sha256=job['worker_sha256'], world_sha256=job['world_sha256'],
                source_backend=job['replay']['source_backend'],
                blend_sha256=hashlib.sha256((root/'scene.blend').read_bytes()).hexdigest(),
                scope='DIRECT solved-state replay; Blender rendering only', artistic_review='not-performed')


def main():
    root, job = checked_job(sys.argv[sys.argv.index('--') + 1])
    if tuple(bpy.app.version) != (4, 5, 3) or bpy.app.build_hash.decode('ascii') != '67807e1800cc':
        raise ValueError('Only actually tested Blender 4.5.3 build67807e1800cc is admitted.')
    if job['mode'] == 'simulate':
        result = create(root, job)
    elif job['mode'] == 'reopen':
        result = reopen(root, job)
    elif job['mode'] in ('render-replay', 'reopen-replay'):
        result = replay_scene(root, job)
    else:
        result = consumption_control(root, job)
    emit(root, result)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        root=Path(__file__).resolve().parent
        if root.name.startswith('hatch-physics-prepared-'):
            error = dict(code=getattr(exc,'code','PHYSICS_BACKEND_CRASH'),
                message=str(exc)[:2048],last_valid_frame=LAST_VALID_FRAME,
                category=('invalid-input' if getattr(exc,'code',None) == 'PHYSICS_INITIAL_OVERLAP' else
                          'numerical-instability' if isinstance(exc,NativeFailure) else 'backend-crash'),
                cache_valid=False,recoverable=False)
            if isinstance(exc,NativeFailure) and exc.body_ids is not None:
                error['body_ids'] = exc.body_ids
            emit(root,dict(ok=False,error=error))
        raise
