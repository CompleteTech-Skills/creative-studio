"""Bounded physical controls shared by admission and native source compilation.

This module never imports or runs a solver. Native Scene3D owns authored tracks;
rigid-body motion is an explicit animation authority, never a dynamic trajectory.
"""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations
import math
from struct import Struct


_FLOAT32 = Struct('=f')
# Blender's Bullet pushes by about a fifth of the overlap per step.
MAX_OVERLAP_SPEED = .25
MAX_OVERLAP_SHARE = .1


def volume(shape):
    if shape['type'] == 'sphere':
        return 4 * math.pi * shape['radius']**3 / 3
    if shape['type'] == 'box':
        return math.prod(shape['size'])
    raise ValueError('Density mass currently requires a primitive sphere or box.')


def density_mass(body, density):
    """Return an explicit mass/inertia assignment; never mutate caller data."""
    if type(density) not in (int, float) or not math.isfinite(density) or not 0 < density <= 1e12:
        raise ValueError('Density must be finite and positive.')
    if body['mode'] != 'dynamic' or len(body['colliders']) != 1 or any(body['mass']['center_of_mass']):
        raise ValueError('Density assignment needs one dynamic primitive.')
    result = deepcopy(body)
    shape = body['colliders'][0]['shape']
    mass = density * volume(shape)
    if not math.isfinite(mass) or not .001 <= mass <= 1e6:
        raise ValueError('Derived mass exceeds native admission.')
    if shape['type'] == 'sphere':
        diagonal = [.4 * mass * shape['radius']**2] * 3
    else:
        x,y,z = shape['size']
        diagonal = [mass*(y*y+z*z)/12, mass*(x*x+z*z)/12, mass*(x*x+y*y)/12]
    result['mass'].update(kilograms=mass, inertia=[[diagonal[i] if i == j else 0 for j in range(3)] for i in range(3)])
    return result


def overlap(first, second, *, float32_contact=False):
    """Return how deep two bodies' colliders are inside each other, in meters.

    Zero is exact contact; a negative value means they are apart. The depth is
    the shortest push that separates them. It is exact for spheres and boxes at
    any rotation: every direction that can give the shortest push is measured.
    """
    def measured_depth(depth, normal):
        if not float32_contact or depth <= 0:
            return depth
        # Each center component and half extent can round by half a
        # float32 ulp. The sum of projected half extents is exactly the
        # depth plus the projected center distance, even for rotated boxes.
        reach = depth + abs(_dot(normal, offset))
        centers = sum(abs(v*n) for body in (first, second)
                      for v,n in zip(body['transform']['translation'], normal))
        # A fixed meter threshold would hide real overlaps of small bodies.
        tolerance = 2.**-24*(centers+reach)
        return 0. if depth <= tolerance else depth

    offset = [b-a for a,b in zip(first['transform']['translation'], second['transform']['translation'])]
    shapes = [body['colliders'][0]['shape'] for body in (first,second)]
    axes = [[] if shape['type'] == 'sphere' else _axes(body['transform']['rotation']) for body,shape in zip((first,second),shapes)]
    if not any(axes):
        distance = math.hypot(*offset)
        normal = [v/distance for v in offset] if distance else [1.,0.,0.]
        return measured_depth(sum(shape['radius'] for shape in shapes) - distance, normal)
    directions = [*axes[0], *axes[1]]
    if not all(axes):
        # The sphere may touch an edge or corner: add the way to the box's nearest point.
        box = 0 if axes[0] else 1
        excess = []
        for axis,size in zip(axes[box], shapes[box]['size']):
            along = _dot(axis, offset)
            excess.append(math.copysign(max(0., abs(along)-size/2), along))
        directions.append([sum(axis[i]*x for axis,x in zip(axes[box], excess)) for i in range(3)])
    half_sizes = [[size/2 for size in shape['size']] if own else [shape['radius']]
                  for own, shape in zip(axes, shapes)]
    depth, normal = math.inf, None
    for direction in directions:
        length = math.hypot(*direction)
        if length:
            unit = [v/length for v in direction]
            candidate = _projected_depth(unit, axes, half_sizes, offset)
            if candidate < depth:
                depth, normal = candidate, unit
    if all(axes):
        edge, unit = _edge_depth(first, second, axes, half_sizes, offset)
        if edge < depth:
            depth, normal = edge, unit
    return measured_depth(depth, normal)


def _dot(left, right):
    return sum(a*b for a,b in zip(left, right))


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _projected_depth(direction, axes, half_sizes, offset):
    reach = sum(sum(abs(_dot(axis, direction))*half for axis,half in zip(own, sizes))
                if own else sizes[0] for own,sizes in zip(axes, half_sizes))
    return reach - abs(_dot(direction, offset))


def _edge_depth(first, second, axes, half_sizes, offset):
    rotations = [body['transform']['rotation'] for body in (first, second)]
    if rotations[0] == rotations[1] or all(a == -b for a,b in zip(*rotations)):
        return math.inf, None  # For identical box bases the face axes suffice.
    depth, normal = math.inf, None
    exact_axes = None
    for i, a in enumerate(axes[0]):
        for j, b in enumerate(axes[1]):
            direction = _cross(a, b)
            length = math.hypot(*direction)
            # Keep the normalization factor below eight on the float path.
            if length >= .125:
                candidate = _projected_depth([v/length for v in direction], axes, half_sizes, offset)
            else:
                # Cancellation in a short cross product is amplified by
                # normalization. Keep the rotation matrices, cross product
                # and projections exact until the final conversion to meters.
                if exact_axes is None:
                    exact_axes = [_axes(list(map(Fraction, q))) for q in rotations]
                    exact_sizes = [list(map(Fraction, sizes)) for sizes in half_sizes]
                    exact_offset = [Fraction(y)-Fraction(x) for x,y in zip(
                        first['transform']['translation'], second['transform']['translation'])]
                edge = _cross(exact_axes[0][i], exact_axes[1][j])
                scale = max(map(abs, edge))
                if not scale:
                    continue  # The edges are exactly parallel.
                direction = [v/scale for v in edge]
                length = math.hypot(*direction)
                candidate = _projected_depth(direction, exact_axes, exact_sizes, exact_offset)/length
            if candidate < depth:
                depth, normal = candidate, [v/length for v in direction]
    return depth, normal


def _axes(rotation):
    x,y,z,w = rotation
    factor = 2 / (x*x + y*y + z*z + w*w)
    return [[1-factor*(y*y+z*z), factor*(x*y+z*w), factor*(x*z-y*w)],
            [factor*(x*y-z*w), 1-factor*(x*x+z*z), factor*(y*z+x*w)],
            [factor*(x*z+y*w), factor*(y*z-x*w), 1-factor*(x*x+y*y)]]


def _dimensions(body):
    shape = body['colliders'][0]['shape']
    return shape['size'] if shape['type'] == 'box' else [2*shape['radius']]


def initial_overlap_message(world, *, blender_bodies=None):
    """Describe the first disallowed initial overlap, if any."""
    solver = world['solver']
    step = float(Fraction(solver['fixed_step']['numerator'], solver['fixed_step']['denominator']) / solver['substeps'])
    slop = solver.get('stability', {}).get('contact_penetration_tolerance', 0)
    declared = world['bodies']
    bodies = declared if blender_bodies is None else blender_bodies
    thickness = {body['id']: min(_dimensions(body)) for body in declared}
    # Joint and collision-mask controls are refused by world admission.
    for first, second in combinations(bodies, 2):
        if 'dynamic' not in (first['mode'], second['mode']):
            continue
        allowed = slop + min(step*MAX_OVERLAP_SPEED,
                             min(thickness[first['id']], thickness[second['id']])*MAX_OVERLAP_SHARE)
        depth = overlap(first, second)
        # Allow a few rounding errors at the pair's geometric scale. The
        # allowance must not grow with the absolute position in the world.
        scale = max(allowed, *_dimensions(first), *_dimensions(second),
                    *(abs(a-b) for a,b in zip(first['transform']['translation'], second['transform']['translation'])))
        if depth > allowed + 64*math.ulp(scale):
            where = ' in Blender' if blender_bodies is not None else ''
            return ('Bodies %s and %s start %.6g m inside each other%s; at most %.6g m is allowed at this solver step. Move them apart.' %
                    (first['id'], second['id'], depth, where, allowed))
    return None


def _float32(value):
    return _FLOAT32.unpack(_FLOAT32.pack(value))[0]


def blender_collision_bodies(world, poses, meshes):
    """Build Blender's origin-centered collision primitives at the first native poses."""
    native = []
    for body, pose in zip(world['bodies'], poses):
        # Mesh coordinates and bounds differences are single precision in
        # Blender. Its change of basis is just a signed permutation, so the
        # dimensions can be reconstructed in the retained pose's Y-up basis.
        size = [_float32(_float32(max(axis)) - _float32(min(axis)))
                for axis in zip(*meshes[body['id']]['vertices'])]
        shape = body['colliders'][0]['shape']
        actual = dict(type='box', size=size) if shape['type'] == 'box' else dict(type='sphere', radius=max(size)/2)
        native.append(dict(id=body['id'], mode=body['mode'], transform=pose,
                           colliders=[dict(shape=actual)]))
    return native


def blender_initial_overlap(world, poses, meshes):
    return initial_overlap_message(world, blender_bodies=blender_collision_bodies(world, poses, meshes))


def sleep_settings(body):
    return body.get('sleep', dict(enabled=False, initially_sleeping=False,
        linear_threshold=.4, angular_threshold=.5))


def sample_translation(motion, time):
    """Evaluate the bounded native linear/step translation track on exact time."""
    coordinate = time * Fraction(int(motion['fps']['numerator']), int(motion['fps']['denominator']))
    keys = motion['keys']
    if coordinate <= keys[0]['frame']:
        return list(keys[0]['value'])
    for left,right in zip(keys,keys[1:]):
        if coordinate <= right['frame']:
            if motion['interpolation'] == 'step':
                return list(right['value'] if coordinate == right['frame'] else left['value'])
            alpha = float((coordinate-left['frame'])/(right['frame']-left['frame']))
            return [a+(b-a)*alpha for a,b in zip(left['value'],right['value'])]
    return list(keys[-1]['value'])


def compile_motion(body, clip, world, fail):
    """Admit the actual Scene3D animation document, not untyped key metadata."""
    clip=deepcopy(clip)
    clip['fps']={key:int(value) for key,value in clip['fps'].items()}
    clip['duration_frames']=int(clip['duration_frames'])
    for track in clip['tracks']:
        for key in track['keys']:key['frame']=int(key['frame'])
    fail(clip['kind'] == 'scene3d-animation' and clip['id'] == body['animation'], 'Kinematic animation identity differs.')
    fail(not clip['bindings'] and not clip['dependencies'] and len(clip['tracks']) == 1,
         'This native kinematic profile needs one independent translation track.')
    track = clip['tracks'][0]
    step=Fraction(world['solver']['fixed_step']['numerator'],world['solver']['fixed_step']['denominator'])/world['solver']['substeps']
    solver_steps=math.ceil(Fraction((world['frame_range']['end']-1)*world['fps']['denominator'],world['fps']['numerator'])/step)
    fail(len(track['keys'])*solver_steps <= 5_000_000, 'Kinematic track evaluation exceeds bounded operation budget.')
    fail(track['target'] == body['id'] and track['property'] == 'translation' and
         track['interpolation'] in ('linear','step'), 'Kinematic track must own this exact body translation.')
    duration = Fraction(clip['duration_frames']*clip['fps']['denominator'], clip['fps']['numerator'])
    last = solver_steps*step
    fail(duration >= last and track['keys'][0]['frame'] == 0 and
         track['keys'][-1]['frame'] >= last*Fraction(clip['fps']['numerator'],clip['fps']['denominator']),
         'Kinematic native track must cover the complete requested time range.')
    for left,right in zip(track['keys'],track['keys'][1:]):
        duration=step if track['interpolation']=='step' else Fraction(right['frame']-left['frame'],1)*Fraction(clip['fps']['denominator'],clip['fps']['numerator'])
        fail(math.sqrt(sum((b-a)**2 for a,b in zip(left['value'],right['value'])))/float(duration)<=50, 'Kinematic motion exceeds the 50 m/s bounded native speed profile.')
    fail(track['keys'][0]['value'] == body['transform']['translation'], 'Kinematic initial pose differs from native scene.')
    fail(all(max(map(abs,key['value'])) <= 10000 for key in track['keys']), 'Kinematic motion exceeds world bounds.')
    return dict(fps=deepcopy(clip['fps']), keys=deepcopy(track['keys']), interpolation=track['interpolation'])
