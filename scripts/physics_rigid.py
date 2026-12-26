"""Bounded physical controls shared by admission and native source compilation.

This module never imports or runs a solver. Native Scene3D owns authored tracks;
rigid-body motion is an explicit animation authority, never a dynamic trajectory.
"""
from copy import deepcopy
import math
from fractions import Fraction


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


def overlap(first, second):
    """Return how deep two bodies' colliders are inside each other, in meters.

    Zero is exact contact; a negative value means they are apart. The depth is
    the shortest push that separates them. It is exact for spheres and boxes at
    any rotation: every direction that can give the shortest push is measured.
    """
    offset = [b-a for a,b in zip(first['transform']['translation'], second['transform']['translation'])]
    shapes = [body['colliders'][0]['shape'] for body in (first,second)]
    axes = [[] if shape['type'] == 'sphere' else _axes(body['transform']['rotation']) for body,shape in zip((first,second),shapes)]
    directions = [*axes[0], *axes[1]]
    if not directions:
        directions = [offset]
    elif all(axes):
        directions += [[a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]] for a in axes[0] for b in axes[1]]
    else:
        # The sphere may touch an edge or corner: add the way to the box's nearest point.
        box = 0 if axes[0] else 1
        excess = []
        for axis,size in zip(axes[box], shapes[box]['size']):
            along = sum(a*b for a,b in zip(axis, offset))
            excess.append(math.copysign(max(0., abs(along)-size/2), along))
        directions.append([sum(axis[i]*x for axis,x in zip(axes[box], excess)) for i in range(3)])
    depths = []
    for direction in directions:
        length = math.hypot(*direction)
        if length == 0:
            continue  # Parallel edges, or a center inside the box; the faces decide.
        direction = [component / length for component in direction]
        reach = sum(shape['radius'] if not own else
                    sum(abs(sum(a*b for a,b in zip(axis, direction)))*size/2 for axis,size in zip(own, shape['size']))
                    for own,shape in zip(axes, shapes))
        depths.append(reach-abs(sum(a*b for a,b in zip(direction, offset))))
    # Only spheres that share a center have no direction left.
    return min(depths, default=sum(shape.get('radius', 0) for shape in shapes))


def _axes(rotation):
    norm = math.hypot(*rotation)
    x,y,z,w = (value/norm for value in rotation)
    return [[1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)],
            [2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)],
            [2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)]]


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
