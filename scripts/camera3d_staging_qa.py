"""Check the staging of a multi-shot sequence: blocked sight lines and crossed axes.

`check_staging` reports `CAM_OCCLUDED` when an obstacle comes between the camera and
its subject, and `CAM_AXIS_CROSS` when a cut moves the camera to the other side of the
line between two actors. Each warning names the exact frame and suggests a camera
offset that was tested against the same rules. `scene_shot` reads one shot from
Scene3D, with its own camera or with evaluated Camera3D states. Coordinates are
canonical: right-handed, +Y up, meters, camera-local -Z forward. Nothing is rendered
and no authored document is changed.
"""
from __future__ import annotations

from itertools import groupby
import math
from pathlib import Path

import numpy as np

from rig_errors import RigError, require

MAX_SHOTS = 4096
MAX_SAMPLES = 20_000            # evaluated frames over the whole sequence
MAX_OBSTACLES = 10_000          # per sample
MAX_TRIANGLES = 1_000_000       # over all distinct obstacles
MAX_WORK = 50_000_000           # obstacles plus triangles visited, per check and again for suggestions
MAX_COORDINATE_M = 1e5
# Nodes that carry no surface to look into; a group's children are judged themselves.
NON_SOLID = frozenset(('root', 'group', 'camera', 'light', 'environment_volume', 'socket', 'constraint_target', 'locator'))
_EPSILON = 1e-9
_NUDGE_STEPS = 30
# Tried in this order at each distance: (right, up, toward the subject).
_NUDGE_DIRECTIONS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (-1, 1, 0),
                              (1, 0, 1), (-1, 0, 1), (0, 1, 1)], dtype=float)
_NUDGE_DIRECTIONS /= np.linalg.norm(_NUDGE_DIRECTIONS, axis=1)[:, None]
# Corners in (x, y, z) binary order, two triangles per face.
_BOX = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
                 (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])


def _require(condition, message, code='CAMERA_STAGING_INPUT', **details):
    require(condition, code, message, stage='camera3d-staging', **details)


def _number(value, name, low, high):
    # Comparison alone rejects NaN and infinity, and is safe for huge integers.
    _require(isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high,
             f'{name} must be a finite number in [{low:g},{high:g}].')
    return float(value)


def _array(value, name, shape, *, kinds='iuf', limit=MAX_COORDINATE_M):
    """A bounded numeric array; None in `shape` accepts any length."""
    try:
        result = np.asarray(value)
    except (TypeError, ValueError, OverflowError, RecursionError):
        result = None
    _require(result is not None and result.dtype.kind in kinds and result.ndim == len(shape)
             and all(want in (None, size) for want, size in zip(shape, result.shape))
             and bool(np.all(np.abs(result.astype(float)) <= limit)), f'{name} has the wrong shape or an invalid number.')
    return result


def _identifier(value, name):
    _require(isinstance(value, str) and 0 < len(value) <= 128, f'{name} must be a string of 1..128 characters.')
    return value


def _fields(value, name, *choices):
    _require(isinstance(value, dict) and any(set(value) == set(fields) for fields in choices),
             f'{name} needs exactly these fields: '+' or '.join(', '.join(fields) for fields in choices)+'.')


def _sequence(value, name, low, high):
    _require(isinstance(value, (list, tuple)) and low <= len(value) <= high, f'{name} must be a list of {low}..{high} items.')
    return value


# Sight lines ---------------------------------------------------------------

def _corners(minimum, maximum):
    return np.array([(x, y, z) for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1])
                     for z in (minimum[2], maximum[2])], dtype=float)


def _dot(a, b):
    return np.einsum('...i,...i', a, b)


def _touches(triangles, start, end, radius):
    """Whether a capsule around the segment touches any triangle; `triangles` is (n, 3, 3)."""
    low, high = np.minimum(start, end)-radius, np.maximum(start, end)+radius
    near = np.all((triangles.min(axis=1) <= high+_EPSILON) & (triangles.max(axis=1) >= low-_EPSILON), axis=1)
    triangles = triangles[near]
    if not len(triangles):
        return False
    along = end-start
    # Nearest points of the segment and each edge. A sight line in the plane of a triangle
    # either meets an edge or has an end inside, so these two cases cover it.
    origin, edge = triangles, np.roll(triangles, -1, axis=1)-triangles
    offset = start-origin
    a, b, c = float(along @ along), edge @ along, offset @ along
    e, f = _dot(edge, edge), _dot(edge, offset)
    with np.errstate(divide='ignore', invalid='ignore'):
        slant = a*e-b*b
        s = np.where(slant > 1e-12*a*e, np.clip((b*f-c*e)/slant, 0, 1), 0)
        t = np.where(e > 0, np.clip((b*s+f)/e, 0, 1), 0)
    s = np.clip((b*t-c)/a, 0, 1)
    gap = offset+s[..., None]*along-t[..., None]*edge
    if np.any(_dot(gap, gap) <= (radius+_EPSILON)**2):
        return True
    # Otherwise the segment pierces a face, or one of its ends is near the inside of one.
    normal = np.cross(edge[:, 0], edge[:, 1])
    length = np.linalg.norm(normal, axis=1)
    solid = length > 0
    normal, origin, edge = normal[solid]/length[solid, None], origin[solid], edge[solid]
    inward = np.cross(normal[:, None], edge)
    heights = [_dot(point-origin[:, 0], normal) for point in (start, end)]
    def inside(points):
        return np.all(_dot(points[:, None]-origin, inward) >= 0, axis=1)
    for point, height in zip((start, end), heights):
        if np.any((np.abs(height) <= radius+_EPSILON) & inside(np.broadcast_to(point, normal.shape))):
            return True
    through = heights[0]*heights[1] < 0
    with np.errstate(divide='ignore', invalid='ignore'):
        share = np.where(through, heights[0]/(heights[0]-heights[1]), 0)
    return bool(np.any(through & inside(start+share[:, None]*along)))


class _Budget:
    def __init__(self):
        self.left = MAX_WORK

    def spend(self, amount):
        self.left -= amount
        return self.left >= 0


class _Obstacles:
    """The obstacles of one sample, with their boxes for a fast first test."""

    def __init__(self, items):
        self.items = items
        self.low = np.array([item[2] for item in items]).reshape(-1, 3)
        self.high = np.array([item[3] for item in items]).reshape(-1, 3)

    def blocking(self, start, end, radius, budget, *, first=False):
        """IDs of the obstacles a sight line touches, or None when the work budget is spent."""
        if not budget.spend(1+len(self.items)):
            return None
        if not self.items:
            return []
        delta = end-start
        reach = radius+_EPSILON
        enter, leave = np.zeros(len(self.items)), np.ones(len(self.items))
        for axis in range(3):
            low, high = self.low[:, axis]-reach, self.high[:, axis]+reach
            if abs(delta[axis]) < 1e-12:        # shorter than any step; dividing by it could overflow
                outside = (start[axis] < low) | (start[axis] > high)
                enter[outside], leave[outside] = 1., 0.
            else:
                one, two = (low-start[axis])/delta[axis], (high-start[axis])/delta[axis]
                enter, leave = np.maximum(enter, np.minimum(one, two)), np.minimum(leave, np.maximum(one, two))
        found = []
        for index in np.flatnonzero(enter <= leave):
            name, triangles = self.items[index][:2]
            if not budget.spend(len(triangles)):
                return None
            if _touches(triangles, start, end, radius):
                found.append(name)
                if first:
                    break
        return found


# Input ---------------------------------------------------------------------

class _Sample:
    """One evaluated frame: camera, subject, the two actors and the obstacles."""

    def __init__(self, value, has_line, build):
        _fields(value, 'Each sample', ('frame', 'world_matrix', 'projection', 'subject_m', 'line_m', 'obstacles'))
        _require(type(value['frame']) is int and 0 <= value['frame'] <= 10_000_000, 'frame must be an integer from 0 to 10000000.')
        _require(isinstance(value['projection'], str) and value['projection'] in ('perspective', 'orthographic'),
                 'projection must be perspective or orthographic.')
        _require((value['line_m'] is not None) == has_line, 'line_m must hold both actor positions exactly when the shot names a line.')
        self.frame, self.obstacles = value['frame'], build(value['obstacles'])
        matrix = _array(value['world_matrix'], 'world_matrix', (4, 4)).astype(float)
        rotation = matrix[:3, :3]
        _require(np.allclose(matrix[3], (0, 0, 0, 1), rtol=0, atol=1e-9) and np.linalg.det(rotation) > 0
                 and np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6),
                 'world_matrix must be a camera position and rotation without scale.')
        self.position, self.backward = matrix[:3, 3], rotation[:, 2]
        self.parallel = value['projection'] == 'orthographic'
        self.subject = _array(value['subject_m'], 'subject_m', (3,)).astype(float)
        self.line = _array(value['line_m'], 'line_m', (2, 3)).astype(float) if has_line else None
        self.length = float(np.linalg.norm(self.subject-self.eye(self.subject)))
        _require(self.length > 1e-6, 'The camera stands on its subject.')

    def eye(self, point, offset=0.):
        """Where the view of `point` comes from; parallel projection has no single position."""
        position = self.position+offset
        return point+((position-point) @ self.backward)*self.backward if self.parallel else position

    def across(self, offset=0.):
        """Signed distance from the axis plane, its unit normal and the angle off the axis, or None."""
        if self.line is None:
            return None
        direction = self.line[1]-self.line[0]
        normal = np.array((direction[2], 0., -direction[0]))        # +Y x direction
        length = float(np.linalg.norm(normal))
        if length < 1e-3:
            return None         # one actor above the other: there is no left and right to keep
        normal /= length
        middle = (self.line[0]+self.line[1])/2
        view = self.eye(middle, offset)-middle
        distance, reach = float(view @ normal), float(np.linalg.norm(view))
        return distance, normal, math.asin(max(-1., min(1., distance/reach))) if reach > 1e-9 else 0.


class _Shot:
    def __init__(self, value, build, seen, neutral):
        _fields(value, 'Each shot', ('id', 'line', 'samples'))
        self.id, line = _identifier(value['id'], 'Shot id'), value['line']
        _require(self.id not in seen, 'Shot ids must be unique.')
        seen.add(self.id)
        if line is not None:
            line = [_identifier(name, 'Each actor on the line') for name in _sequence(line, 'line', 2, 2)]
            _require(line[0] != line[1], 'line must name two different actors.')
        samples = _sequence(value['samples'], 'samples', 1, MAX_SAMPLES)
        self.samples = [_Sample(sample, line is not None, build) for sample in samples]
        _require(all(a.frame < b.frame for a, b in zip(self.samples, self.samples[1:])), 'Sample frames must increase.')
        if line is not None and line[0] > line[1]:
            # The same two actors give the same axis whichever is named first.
            line = line[::-1]
            for sample in self.samples:
                sample.line = sample.line[::-1]
        self.line, self.neutral, self.offset = line, neutral, np.zeros(3)
        self.blocked = []

    def side(self, index, offset=0.):
        """+1 or -1 for the camera's side of the axis at one sample; 0 on or without an axis."""
        measured = self.samples[index].across(offset)
        return 0 if measured is None or abs(measured[2]) <= self.neutral else int(math.copysign(1, measured[2]))


def _builder():
    """Convert obstacle records once, however many samples share them."""
    known, left = {}, [MAX_TRIANGLES]

    def convert(item):
        if id(item) in known:
            return known[id(item)]
        _fields(item, 'Each obstacle', ('id', 'minimum', 'maximum'), ('id', 'vertices_m', 'triangles'))
        name = _identifier(item['id'], 'Obstacle id')
        if 'minimum' in item:
            low, high = (_array(item[key], key, (3,)).astype(float) for key in ('minimum', 'maximum'))
            _require(bool(np.all(low <= high)), 'Obstacle bounds are inverted.', asset=name)
            triangles = _corners(low, high)[_BOX]
        else:
            faces = item['triangles']
            _require(isinstance(faces, (list, tuple, np.ndarray)) and 0 < len(faces) <= left[0],
                     'Obstacles need 1 or more triangles and stay within the sequence limit.', 'CAMERA_STAGING_LIMIT',
                     expected=MAX_TRIANGLES)
            vertices = _array(item['vertices_m'], 'vertices_m', (None, 3)).astype(float)
            faces = _array(faces, 'triangles', (None, 3), kinds='iu', limit=2**53)
            _require(len(vertices) > 0 and faces.min() >= 0 and faces.max() < len(vertices),
                     'triangles must index the listed vertices.', asset=name)
            triangles = vertices[faces]
        left[0] -= len(triangles)
        _require(left[0] >= 0, 'The sequence has too many obstacle triangles.', 'CAMERA_STAGING_LIMIT', expected=MAX_TRIANGLES)
        known[id(item)] = name, triangles, triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        return known[id(item)]

    def build(items):
        items = [convert(item) for item in _sequence(items, 'obstacles', 0, MAX_OBSTACLES)]
        _require(len({item[0] for item in items}) == len(items), 'Obstacle ids must be unique within a sample.')
        return _Obstacles(items)
    return build


# Suggestions ---------------------------------------------------------------

def _suggest(shot, wanted, following, radius, reach, budget):
    """The first tested offset that repairs a whole shot, or None.

    `wanted` is the side the previous shot leaves the camera on, and `following` the side
    an unbroken next cut needs; 0 asks for nothing.
    """
    order = list(shot.samples)

    def accepted(offset):
        if wanted*shot.side(0, offset) < 0 or following*shot.side(-1, offset) < 0:
            return False
        for index, sample in enumerate(order):
            eye = sample.eye(sample.subject, offset)
            # Stay in front of the subject: at most half the distance may go.
            blocked = (float(np.linalg.norm(sample.subject-eye)) < sample.length/2
                       or sample.obstacles.blocking(eye, sample.subject, radius, budget, first=True) != [])
            if blocked:
                # The sample that refuses one offset usually refuses the next one too.
                order.insert(0, order.pop(index))
                return False
        return True

    base = np.zeros(3)
    if wanted*shot.side(0) < 0:
        if shot.samples[0].parallel:
            return None         # moving a parallel camera does not change its side
        distance, normal, _ = shot.samples[0].across()
        base = np.round(-2*distance*normal, 4)
    if accepted(base):
        return base
    sample = next((s for s, names in zip(shot.samples, shot.blocked) if names), shot.samples[0])
    forward = sample.subject-sample.eye(sample.subject, base)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0., 1., 0.))
    length = float(np.linalg.norm(right))
    right = right/length if length > 1e-6 else np.array((1., 0., 0.))
    axes = _NUDGE_DIRECTIONS @ np.stack((right, np.cross(right, forward), forward))
    for step in range(1, _NUDGE_STEPS+1):
        for axis in axes:
            if budget.left < 0:
                return None
            offset = np.round(base+reach*step/_NUDGE_STEPS*axis, 4)
            if accepted(offset):
                return offset
    return None


# Report --------------------------------------------------------------------

def check_staging(shots, *, sight_radius_m=.05, neutral_angle_rad=math.radians(2), max_nudge_m=3.):
    """Check shots in cutting order. See `references/camera3d-staging-qa.md` for the records.

    The report is `ok` when it has no warnings. `nudge_m` is a world offset for the camera
    during the whole shot, or None when no tested offset repairs it. Applying every
    suggestion leaves a sequence without warnings, unless one of them is None.
    """
    radius = _number(sight_radius_m, 'sight_radius_m', 0, 100)
    neutral = _number(neutral_angle_rad, 'neutral_angle_rad', 0, math.pi/4)
    reach = _number(max_nudge_m, 'max_nudge_m', 0, 1000)
    _sequence(shots, 'shots', 1, MAX_SHOTS)
    _require(sum(len(shot['samples']) for shot in shots if isinstance(shot, dict)
                 and isinstance(shot.get('samples'), (list, tuple))) <= MAX_SAMPLES,
             'The sequence has too many samples.', 'CAMERA_STAGING_LIMIT', expected=MAX_SAMPLES,
             correction='Sample fewer frames or check fewer shots at once.')
    build, seen, budget = _builder(), set(), _Budget()
    staged = [_Shot(shot, build, seen, neutral) for shot in shots]
    for shot in staged:
        for sample in shot.samples:
            names = sample.obstacles.blocking(sample.eye(sample.subject), sample.subject, radius, budget)
            _require(names is not None, 'The sight lines exceed the work budget.', 'CAMERA_STAGING_LIMIT', expected=MAX_WORK,
                     correction='Sample fewer frames, simplify the meshes or leave out distant obstacles.')
            shot.blocked.append(names)
    cuts = []
    for before, after in zip(staged, staged[1:]):
        same = before.line is not None and before.line == after.line
        measured = same and None not in (before.samples[-1].across(), after.samples[0].across())
        sides = before.side(-1)*after.side(0) if measured else None
        cuts.append({None: 'not-compared', 0: 'neutral', 1: 'kept', -1: 'crossed'}[sides])
    budget, warnings, rows = _Budget(), [], []
    for index, shot in enumerate(staged):
        before = staged[index-1] if index else None
        incoming, outgoing = cuts[index-1] if index else 'not-compared', cuts[index] if index < len(cuts) else 'not-compared'
        nudge = shot.offset
        if incoming == 'crossed' or any(shot.blocked):
            # Follow the suggestions already made, so that all of them work together.
            wanted = 0 if incoming == 'not-compared' else before.side(-1, before.offset)
            # A cut that is crossed as staged gets its own suggestion next.
            following = staged[index+1].side(0) if outgoing in ('kept', 'neutral') else 0
            nudge = _suggest(shot, wanted, following, radius, reach, budget)
            if nudge is not None:
                shot.offset = nudge
        nudge = None if nudge is None else (nudge+0.).tolist()
        if incoming == 'crossed':
            warnings.append(dict(code='CAM_AXIS_CROSS', shot=shot.id, frame=shot.samples[0].frame, previous_shot=before.id,
                                 previous_frame=before.samples[-1].frame, line=list(shot.line), nudge_m=nudge,
                                 message='The cut moves the camera across the line between the two actors.'))
        for blocked, run in groupby(zip(shot.samples, shot.blocked), key=lambda pair: bool(pair[1])):
            if blocked:
                run = list(run)
                warnings.append(dict(code='CAM_OCCLUDED', shot=shot.id, frame=run[0][0].frame, last_frame=run[-1][0].frame,
                                     obstacles=list(dict.fromkeys(name for _, names in run for name in names)), nudge_m=nudge,
                                     message='An obstacle comes between the camera and its subject.'))
        angles = [None if measured is None else measured[2] for measured in (shot.samples[0].across(), shot.samples[-1].across())]
        rows.append(dict(id=shot.id, samples=len(shot.samples), occluded_samples=sum(map(bool, shot.blocked)),
                         entry_axis_angle_rad=angles[0], exit_axis_angle_rad=angles[1]))
    return dict(schema_version=1, ok=not warnings, warnings=warnings, shots=rows,
                cuts=[dict(from_shot=a.id, to_shot=b.id, axis=axis) for a, b, axis in zip(staged, staged[1:], cuts)],
                settings=dict(sight_radius_m=radius, neutral_angle_rad=neutral, max_nudge_m=reach))


# Scene3D and Camera3D ------------------------------------------------------

def _camera_states(values, evaluation, duration, fps):
    """Frame, world matrix and projection of evaluated Camera3D records for this very shot."""
    from camera3d_contracts import validate
    result = []
    for value in _sequence(values, 'cameras', 1, MAX_SAMPLES):
        try:
            validate(value, 'evaluated')
        except (ValueError, TypeError, OverflowError, RecursionError):
            # The owner quotes the offending value; this report does not repeat it.
            value = None
        _require(value is not None, 'cameras must hold valid camera3d-evaluated records.')
        scene = evaluation['scene']
        _require(all(value['scene'][key] == scene[key] for key in ('id', 'version', 'path')) and value['fps'] == fps
                 and value['duration_frames'] == duration and not value['terminal'] and value['time']['subframe_ticks'] == 0,
                 'cameras must hold whole output frames of this scene, with the frame rate and length of the shot.')
        result.append((int(value['time']['frame']), value['world_matrix'], value['projection']['type']))
    return result


def scene_shot(project, scene, shot, *, subject, subject_offset_m=(0., 0., 0.), line=None, ignore=(), meshes=None,
               cameras=None, frame_step=1, source_root=None, sample_geometry=False):
    """Read one Scene3D shot as a `check_staging` shot record.

    `subject` is a node and `subject_offset_m` a point in its space, such as the eyes of a
    character whose origin is on the floor. `line` names two actor nodes. The subject and the
    `ignore` nodes are left out as obstacles together with their descendants. Every other
    visible solid node counts with its own box, or with its `scene3d_geometry.Mesh` from
    `meshes`. `cameras` replaces the shot's camera with `camera3d-evaluated` records.
    """
    from scene3d_contracts import load_project
    from scene3d_evaluate import evaluate_scene
    from scene3d_geometry import Mesh
    if isinstance(project, (str, Path)):
        source_root = Path(project)
        project = load_project(source_root)
    offset = np.append(_array(subject_offset_m, 'subject_offset_m', (3,)).astype(float), 1.)
    _require(type(frame_step) is int and 0 < frame_step <= 1_000_000, 'frame_step must be a positive integer.')
    if line is not None:
        _sequence(line, 'line', 2, 2)

    def evaluate(frame):
        return evaluate_scene(project, scene, shot, frame, source_root=source_root, sample_geometry=sample_geometry)
    evaluation = evaluate(0)
    nodes, document = evaluation['nodes'], project['documents'][evaluation['shot']['path']]
    _require(isinstance(ignore, (list, tuple, set, frozenset)), 'ignore must list node ids.')
    _require(all(isinstance(name, str) and name in nodes for name in (subject, *(line or ()), *ignore)),
             'subject, line and ignore must name nodes of this scene.')
    meshes = {} if meshes is None else meshes
    _require(isinstance(meshes, dict) and all(isinstance(name, str) and name in nodes and isinstance(mesh, Mesh)
                                              for name, mesh in meshes.items()),
             'meshes must map nodes of this scene to scene3d_geometry.Mesh values.')
    vertices = {name: np.asarray(mesh.validate().vertices, dtype=float) for name, mesh in meshes.items()}
    skipped = set()
    for name in nodes:
        cursor = name
        while cursor is not None and cursor != subject and cursor not in ignore:
            cursor = nodes[cursor]['parent']
        if cursor is not None or nodes[name]['type'] in NON_SOLID:
            skipped.add(name)
    duration = document['duration_frames']
    if cameras is None:
        _require(math.ceil(duration/frame_step) < MAX_SAMPLES, 'The shot has too many frames.', 'CAMERA_STAGING_LIMIT',
                 expected=MAX_SAMPLES, correction='Raise frame_step.')
        # A cut shows the last frame, so it is always sampled.
        states = [(frame, None, None) for frame in sorted({*range(0, duration, frame_step), duration-1})]
    else:
        states = _camera_states(cameras, evaluation, duration, document['fps'])
    placed, samples = {}, []

    def obstacle(name, state, sampled):
        if name in sampled:
            return dict(id=name, **state['own_world_bounds'])
        _require('native_clip' not in state or state['native_animation_evaluated'],
                 'An animated node needs its deformed geometry.', 'CAMERA_STAGING_GEOMETRY', asset=name,
                 correction='Set sample_geometry=True or ignore the node.')
        _require(name in vertices or state['local_bounds'] is not None, 'A solid node has no known bounds.',
                 'CAMERA_STAGING_BOUNDS', asset=name, correction='Give the node or its asset bounds, pass its mesh, or ignore it.')
        if name not in placed or placed[name][0] != state['world_matrix']:
            world = np.array(state['world_matrix'])
            points = vertices[name] if name in vertices else _corners(**state['local_bounds'])
            placed[name] = state['world_matrix'], dict(
                id=name, vertices_m=points @ world[:3, :3].T+world[:3, 3],
                triangles=np.asarray(meshes[name].triangles) if name in vertices else _BOX)
        return placed[name][1]

    for frame, matrix, projection in states:
        if frame:
            evaluation = evaluate(frame)
            nodes = evaluation['nodes']
        if matrix is None:
            camera = nodes[evaluation['camera']]
            matrix, projection = camera['world_matrix'], camera['camera']['projection']
        sampled = evaluation.get('native_geometry', {})
        samples.append(dict(
            frame=frame, world_matrix=matrix, projection=projection,
            subject_m=(np.array(nodes[subject]['world_matrix']) @ offset)[:3].tolist(),
            line_m=None if line is None else [[row[3] for row in nodes[name]['world_matrix'][:3]] for name in line],
            obstacles=[obstacle(name, state, sampled) for name, state in nodes.items()
                       if name not in skipped and state['camera_visible']]))
    return dict(id=evaluation['shot']['id'], line=None if line is None else list(line), samples=samples)
