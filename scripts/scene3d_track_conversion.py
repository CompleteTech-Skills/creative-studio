"""Turn Animation3D node tracks into Scene3D shot tracks.

A shot track holds a node's own transform channel, relative to its parent and
with its pivot applied. An Animation3D node track says which space its values
are in. Use ``evaluate_scene`` to play the result.
"""
from __future__ import annotations

from itertools import pairwise
import math

import numpy as np

from animation3d_contracts import KINDS, validate_contract
from rig_errors import RigError
from rig_math import compose, matrix_quaternion, qinverse, qmatrix, qmul, quaternion
from scene3d_contracts import _canonical_chunks, _require_stable_scale, _timing, validate_document, validator
from scene3d_evaluate import _sample
from scene3d_graph import SceneGraph, _inverse
from scene3d_math import local_matrix

MAX_KEYS = 10000
MAX_TRACKS = 4096
TOLERANCE = 1e-6
SHEAR_TOLERANCE = 1e-6
SHEAR_SUBDIVISIONS = 12
AXIS_PAIRS = np.triu_indices(3, k=1)
PROPERTIES = dict(translation='translation', rotation='rotation', scale='scale', visibility='visible')
MODES = {'step': 'step', 'linear': 'linear', 'quaternion-slerp': 'slerp'}
DEFAULT_MODES = dict(translation='linear', rotation='quaternion-slerp', scale='linear', visibility='step')


def _require(condition, code, message, asset=None):
    if not condition:
        raise RigError(code, message, stage='scene3d-track-conversion', asset=asset)


def _require_shear_free(condition):
    _require(condition, 'SCENE3D_UNREPRESENTABLE',
             'The parent and node rotation cannot be shown to compose without unsupported shear.')


def _axis_lengths(axes):
    """Return the actual stretch along each rotated axis and check its shear."""
    lengths = np.hypot.reduce(axes, axis=0)
    _require(np.isfinite(lengths).all() and np.all(lengths > 0), 'SCENE3D_UNREPRESENTABLE',
             'The transformed node axes must have finite, nonzero lengths.')
    unit_axes = axes / lengths
    _require_shear_free(np.all(np.abs((unit_axes.T @ unit_axes)[AXIS_PAIRS]) <= SHEAR_TOLERANCE))
    return lengths


def _check_rotation_arc(parent, first, last):
    """Bound normalized column dots along the shot's shortest rotation arc."""
    first, last = quaternion(first), quaternion(last)
    if np.dot(first, last) < 0:
        last = -last
    relative = qmul(qinverse(first), last)
    half_angle_sine = math.hypot(*relative[:3])
    if half_angle_sine == 0:
        return
    x, y, z = axis = relative[:3] / half_angle_sine
    angle = 2 * math.atan2(half_angle_sine, abs(relative[3]))
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    axial = np.outer(axis, axis)
    start = parent @ qmatrix(first)
    along = start @ axial
    across = start @ (np.eye(3) - axial)
    tangent = start @ skew

    # Each Gram entry has harmonics of order 1 and 2. Their amplitudes
    # bound its second derivative with respect to the turn angle.
    cosine = along.T @ across
    sine = along.T @ tangent
    double_sine = across.T @ tangent
    curvature = (np.hypot(cosine + cosine.T, sine + sine.T)
                 + 2 * np.hypot(across.T @ across - tangent.T @ tangent, double_sine + double_sine.T))
    i, j = AXIS_PAIRS
    limit = SHEAR_TOLERANCE - 16 * np.finfo(float).eps

    def gram(theta):
        axes = along + math.cos(theta) * across + math.sin(theta) * tangent
        matrix = axes.T @ axes
        _require_shear_free(certified(matrix, 0))
        return matrix

    def certified(gram_matrix, error):
        lower = (gram_matrix - error).diagonal()
        if np.any(lower <= 0):
            return False
        lengths = np.sqrt(lower)
        return np.all((np.abs(gram_matrix) + error)[i, j] <= limit * lengths[i] * lengths[j])

    def check(lo, hi, left, right, remaining):
        # An entry differs from its endpoint chord by at most M*(hi-lo)^2/8.
        # The geometric mean of the two lower diagonal bounds is concave,
        # so proving the inequality at both chord endpoints covers the interval.
        error = curvature * ((hi - lo)**2 / 8)
        if certified(left, error) and certified(right, error):
            return
        _require_shear_free(remaining > 0)
        mid = (lo + hi) / 2
        middle = gram(mid)
        check(lo, mid, left, middle, remaining-1)
        check(mid, hi, middle, right, remaining-1)

    # The near-parallel interpolation in rig_math travels the same arc
    # with a different time parameter, so this bound covers it too.
    check(0, angle, gram(0), gram(angle), SHEAR_SUBDIVISIONS)


def _shot_shape(track):
    """One admitted node track with its values untouched, as a shot track."""
    name = track['id']
    prop = track['target']['property']
    _require(track['enabled'], 'SCENE3D_TRACK_UNSUPPORTED',
             'A shot track cannot be disabled. Leave the track out instead.', name)
    # A track without keys holds its default value.
    source = track['keys'] or [dict(time=dict(frame=0), value=track['default_value'])]
    _require(all(not key['time'].get('subframe_ticks') for key in source), 'SCENE3D_TRACK_UNSUPPORTED',
             'Shot keys sit on whole frames; this track has a key between frames.', name)
    # A key's interpolation covers the segment after it, so the last one is never played.
    modes = {key.get('interpolation', DEFAULT_MODES[prop]) for key in source[:-1]} or {DEFAULT_MODES[prop]}
    _require('hermite' not in modes, 'SCENE3D_TRACK_UNSUPPORTED', 'A shot track cannot hold hermite curves.', name)
    _require(len(modes) == 1, 'SCENE3D_TRACK_UNSUPPORTED',
             'A shot track has one interpolation, and this track mixes '+', '.join(sorted(modes))+'.', name)
    return dict(target=track['target']['node_id'], property=PROPERTIES[prop], interpolation=MODES[modes.pop()],
                keys=[dict(frame=key['time']['frame'], value=key['value']) for key in source])


def _movers(nodes, shot):
    """Why each node's transform is not simply its authored channels."""
    found = {}
    def add(identifier, reason):
        found.setdefault(identifier, reason)
    for node in nodes.values():
        if node['constraints']:
            add(node['id'], 'is driven by a constraint')
        if 'attachment' in node:
            add(node['id'], 'is attached to a socket')
    bindings = [binding for node in nodes.values() for binding in node['animation_bindings']]
    shot_tracks = []
    if shot is not None:
        bindings += shot['bindings']
        shot_tracks = shot['tracks']
        for item in shot['temporal_constraints']:
            add(item['target'], 'is driven by a constraint in the shot')
        if 'transform' in shot['camera_overrides']:
            add(shot['camera'], 'is placed by the camera override of the shot')
    # Native rig clips deform a mesh and leave its node in place. A Scene3D clip
    # can move any node below its target, so the whole subtree counts as animated.
    clips = {binding['target'] for binding in bindings if binding['clip']['kind'] == 'scene3d-animation'}
    for identifier in nodes:
        cursor = identifier
        while cursor is not None and cursor not in clips:
            cursor = nodes[cursor]['parent']
        if cursor is not None:
            add(identifier, 'is animated by a clip')
    for track in shot_tracks:
        if track['property'] in ('translation', 'rotation', 'scale'):
            add(track['target'], 'is animated by the shot')
    return found


class _Channels:
    """Parent-relative values of one node's tracked channels at whole frames."""

    def __init__(self, node, tracks, spaces, parent):
        self.authored = node['transform']
        self.tracks, self.spaces, self.parent = tracks, spaces, parent
        self.output = {}
        self.pivot = np.asarray(self.authored.get('pivot', [0, 0, 0]), dtype=float)
        self.exact = {name: {key['frame']: key['value'] for key in track['keys']} for name, track in tracks.items()}
        self.inverse = _inverse(parent) if self._world('translation') else None
        if self._world('rotation') or self._world('scale'):
            self.linear = parent[:3, :3]
            peak = np.max(np.abs(self.linear))
            _require(peak > 0, 'SCENE3D_UNREPRESENTABLE', 'The parent transform is singular.')
            self.normalized_parent = self.linear / peak
            try:
                left, stretch, right = np.linalg.svd(self.normalized_parent)
            except np.linalg.LinAlgError as exc:
                raise RigError('SCENE3D_UNREPRESENTABLE', 'The parent transform could not be factored.',
                               stage='scene3d-track-conversion') from exc
            # The polar rotation remains usable even when the parent's own
            # columns are sheared. Representability depends on the node's axes.
            self.parent_turn = left @ right
            _require(stretch[-1] > 0 and np.linalg.det(self.parent_turn) > 0,
                     'SCENE3D_UNREPRESENTABLE', 'The parent transform is singular or reflected.')
            self.turn = qinverse(matrix_quaternion(self.parent_turn))
            self.even = np.ptp(stretch) <= 8 * np.finfo(float).eps * stretch[0]

    def _world(self, name):
        return self.spaces.get(name) == 'world'

    def _source(self, name, frame):
        value = self.exact[name].get(frame)
        return np.asarray(_sample(self.tracks[name], frame) if value is None else value, dtype=float)

    def _played(self, name, frame):
        if name in self.output:
            return _sample(self.output[name], frame)
        return self.authored[name]

    def rotation(self, frame):
        value = quaternion(self._source('rotation', frame))
        if self._world('rotation'):
            value = quaternion(qmul(self.turn, value))
        return value

    def scale(self, frame):
        value = self._source('scale', frame)
        if self._world('scale'):
            axes = qmatrix(quaternion(self._played('rotation', frame)))
            value = value / _axis_lengths(self.linear @ axes)
        return value

    def translation(self, frame):
        value = self._source('translation', frame)
        if self.spaces['translation'] == 'local':
            return value
        if self.inverse is not None:
            value = (self.inverse @ np.r_[value, 1])[:3]
        if self.pivot.any():
            rotation, scale = self._played('rotation', frame), self._played('scale', frame)
            value = value - self.pivot + (compose(rotation=rotation, scale=scale)[:3, :3] @ self.pivot)
        return value

    def _depends(self, name):
        """Other channels whose keys change this one's parent-relative value."""
        if name == 'translation' and self.spaces[name] != 'local' and self.pivot.any():
            return ('rotation', 'scale')
        if name == 'scale' and self._world(name) and not self.even:
            return ('rotation',)
        return ()

    @staticmethod
    def _check_key_limit(name, count):
        _require(count <= MAX_KEYS, 'SCENE3D_TRACK_LIMIT',
                 'The '+name+' track needs more than 10,000 keys after conversion.')

    def _add_dependency_frames(self, name, frames, other):
        source = self.tracks[other]
        held = source['interpolation'] == 'step'
        if held and self.tracks[name]['interpolation'] == 'step':
            return
        if name == 'scale' and not held:
            # With exact orthogonality, a continuous turn keeps the same stretch along each axis.
            return
        for a, b in pairwise(source['keys']):
            start, end = a['frame'], b['frame']
            if end-start <= 1 or a['value'] == b['value']:
                continue
            if other == 'rotation':
                first, last = quaternion(a['value']), quaternion(b['value'])
                if np.array_equal(first, last) or np.array_equal(first, -last):
                    continue
            if held:
                # Delay a correction for a held change until the last frame before it.
                frames.add(end-1)
            else:
                # Both endpoints are already present, so bound the range before expanding it.
                self._check_key_limit(name, end-start+1)
                frames.update(range(start+1, end))
            self._check_key_limit(name, len(frames))

    def frames(self, name):
        source = self.tracks[name]
        frames = set(self.exact[name])
        if name == 'rotation' and source['interpolation'] == 'slerp':
            for a, b in pairwise(source['keys']):
                start, end = a['frame'], b['frame']
                if end-start > 1 and abs(np.dot(quaternion(a['value']), quaternion(b['value']))) < TOLERANCE:
                    # Source sampling fixes the direction before rounding can flip a half turn.
                    frames.add((start+end)//2)
        for other in self._depends(name):
            if other in self.output:
                frames.update(key['frame'] for key in self.output[other]['keys'])
                self._check_key_limit(name, len(frames))
                self._add_dependency_frames(name, frames, other)
        self._check_key_limit(name, len(frames))
        return frames

    def track(self, name):
        frames = sorted(self.frames(name))
        source = self.tracks[name]
        values = [getattr(self, name)(frame) for frame in frames]
        if (name == 'rotation' and (self._world(name) or self._world('scale'))
                and source['interpolation'] == 'slerp' and not self.even):
            for a, b in pairwise(values):
                _check_rotation_arc(self.normalized_parent, a, b)
        return dict(source, keys=[dict(frame=frame, value=value.tolist()) for frame, value in zip(frames, values)])

    def _wanted_world_linear(self, frame, turn, local_scale):
        local_axes = qmatrix(quaternion(turn))
        axes = self.linear @ local_axes
        stretch = _axis_lengths(axes)
        if self._world('rotation'):
            wanted_axes = qmatrix(self._source('rotation', frame))
        else:
            source_turn = self._source('rotation', frame) if 'rotation' in self.tracks else self.authored['rotation']
            wanted_axes = self.parent_turn @ qmatrix(source_turn)
        wanted_scale = self._source('scale', frame) if self._world('scale') else stretch * local_scale
        return wanted_axes * wanted_scale

    def _check_precision(self):
        space = self.spaces.get('translation')
        check_position = space in ('parent', 'world')
        check_linear = self._world('rotation') or self._world('scale')
        if not (check_position or check_linear):
            return
        # Each output channel retains its source frames. Their union also
        # includes every frame added for pivot, scale or rotation conversion.
        frames = {key['frame'] for track in self.output.values() for key in track['keys']}
        for frame in sorted(frames):
            turn, scale = self._played('rotation', frame), self._played('scale', frame)
            translation = self._played('translation', frame)
            placed = local_matrix(dict(self.authored, translation=translation, rotation=turn, scale=scale))
            if check_linear:
                world = self.parent @ placed
                wanted = self._wanted_world_linear(frame, turn, scale)
                _require(np.isfinite(world).all()
                         and np.allclose(world[:3, :3], wanted, atol=TOLERANCE, rtol=0),
                         'SCENE3D_TRACK_PRECISION',
                         f'World rotation and scale cannot be matched within 1e-6 at frame {frame}.')
                if not check_position and self.pivot.any():
                    # Local or authored translation fixes the pivot. Even a small
                    # linear error can displace the origin far from that pivot.
                    pivot_world = (self.parent @ np.r_[translation + self.pivot, 1])[:3]
                    origin = pivot_world - wanted @ self.pivot
                    _require(np.allclose(world[:3, 3], origin, atol=TOLERANCE, rtol=0),
                             'SCENE3D_TRACK_PRECISION',
                             f'The world origin cannot be matched within 1e-6 at frame {frame}.')
            if check_position:
                if space == 'world':
                    placed = self.parent @ placed
                _require(np.allclose(placed[:3, 3], self._source('translation', frame), atol=TOLERANCE, rtol=0),
                         'SCENE3D_TRACK_PRECISION',
                         f'The {space} position cannot be matched within 1e-6 at frame {frame}.')

    def convert(self, admit):
        # Each dependent channel uses the converted tracks the shot will sample.
        for name in ('rotation', 'scale', 'translation'):
            if name in self.tracks:
                self.output[name] = admit(self.track(name))
        self._check_precision()
        return self.output


def convert_node_tracks(tracks, scene, *, shot=None):
    """Return Scene3D shot tracks that play Animation3D node tracks.

    ``tracks`` is a list of nested Animation3D track records with node targets,
    and frame N of a track is frame N of the shot. ``scene`` is the Scene3D
    document, with prefabs already expanded. Pass ``shot`` to have its own tracks,
    clips and constraints checked for conflicts and the combined shot checked
    against the manifest byte limit. Add the result to ``tracks`` yourself.
    The inputs are not changed.

    ``local`` values are the node's own channels. ``parent`` and ``world`` values
    are the pose the node has in its parent or in the scene, with its pivot
    accounted for. Channels without a track keep the node's authored value.
    """
    _require(isinstance(tracks, (list, tuple)) and 1 <= len(tracks) <= MAX_TRACKS,
             'SCENE3D_TRACK_LIMIT', 'Expected 1 to 4096 node tracks.')
    order, spaces, channels = [], {}, {}
    for track in tracks:
        keys = track.get('keys') if isinstance(track, dict) else None
        _require(not isinstance(keys, list) or len(keys) <= MAX_KEYS, 'SCENE3D_TRACK_LIMIT',
                 'A shot track holds at most 10,000 keys.')
        validate_contract(dict(schema_version=1, kind=KINDS['track'], value=track))
        _require(track['target']['kind'] == 'node', 'SCENE3D_TRACK_TARGET',
                 'Only node tracks can be converted, not '+track['target']['kind']+' tracks.', track['id'])
        identifier = track['target']['node_id']
        name = PROPERTIES[track['target']['property']]
        owner = channels.setdefault(identifier, {})
        _require(name not in owner, 'SCENE3D_TRACK_TARGET',
                 'Two tracks set the '+name+' of node '+identifier+'.', track['id'])
        owner[name] = track
        if name != 'visible':
            space = track.get('coordinate_space')
            _require(space is not None, 'SCENE3D_TRACK_SPACE',
                     'Set coordinate_space to world, parent or local; the track does not say.', track['id'])
            spaces.setdefault(identifier, {})[name] = space
        order.append((identifier, name))

    graph = SceneGraph(scene)
    graph._require_expanded()
    scene = graph.document()
    nodes = {node['id']: node for node in scene['nodes']}
    for identifier in channels:
        _require(identifier in nodes, 'SCENE3D_TRACK_TARGET', 'The scene has no node '+identifier+'.')
    # Without a shot, start with the two brackets of the returned array.
    used_bytes, needs_comma = 2, False
    if shot is not None:
        shot = validate_document(shot, 'shot')
        _require((shot['scene']['id'], shot['scene']['version']) == (scene['id'], scene['version']),
                 'SCENE3D_TRACK_TARGET', 'The shot belongs to another scene.')
        _require(len(shot['tracks']) + len(order) <= MAX_TRACKS, 'SCENE3D_TRACK_LIMIT',
                 'The combined shot holds at most 4096 tracks.')
        used_bytes = 1 + sum(map(len, _canonical_chunks(shot, used=1)))
        needs_comma = bool(shot['tracks'])

    def admit(track):
        nonlocal used_bytes, needs_comma
        error = next(validator('track').iter_errors(track), None)
        _require(error is None, 'SCENE3D_TRACK_RANGE',
                 'A converted '+track['property']+' key of node '+track['target']+' is outside what a shot allows: ' +
                 ('' if error is None else '.'.join(map(str, error.absolute_path))+': '+error.message[:512]))
        if track['property'] == 'scale':
            for key in track['keys']:
                _require_stable_scale(key['value'])
        used_bytes += needs_comma
        used_bytes += sum(map(len, _canonical_chunks(track, used=used_bytes)))
        needs_comma = True
        return track

    movers = _movers(nodes, shot)
    overridden_camera = shot['camera'] if shot is not None and 'transform' in shot['camera_overrides'] else None
    for identifier, node_tracks in channels.items():
        if 'visible' in node_tracks:
            node_tracks['visible'] = admit(_shot_shape(node_tracks['visible']))
        if identifier not in spaces:
            continue
        used = spaces[identifier]
        _require(identifier != overridden_camera, 'SCENE3D_DRIVEN',
                 'The shot camera override replaces the transform of node '+identifier+'.')
        if any(space != 'local' for space in used.values()):
            _require(identifier not in movers, 'SCENE3D_DRIVEN',
                     'Node '+identifier+' '+movers.get(identifier, '')+', so these tracks alone cannot set its pose.')
        parent = np.eye(4)
        parent_id = nodes[identifier]['parent']
        if 'world' in used.values() and parent_id is not None:
            cursor = parent_id
            while cursor is not None:
                reason = movers.get(cursor) or ('is animated by another of these tracks' if cursor in spaces else None)
                _require(reason is None, 'SCENE3D_DRIVEN', 'Parent '+cursor+' of node '+identifier+' '+str(reason) +
                         ', so world values have no fixed parent to convert against.')
                cursor = nodes[cursor]['parent']
            parent = np.asarray(graph.evaluate_base(parent_id, aggregate_bounds=False)['world_matrix'])
        source_tracks = {name: _shot_shape(node_tracks[name]) for name in used}
        values = _Channels(nodes[identifier], source_tracks, used, parent)
        node_tracks.update(values.convert(admit))

    result = [channels[identifier][name] for identifier, name in order]
    if shot is None:
        _timing(dict(fps=dict(numerator=24, denominator=1), duration_frames=1_000_000, tracks=result, bindings=[]))
    else:
        validate_document(dict(shot, tracks=shot['tracks']+result), 'shot')
    return result
