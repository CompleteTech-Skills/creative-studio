"""Turn Animation3D node tracks into Scene3D shot tracks.

A shot track holds a node's own transform channel, relative to its parent and
with its pivot applied. An Animation3D node track says which space its values
are in. Use ``evaluate_scene`` to play the result.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import pairwise

import numpy as np

from animation3d_contracts import KINDS, validate_contract
from rig_errors import RigError
from rig_math import compose, decompose, qinverse, qmul, quaternion, slerp
from scene3d_contracts import _timing, validate_document, validator
from scene3d_evaluate import _sample
from scene3d_graph import SceneGraph, _inverse
from scene3d_math import local_matrix

MAX_KEYS = 10000
MAX_TRACKS = 4096
TOLERANCE = 1e-6
PROPERTIES = dict(translation='translation', rotation='rotation', scale='scale', visibility='visible')
MODES = {'step': 'step', 'linear': 'linear', 'quaternion-slerp': 'slerp'}
DEFAULT_MODES = dict(translation='linear', rotation='quaternion-slerp', scale='linear', visibility='step')


def _require(condition, code, message, asset=None):
    if not condition:
        raise RigError(code, message, stage='scene3d-track-conversion', asset=asset)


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


def _movers(nodes, shot, tracks):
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
    animated = {track['target'] for track in tracks if track['property'] != 'visible'}
    return found, animated


class _Channels:
    """Parent-relative values of one node's tracked channels at whole frames."""

    def __init__(self, node, tracks, spaces, parent):
        self.authored = node['transform']
        self.tracks, self.spaces, self.parent = tracks, spaces, parent
        self.pivot = np.asarray(self.authored.get('pivot', [0, 0, 0]), dtype=float)
        self.exact = {name: {key['frame']: key['value'] for key in track['keys']} for name, track in tracks.items()}
        self.inverse = _inverse(parent) if self._world('translation') else None
        if self._world('rotation') or self._world('scale'):
            placed = self._representable(parent)
            self.turn, self.stretch = qinverse(placed['rotation']), np.asarray(placed['scale'])
            self.even = np.ptp(self.stretch) <= 1e-9*self.stretch.max()
        self.rotation, self.scale = lru_cache(None)(self._rotation), lru_cache(None)(self._scale)

    def _world(self, name):
        return self.spaces.get(name) == 'world'

    @staticmethod
    def _representable(matrix):
        try:
            return decompose(matrix)
        except RigError as exc:
            raise RigError('SCENE3D_UNREPRESENTABLE',
                           'The parent is scaled to almost nothing, or unevenly at an angle to this node, which needs shear.',
                           stage='scene3d-track-conversion',
                           correction='Scale the parent evenly, or move the node under another parent.') from exc

    def _source(self, name, frame):
        value = self.exact[name].get(frame)
        return np.asarray(_sample(self.tracks[name], frame) if value is None else value, dtype=float)

    def _parent_scale(self, rotation):
        """Scale the parent adds along the node's own axes; refuses shear."""
        if self.even:
            return self.stretch
        return np.asarray(self._representable(compose(scale=self.stretch) @ compose(rotation=rotation))['scale'])

    def _rotation(self, frame):
        if 'rotation' not in self.tracks:
            return quaternion(self.authored['rotation'])
        value = quaternion(self._source('rotation', frame))
        if self._world('rotation'):
            value = quaternion(qmul(self.turn, value))
            self._parent_scale(value)
        return value

    def _scale(self, frame):
        if 'scale' not in self.tracks:
            return np.asarray(self.authored['scale'], dtype=float)
        value = self._source('scale', frame)
        return value / self._parent_scale(self.rotation(frame)) if self._world('scale') else value

    def translation(self, frame):
        value = self._source('translation', frame)
        if self.spaces['translation'] == 'local':
            return value
        wanted = value
        if self.inverse is not None:
            value = (self.inverse @ np.r_[value, 1])[:3]
        rotation, scale = self.rotation(frame), self.scale(frame)
        value = value - self.pivot + (compose(rotation=rotation, scale=scale)[:3, :3] @ self.pivot)
        placed = local_matrix(dict(translation=value, rotation=rotation, scale=scale, pivot=self.pivot))
        if self.inverse is not None:
            placed = self.parent @ placed
        _require(np.allclose(placed[:3, 3], wanted, atol=TOLERANCE, rtol=0), 'SCENE3D_TRACK_PRECISION',
                 'Positions are too large to keep within a micrometer under this parent and pivot.')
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
            # A shear-free continuous turn keeps the same parent stretch along each axis.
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
            if other in self.tracks:
                frames.update(self.frames(other))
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
            # The midpoint can be shear-free in a half turn. For a quarter turn,
            # it can expose shear beyond the tolerance when the first quarter does not.
            for a, b in pairwise(values):
                self._parent_scale(slerp(a, b, .25))
                self._parent_scale(slerp(a, b, .5))
        return dict(source, keys=[dict(frame=frame, value=value.tolist()) for frame, value in zip(frames, values)])


def convert_node_tracks(tracks, scene, *, shot=None):
    """Return Scene3D shot tracks that play Animation3D node tracks.

    ``tracks`` is a list of nested Animation3D track records with node targets,
    and frame N of a track is frame N of the shot. ``scene`` is the Scene3D
    document, with prefabs already expanded. Pass ``shot`` to have its own tracks,
    clips and constraints checked for conflicts too; add the result to its
    ``tracks`` yourself. The inputs are not changed.

    ``local`` values are the node's own channels. ``parent`` and ``world`` values
    are the pose the node has in its parent or in the scene, with its pivot
    accounted for. Channels without a track keep the node's authored value.
    """
    _require(isinstance(tracks, (list, tuple)) and 1 <= len(tracks) <= MAX_TRACKS,
             'SCENE3D_TRACK_LIMIT', 'Expected 1 to 4096 node tracks.')
    converted, spaces, channels = [], {}, {}
    for track in tracks:
        keys = track.get('keys') if isinstance(track, dict) else None
        _require(not isinstance(keys, list) or len(keys) <= MAX_KEYS, 'SCENE3D_TRACK_LIMIT',
                 'A shot track holds at most 10,000 keys.')
        validate_contract(dict(schema_version=1, kind=KINDS['track'], value=track))
        _require(track['target']['kind'] == 'node', 'SCENE3D_TRACK_TARGET',
                 'Only node tracks can be converted, not '+track['target']['kind']+' tracks.', track['id'])
        result = _shot_shape(track)
        owner = channels.setdefault(result['target'], {})
        _require(result['property'] not in owner, 'SCENE3D_TRACK_TARGET',
                 'Two tracks set the '+result['property']+' of node '+result['target']+'.', track['id'])
        owner[result['property']] = result
        if result['property'] != 'visible':
            space = track.get('coordinate_space')
            _require(space is not None, 'SCENE3D_TRACK_SPACE',
                     'Set coordinate_space to world, parent or local; the track does not say.', track['id'])
            spaces.setdefault(result['target'], {})[result['property']] = space
        converted.append(result)

    graph = SceneGraph(scene)
    scene = graph.document()
    nodes = {node['id']: node for node in scene['nodes']}
    for identifier in channels:
        _require(identifier in nodes, 'SCENE3D_TRACK_TARGET', 'The scene has no node '+identifier+'.')
    if shot is not None:
        shot = validate_document(shot, 'shot')
        _require((shot['scene']['id'], shot['scene']['version']) == (scene['id'], scene['version']),
                 'SCENE3D_TRACK_TARGET', 'The shot belongs to another scene.')

    movers, animated = _movers(nodes, shot, converted)
    for identifier, used in spaces.items():
        if any(space != 'local' for space in used.values()):
            _require(identifier not in movers, 'SCENE3D_DRIVEN',
                     'Node '+identifier+' '+movers.get(identifier, '')+', so these tracks alone cannot set its pose.')
        parent = np.eye(4)
        cursor = nodes[identifier]['parent']
        if 'world' in used.values() and cursor is not None:
            while cursor is not None:
                reason = movers.get(cursor) or ('is animated by another of these tracks' if cursor in animated else None)
                _require(reason is None, 'SCENE3D_DRIVEN', 'Parent '+cursor+' of node '+identifier+' '+str(reason) +
                         ', so world values have no fixed parent to convert against.')
                cursor = nodes[cursor]['parent']
            parent = np.asarray(graph.evaluate_base(nodes[identifier]['parent'])['world_matrix'])
        own = {name: track for name, track in channels[identifier].items() if name != 'visible'}
        values = _Channels(nodes[identifier], own, used, parent)
        channels[identifier].update({name: values.track(name) for name in own})

    result = [channels[track['target']][track['property']] for track in converted]
    for track in result:
        error = next(validator('track').iter_errors(track), None)
        _require(error is None, 'SCENE3D_TRACK_RANGE',
                 'A converted '+track['property']+' key of node '+track['target']+' is outside what a shot allows: ' +
                 ('' if error is None else '.'.join(map(str, error.absolute_path))+': '+error.message[:512]))
    if shot is None:
        _timing(dict(fps=dict(numerator=24, denominator=1), duration_frames=1_000_000, tracks=result, bindings=[]))
    else:
        validate_document(dict(shot, tracks=shot['tracks']+result), 'shot')
    return result
