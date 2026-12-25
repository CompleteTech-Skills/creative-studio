"""Read camera targets from one evaluated Scene3D scene.

`SceneTargets` binds one exact scene file to one evaluated state of it, and turns
`camera3d-target` documents into world positions and world boxes. It evaluates no
hierarchy, animation or skeleton itself: those stay with SceneGraph, scene3d_evaluate
and rig_skeleton. Nothing is written.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib

import numpy as np

from camera3d_contracts import portable_path, validate
from rig_errors import RigError, decode_json, require
from rig_math import transform_points
from scene3d_contracts import canonical_bytes, validate_document


def _require(condition, message, code='CAMERA_TARGET_INPUT', **details):
    require(condition, code, message, stage='camera3d', **details)


def _state(name, state):
    """The world matrix and world box of one evaluated node, checked."""
    _require(isinstance(state, dict) and 'world_matrix' in state, 'An evaluated node needs a world matrix.', asset=name)
    try:
        world = np.asarray(state['world_matrix'], dtype=float)
        valid = world.shape == (4, 4) and np.isfinite(world).all() and np.allclose(world[3], [0, 0, 0, 1], rtol=0, atol=1e-10)
        bounds = state.get('world_bounds')
        # An unsampled clip leaves the box of the bind pose, which is not where the mesh is.
        if state.get('native_bounds_evaluated') is False:
            bounds = None
        if bounds is not None:
            box = np.array([bounds['minimum'], bounds['maximum']], dtype=float)
            valid = valid and box.shape == (2, 3) and np.isfinite(box).all() and np.all(box[0] <= box[1])
            bounds = dict(minimum=box[0].tolist(), maximum=box[1].tolist())
    except (KeyError, TypeError, ValueError, OverflowError):
        valid = False
    _require(valid, 'An evaluated node has an invalid world matrix or world bounds.', asset=name)
    return world, bounds


class SceneTargets:
    """Resolves targets in one evaluated state of one exact scene.

    `states` maps node ids to evaluated nodes, as `SceneGraph.evaluate_base()` and the
    `nodes` of `scene3d_evaluate.evaluate_scene()` do. Pass `scene_bytes`, the bytes of the
    scene file, when target documents name that file's SHA-256; without them the hash is that
    of the canonical form. `rigs` maps node ids to `(RigAsset, pose)` for bone and socket
    targets; a pose of None is the rest pose.
    """

    def __init__(self, scene, states, *, scene_path='scene.json', scene_bytes=None, rigs=None):
        scene = validate_document(scene, 'scene')
        raw = canonical_bytes(scene) if scene_bytes is None else scene_bytes
        _require(isinstance(raw, bytes), 'scene_bytes must be bytes.')
        try:
            same = validate_document(decode_json(raw), 'scene') == scene
        except ValueError:
            same = False
        _require(same, 'scene_bytes hold a different scene.', 'CAMERA_TARGET_SCENE')
        portable_path(scene_path)
        self.reference = dict(id=scene['id'], version=scene['version'], path=scene_path,
                              sha256=hashlib.sha256(raw).hexdigest(), kind='scene3d-scene')
        # Expanding prefabs adds nodes, so there may be more states than scene nodes.
        _require(isinstance(states, dict) and {node['id'] for node in scene['nodes']} <= set(states),
                 'The evaluated state must cover every node of the scene.')
        self._states = {name: _state(name, state) for name, state in states.items()}
        self._rigs = {}
        _require(rigs is None or isinstance(rigs, dict) and set(rigs) <= set(states), 'rigs must map node ids to (rig, pose).')
        for name, value in (rigs or {}).items():
            from rig_models import RigAsset
            from rig_skeleton import validate_skeleton
            _require(isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], RigAsset)
                     and isinstance(value[1], (dict, type(None))), 'rigs must map node ids to (rig, pose).', asset=name)
            rig, pose = value
            validate_skeleton(rig.skeleton, rig.manifest.get('limits'))
            self._rigs[name] = rig, deepcopy(pose)

    @classmethod
    def from_graph(cls, graph, **options):
        """Read the base pose of a SceneGraph. Animation is not sampled."""
        return cls(graph.document(), graph.evaluate_base(), **options)

    @classmethod
    def from_scene(cls, scene, **options):
        """Read a scene without animation or prefabs."""
        from scene3d_graph import SceneGraph
        graph = SceneGraph(scene)
        _require(not any(node['animation_bindings'] for node in graph.document()['nodes']),
                 'This scene is animated, so its targets depend on the frame.',
                 correction='Pass the nodes of scene3d_evaluate.evaluate_scene() for one frame.')
        return cls.from_graph(graph, **options)

    def resolve(self, target):
        """Return `{id, node, space, attachment, position, world_matrix, bounds}` for a target document.

        `offset_m` is in world axes for space `world`, and otherwise in the axes and scale of
        the node, bone or socket. It moves the position, not the bounds. The bounds are those
        of the node with its children. A bone or socket has none, so it can be aimed at,
        focused on and followed, but not framed.
        """
        try:
            target = validate(deepcopy(target), 'target')
        except (ValueError, TypeError, RecursionError) as exc:
            raise RigError('CAMERA_TARGET_INPUT', 'Invalid camera3d target: '+str(exc)[:500], stage='camera3d') from exc
        name, space, attachment = target['node'], target['space'], target['attachment']
        _require(target['scene'] == self.reference, 'The target belongs to another scene or another version of its file.',
                 'CAMERA_TARGET_SCENE', asset=target['id'], expected=self.reference, observed=target['scene'])
        _require(name in self._states, 'The scene has no node '+name+'.', 'CAMERA_TARGET_MISSING', asset=target['id'])
        world, bounds = self._states[name]
        if space in ('bone', 'socket'):
            world, bounds = world @ self._attachment(name, space, attachment, target['id']), None
        offset = np.array(target['offset_m'], dtype=float)
        point = world[:3, 3]+offset if space == 'world' else transform_points(world, offset)
        _require(bool(np.isfinite(point).all()), 'The target position is not finite.', asset=target['id'])
        return dict(id=target['id'], node=name, space=space, attachment=attachment, position=point.tolist(),
                    world_matrix=world.tolist(), bounds=deepcopy(bounds))

    def _attachment(self, name, space, attachment, target):
        from rig_attachments import socket_world
        from rig_skeleton import evaluate_fk
        _require(name in self._rigs, 'A bone or socket target needs the rig of its node.', 'CAMERA_TARGET_MISSING', asset=target,
                 correction='Pass rigs={node: (rig, pose)}.')
        rig, pose = self._rigs[name]
        if space == 'bone':
            found = evaluate_fk(rig.skeleton, pose)
        else:
            found = {socket['id'] for socket in rig.manifest.get('attachments', [])}
        _require(attachment in found, f'The rig has no {space} {attachment}.', 'CAMERA_TARGET_MISSING', asset=target)
        return found[attachment] if space == 'bone' else socket_world(rig, pose, attachment)

    def resolver(self, documents):
        """Return a function that resolves target references, for `evaluate_camera_constraints`.

        `documents` maps `(kind, id, version)` to documents, as `camera3d_contracts.load_registry`
        returns them after checking every file hash.
        """
        def resolve(reference):
            key = tuple(reference[field] for field in ('kind', 'id', 'version'))
            _require(key in documents, 'The target document is not in the registry.', 'CAMERA_TARGET_MISSING',
                     asset=reference['id'])
            return self.resolve(documents[key])
        return resolve
