"""Place SceneGraph subtrees using measured world-space bounds.

All geometry tests here use conservative world axis-aligned boxes. No mesh
collision or geometry modification is performed.
"""
from __future__ import annotations

import math

import numpy as np

from rig_errors import RigError
from scene3d_graph import _subtree


_AXES = {'x': 0, 'y': 1, 'z': 2}
_FACES = {'minimum', 'center', 'maximum'}
_MAX_OBSTACLES = 128


def _fail(code, message, **details):
    error = RigError(code, message, stage='scene3d-bounds-placement')
    error.report.update(details)
    raise error


def _number(value, label, *, nonnegative=False):
    try:
        converted = float(value) if type(value) in (int, float) else math.nan
    except (OverflowError, ValueError):
        converted = math.nan
    if not math.isfinite(converted) or (nonnegative and converted < 0):
        _fail('SCENE3D_PLACEMENT_INPUT', label + ' must be a finite ' +
              ('nonnegative ' if nonnegative else '') + 'number.')
    return converted


def _bounds(value, label):
    if value is None:
        _fail('SCENE3D_PLACEMENT_BOUNDS', label + ' has no evaluated bounds.')
    low = np.asarray(value['minimum'], dtype=float)
    high = np.asarray(value['maximum'], dtype=float)
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite(low).all() or not np.isfinite(high).all() or (low > high).any():
        _fail('SCENE3D_PLACEMENT_BOUNDS', label + ' has invalid evaluated bounds.')
    return low, high


def _gap(a_low, a_high, b_low, b_high):
    # Euclidean distance between disjoint AABBs, zero on overlap or contact.
    axes = np.maximum(np.maximum(b_low - a_high, a_low - b_high), 0.0)
    result = math.hypot(*(float(value) for value in axes))
    if not math.isfinite(result):
        _fail('SCENE3D_PLACEMENT_BOUNDS', 'Obstacle gap exceeds the finite meter range.')
    return result


def _face(low, high, axis, face):
    if face == 'minimum':
        return float(low[axis])
    if face == 'maximum':
        return float(high[axis])
    return float((low[axis] + high[axis]) / 2.0)


def align_bounds(graph, identifier, target, *, axes=('x', 'y', 'z'),
                 moving_face='minimum', target_face='maximum', offsets=(0, 0, 0),
                 obstacles=(), clearance=0.0, expected_revision=None):
    """Align one node's evaluated subtree to another node's subtree.

    ``offsets`` is a signed X/Y/Z world-space meter vector. Clearance is the
    Euclidean gap between conservative world AABBs and is checked before the
    graph is edited. A blocked placement raises ``RigError`` whose report
    includes ``blocking_ids`` and ``obstacle_gaps``.
    """
    if expected_revision is not None and (type(expected_revision) is not int or expected_revision != graph.revision):
        _fail('SCENE3D_CONFLICT', 'Scene revision conflict.', expected=expected_revision,
              observed=graph.revision, retryable=True)
    if not isinstance(identifier, str) or not isinstance(target, str) or identifier == target:
        _fail('SCENE3D_PLACEMENT_INPUT', 'Choose distinct moving and target node IDs.')
    if (not isinstance(axes, (list, tuple)) or not axes or
            any(not isinstance(axis, str) or axis not in _AXES for axis in axes) or
            len(set(axes)) != len(axes)):
        _fail('SCENE3D_PLACEMENT_INPUT', 'Axes must be a nonempty unique subset of x, y and z.')
    if (not isinstance(moving_face, str) or moving_face not in _FACES or
            not isinstance(target_face, str) or target_face not in _FACES):
        _fail('SCENE3D_PLACEMENT_INPUT', 'Faces must be minimum, center or maximum.')
    if not isinstance(offsets, (list, tuple)) or len(offsets) != 3:
        _fail('SCENE3D_PLACEMENT_INPUT', 'Offsets must contain three world-space meter values.')
    offset = np.asarray([_number(v, 'Offset') for v in offsets], dtype=float)
    clearance = _number(clearance, 'Clearance', nonnegative=True)
    if not isinstance(obstacles, (list, tuple)) or len(obstacles) > _MAX_OBSTACLES or any(not isinstance(x, str) for x in obstacles) or len(set(obstacles)) != len(obstacles):
        _fail('SCENE3D_PLACEMENT_INPUT', 'Obstacles must be a unique list of at most 128 node IDs.')
    if identifier in obstacles or target in obstacles:
        _fail('SCENE3D_PLACEMENT_INPUT', 'Moving and target nodes cannot also be obstacles.')

    scene = graph.document()
    nodes = {node['id']: node for node in scene['nodes']}
    if identifier not in nodes or target not in nodes or any(obstacle not in nodes for obstacle in obstacles):
        _fail('SCENE3D_PLACEMENT_INPUT', 'Moving, target and obstacle IDs must exist in the graph.')
    moving_subtree = set(_subtree(nodes, identifier))
    target_subtree = set(_subtree(nodes, target))
    if target in moving_subtree or identifier in target_subtree:
        _fail('SCENE3D_PLACEMENT_DEPENDENCY', 'Target bounds depend on the moving subtree.')
    if any(obstacle in moving_subtree for obstacle in obstacles):
        _fail('SCENE3D_PLACEMENT_DEPENDENCY', 'An obstacle cannot be inside the moving subtree.')

    moving_state = graph.evaluate_base(identifier)
    target_state = graph.evaluate_base(target)
    moving_low, moving_high = _bounds(moving_state['world_bounds'], 'Moving subtree')
    target_low, target_high = _bounds(target_state['world_bounds'], 'Target subtree')
    delta = np.zeros(3, dtype=float)
    for axis_name in axes:
        axis = _AXES[axis_name]
        delta[axis] = (_face(target_low, target_high, axis, target_face) -
                       _face(moving_low, moving_high, axis, moving_face) + offset[axis])
    proposed_low, proposed_high = moving_low + delta, moving_high + delta

    values = graph.evaluate_base()
    obstacle_gaps = {}
    blocking_ids = []
    for obstacle in obstacles:
        obstacle_low, obstacle_high = _bounds(values[obstacle]['world_bounds'], 'Obstacle ' + obstacle)
        gap = _gap(proposed_low, proposed_high, obstacle_low, obstacle_high)
        obstacle_gaps[obstacle] = gap
        if gap < clearance:
            blocking_ids.append(obstacle)
    if blocking_ids:
        _fail('SCENE3D_PLACEMENT_CLEARANCE', 'Placement does not meet the requested obstacle clearance.',
              blocking_ids=blocking_ids, obstacle_gaps=obstacle_gaps, required_clearance=clearance,
              placed_bounds=dict(minimum=proposed_low.tolist(), maximum=proposed_high.tolist()))

    world = np.asarray(moving_state['world_matrix'], dtype=float)
    world[:3, 3] += delta
    graph.set_transform(identifier, world.tolist(), space='world', expected_revision=expected_revision)

    # Measure the committed result through the graph evaluator, rather than
    # returning only the preflight prediction.
    placed = graph.evaluate_base(identifier)['world_bounds']
    measured_low, measured_high = _bounds(placed, 'Placed subtree')
    measured_gaps = {}
    measured_blockers = []
    after = graph.evaluate_base()
    for obstacle in obstacles:
        obstacle_low, obstacle_high = _bounds(after[obstacle]['world_bounds'], 'Obstacle ' + obstacle)
        gap = _gap(measured_low, measured_high, obstacle_low, obstacle_high)
        measured_gaps[obstacle] = gap
        if gap < clearance:
            measured_blockers.append(obstacle)
    if measured_blockers:
        # The single-owner graph should make preflight and reevaluation agree;
        # fail loudly if a future evaluator violates that contract.
        _fail('SCENE3D_PLACEMENT_MEASUREMENT', 'Reevaluated placement failed its clearance proof.',
              blocking_ids=measured_blockers, obstacle_gaps=measured_gaps, required_clearance=clearance)
    return dict(identifier=identifier, target=target, revision=graph.revision,
                axes=list(axes), moving_face=moving_face, target_face=target_face,
                offsets=offset.tolist(), placed_bounds=placed,
                target_bounds=graph.evaluate_base(target)['world_bounds'],
                obstacle_gaps=measured_gaps, blockers=measured_blockers,
                clearance=clearance)
