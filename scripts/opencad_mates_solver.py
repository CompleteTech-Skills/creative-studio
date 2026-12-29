"""Bounded rigid mate solve; distances are metres and angles are radians.

Poses use world translations and XYZW unit quaternions. Plane offset is the
signed projection of B's point minus A's point onto A's world normal; flip
reverses B's direction. Coaxial/concentric mates align oriented directions and
remove the perpendicular distance between axes. Remaining motions are free.
The residual vector is available independently for numerical mobility analysis.
"""
import math

import numpy as np

from opencad_mates_contracts import validate_mate_graph


def _rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-15:
        raise ValueError('Invalid quaternion')
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _exp(v):
    angle = np.linalg.norm(v)
    if angle < 1e-15:
        return np.eye(3)
    x, y, z = v / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle)*k + (1-math.cos(angle))*(k @ k)


def _quaternion(r):
    # Stable eigenvector construction, including rotations close to pi.
    k = np.array([[r[0,0]-r[1,1]-r[2,2], r[0,1]+r[1,0], r[0,2]+r[2,0], r[2,1]-r[1,2]],
                  [r[0,1]+r[1,0], r[1,1]-r[0,0]-r[2,2], r[1,2]+r[2,1], r[0,2]-r[2,0]],
                  [r[0,2]+r[2,0], r[1,2]+r[2,1], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
                  [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], r.trace()]]) / 3
    q = np.linalg.eigh(k)[1][:, -1]
    if q[3] < 0:
        q = -q
    return q.tolist()


def _prepare(graph, datum_sets, transforms):
    validate_mate_graph(graph, datum_sets)
    for mate in graph['mates']:
        if mate['type'] not in ('coplanar', 'coaxial', 'concentric'):
            raise ValueError('Unsupported mate type: ' + mate['type'])
    # Validation accepts near-unit directions; projections require unit vectors.
    datums = {s['part_id']: {d['id']: (dict(d, direction=np.asarray(d['direction'], dtype=float) /
                                            np.linalg.norm(d['direction']))
                              if 'direction' in d else d)
                             for d in s['datums']} for s in datum_sets}
    if set(transforms) != set(datums):
        raise ValueError('Transforms must cover exactly the datum parts')
    state = {}
    for part, pose in transforms.items():
        t = np.asarray(pose['translation'], dtype=float)
        if t.shape != (3,) or not np.all(np.isfinite(t)):
            raise ValueError('Invalid translation')
        state[part] = (t.copy(), _rotation(pose['quaternion']))
    return datums, state


def _evaluate(mates, datums, state):
    vectors, details = [], []
    for mate in mates:
        points, directions = [], []
        for suffix in ('a', 'b'):
            part = mate['part_' + suffix]
            datum = datums[part][mate['datum_' + suffix]]
            t, r = state[part]
            points.append(t + r @ datum['point_m'])
            directions.append(r @ datum['direction'])
        a, b = directions
        if mate.get('flip_normal', False):
            b = -b
        cross = np.cross(a, b)
        sine, cosine = np.linalg.norm(cross), np.clip(a @ b, -1., 1.)
        angle = math.atan2(sine, cosine)
        if sine > 1e-12:
            angular = cross * (angle / sine)
        elif cosine < 0:
            basis = np.eye(3)[np.argmin(np.abs(a))]
            axis = np.cross(a, basis)
            angular = axis / np.linalg.norm(axis) * math.pi
        else:
            angular = cross
        delta = points[1] - points[0]
        if mate['type'] == 'coplanar':
            positional = np.array([delta @ a - mate.get('offset_m', 0.0)])
        else:
            positional = delta - a * (delta @ a)
        vectors.extend(positional.tolist() + angular.tolist())
        details.append({'position_m': float(np.linalg.norm(positional)), 'angle_rad': angle})
    return np.asarray(vectors), details


def mate_residuals(graph, datum_sets, transforms):
    """Return (numeric residual vector, per-mate norms in graph order)."""
    datums, state = _prepare(graph, datum_sets, transforms)
    return _evaluate(graph['mates'], datums, state)


def _step(state, parts, step):
    updated = dict(state)
    for i, part in enumerate(parts):
        t, r = state[part]
        updated[part] = (t + step[6*i:6*i+3], _exp(step[6*i+3:6*i+6]) @ r)
    return updated


def _improving_step(state, parts, mates, datums, residual, change):
    # Bound both translation and rotation updates to keep linearization local.
    length = np.linalg.norm(change)
    if length > 1:
        change /= length
    candidate = _step(state, parts, change)
    new_residual, _ = _evaluate(mates, datums, candidate)
    if new_residual @ new_residual < residual @ residual:
        return candidate
    return None


def _same_angular_branches(sample, reference, mates):
    """Unwrap sampled direction logarithms near pi for differentiation."""
    start = 0
    for mate in mates:
        start += 1 if mate['type'] == 'coplanar' else 3
        angular = sample[start:start+3]
        base = reference[start:start+3]
        angle = np.linalg.norm(angular)
        if angle > math.pi / 2 and np.linalg.norm(base) > math.pi / 2 and angular @ base < 0:
            angular *= (angle - 2 * math.pi) / angle
        start += 3
    return sample


def solve_mates(graph, datum_sets, transforms, *, max_iterations=100,
                position_tolerance=1e-5, angle_tolerance=1e-4):
    """Solve supported mates without mutating inputs, anchored at the supplied pose.

    Stationary unsatisfied systems report CONFLICTING_MATES; exhausting the
    iteration budget reports ITERATION_LIMIT. This local solver cannot prove
    global inconsistency or uniqueness. Unconstrained directions are retained
    through minimum-norm damped steps.
    """
    if not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError('max_iterations must be a nonnegative integer')
    if not all(math.isfinite(t) and t > 0 for t in (position_tolerance, angle_tolerance)):
        raise ValueError('Tolerances must be positive and finite')
    datums, state = _prepare(graph, datum_sets, transforms)
    parts = sorted(set(state) - {graph['grounded_part_id']})
    mates = sorted(graph['mates'], key=lambda m: tuple((k, str(v)) for k, v in sorted(m.items())))
    # The direction logarithm has no unique axis at exactly 180 degrees.
    # Break that symmetry deterministically before differentiating, when a
    # budget is available; this does not move the grounded part.
    if max_iterations:
        for mate in mates:
            pa, pb = mate['part_a'], mate['part_b']
            a = state[pa][1] @ datums[pa][mate['datum_a']]['direction']
            b = state[pb][1] @ datums[pb][mate['datum_b']]['direction']
            if mate.get('flip_normal', False):
                b = -b
            if np.linalg.norm(np.cross(a, b)) < 1e-10 and a @ b < 0:
                moving = pb if pb in parts else pa
                axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
                axis /= np.linalg.norm(axis)
                t, r = state[moving]
                state[moving] = (t, _exp(1e-4 * axis) @ r)
    damping = 1e-3
    diagnostic = 'ITERATION_LIMIT'
    iterations = 0
    for iteration in range(max_iterations + 1):
        residual, detail = _evaluate(mates, datums, state)
        if all(d['position_m'] <= position_tolerance and d['angle_rad'] <= angle_tolerance for d in detail):
            diagnostic = 'CONVERGED'
            break
        if iteration == max_iterations:
            break
        iterations += 1
        jac = np.empty((len(residual), 6*len(parts)))
        h = 1e-6
        for col in range(jac.shape[1]):
            delta = np.zeros(jac.shape[1]); delta[col] = h
            plus = _evaluate(mates, datums, _step(state, parts, delta))[0]
            minus = _evaluate(mates, datums, _step(state, parts, -delta))[0]
            jac[:, col] = (_same_angular_branches(plus, residual, mates) -
                           _same_angular_branches(minus, residual, mates)) / (2*h)
        gradient = jac.T @ residual
        # Nearly dependent constraints can cancel the gradient. Probe the
        # Jacobian directly before concluding that no bounded step helps.
        candidate = None
        threshold = min(1e-10, position_tolerance * 1e-3, angle_tolerance * 1e-3)
        if np.linalg.norm(gradient, ord=np.inf) < threshold or damping == 1e12:
            change = np.linalg.lstsq(jac, -residual, rcond=None)[0]
            candidate = _improving_step(state, parts, mates, datums, residual, change)
            predicted = residual + jac @ change
            if candidate is None and (damping == 1e12 or predicted @ predicted >= residual @ residual):
                diagnostic = 'CONFLICTING_MATES'
                break
        if candidate is None:
            change = np.linalg.solve(jac.T @ jac + damping*np.eye(jac.shape[1]), -gradient)
            candidate = _improving_step(state, parts, mates, datums, residual, change)
        if candidate is not None:
            state = candidate
            damping = max(damping / 3, 1e-12)
        else:
            damping = min(damping * 10, 1e12)
    output = {part: {'translation': t.tolist(), 'quaternion': _quaternion(r)}
              for part, (t, r) in state.items()}
    # Preserve the anchored record exactly, including quaternion representation.
    output[graph['grounded_part_id']] = dict(transforms[graph['grounded_part_id']])
    _, details = _evaluate(graph['mates'], datums, state)
    return {'diagnostic': diagnostic, 'iterations': iterations,
            'transforms': output, 'residuals': details}
