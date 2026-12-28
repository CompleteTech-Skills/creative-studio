"""Analytical two-bone IK and bounded FABRIK, evaluated on actual FK chains."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, permutations, product
import math
import numpy as np
from rig_contracts import validate_contract
from rig_constraints import apply_constraints, constraint_order
from rig_errors import RigError, require
from rig_math import (EPS, compose, decompose, matrix_quaternion, qangle, qbetween, qinverse, qmatrix,
                      qmul, quaternion, transform_matrix, unit, vector)
from rig_skeleton import bone_world, evaluate_fk


@dataclass
class IKResult:
    pose: dict
    residual_m: float
    reachable: bool
    converged: bool
    iterations: int
    constraints_applied: list[dict]
    orientation_residual_rad: float | None = None

    def report(self) -> dict:
        return dict(pose=self.pose, residual_m=self.residual_m, reachable=self.reachable,
                    converged=self.converged, iterations=self.iterations,
                    constraints_applied=self.constraints_applied,
                    orientation_residual_rad=self.orientation_residual_rad)


def _fold_ray_angles(constant, cosine, sine, bounds):
    """Finite circle/ray-box boundary intersections and their intervening arcs."""
    angles = {0.}
    lower, upper = bounds
    values = (lower, (lower + upper) / 2, upper)
    parts = np.array([constant, cosine, sine])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for first, second in product(values, repeat=2):
            a, b, c = parts[:, i] * second[j] - parts[:, j] * first[i]
            radius = math.hypot(b, c)
            if radius and abs(a) <= radius * (1 + 32 * np.finfo(float).eps):
                center = math.atan2(c, b)
                offset = math.acos(float(np.clip(-a / radius, -1, 1)))
                angles.update(((center - offset) % math.tau, (center + offset) % math.tau))
    ordered = sorted(angles)
    yield from ordered
    for first, second in zip(ordered, [*ordered[1:], ordered[0] + math.tau]):
        yield (first + second) / 2


def _fold_parent_axis_turns(parent_axes, seed, source, target, direction_tolerance, bounds):
    """Lift rotations that commute with the parent's stretch to the seed TRS."""
    left, scales, right_t = parent_axes
    # The orthogonal complement of a repeated pair is a distinguished axis.
    # A proper rotation can preserve or reverse that axis. Both map the
    # transverse part of the seed direction onto that of the pole.
    axis_index = 0 if scales[0] - scales[1] > scales[1] - scales[2] else 2
    transverse = np.delete(scales, axis_index)
    axis = np.eye(3)[axis_index]

    def frame(direction):
        radial = left.T @ direction
        radial[axis_index] = 0.
        length = math.hypot(*radial)
        radial = radial / length if length else np.eye(3)[(axis_index + 1) % 3]
        return np.column_stack((axis, radial, np.cross(axis, radial)))

    if abs(transverse[0] - transverse[1]) <= 32 * np.finfo(float).eps * scales[0]:
        before, after = frame(source), frame(target)
        def axial_symmetries():
            for sign in (1., -1.):
                yield (after * [sign, 1., sign]) @ before.T
                axial = float(axis @ (left.T @ source))
                radial = math.hypot(*(source - left @ axis * axial))
                constant = left @ axis * (sign * axial)
                cosine, sine = (left @ before[:, i] * radial for i in (1, 2))
                # Coordinate intervals can have very different precision.
                # Solve their ray boundaries instead of choosing only the
                # azimuth of the rounded central pole position.
                for angle in _fold_ray_angles(constant, cosine, sine, bounds):
                    c, s = math.cos(angle), math.sin(angle)
                    frame_turn = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
                    yield ((before @ frame_turn) * [sign, 1., sign]) @ before.T
        symmetries = axial_symmetries()
    else:
        # Distinct singular values permit half turns about each principal axis.
        symmetries = [np.diag(2 * basis - 1) for basis in np.eye(3)]
    for symmetry in symmetries:
        # Conjugating by the right singular basis gives a local rotation
        # without an inverse scale magnifying errors in the world matrices.
        world_turn = left @ symmetry @ left.T
        if np.max(np.abs(world_turn @ source - target)) <= direction_tolerance:
            turn = right_t.T @ symmetry @ right_t
            rotation = quaternion(qmul(matrix_quaternion(turn), seed['rotation']))
            yield dict(rotation=rotation.tolist(), scale=seed['scale'])


def _fold_scale_columns(matrix, numerator, denominator, bounded_ratio=1.):
    """Multiply columns by ratios without overflowing intermediate ratios."""
    m, me = np.frexp(matrix)
    n, ne = np.frexp(numerator)
    d, de = np.frexp(denominator)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        return np.ldexp(m * bounded_ratio * (n / d), me + ne - de)


def _fold_axis_permutations(root, seed, source):
    """Permute local axes when their world directions retain all pairwise angles."""
    # Only ratios of column lengths are needed; keep even near-maximum
    # columns bounded before taking their Euclidean lengths.
    column_scales = np.max(np.abs(root), axis=0)
    normalized = root / column_scales
    lengths = np.array([math.hypot(*normalized[:, i]) for i in range(3)])
    axes = normalized / lengths
    gram = axes.T @ axes
    coordinates = np.linalg.solve(axes, source)
    scales = vector(seed['scale'])
    for order in permutations(range(3)):
        indices = list(order)
        for signs in product((1., -1.), repeat=3):
            permutation = np.eye(3)[:, indices] * signs
            if np.array_equal(permutation, np.eye(3)) or np.linalg.det(permutation) < 0:
                continue
            if np.max(np.abs(permutation.T @ gram @ permutation - gram)) > 32 * np.finfo(float).eps:
                continue
            # Match the original world column lengths with local scales. The
            # resulting rigid turn can still be followed by a parent symmetry.
            rotation = quaternion(qmul(seed['rotation'], matrix_quaternion(permutation)))
            # Even the bounded length ratio can overflow a near-maximum seed
            # before the column scale ratio compensates for it.
            adjusted = _fold_scale_columns(scales[indices], column_scales, column_scales[indices],
                                           lengths / lengths[indices])
            if not np.isfinite(adjusted).all():
                continue
            reoriented = dict(rotation=rotation.tolist(), scale=adjusted.tolist())
            yield reoriented, axes @ (permutation @ coordinates)


def _fold_symmetry_candidates(parent_axes, root, seed, source, direction, direction_tolerance, bounds):
    yield from _fold_parent_axis_turns(parent_axes, seed, source, direction, direction_tolerance, bounds)
    for permuted, axis in _fold_axis_permutations(root, seed, source):
        if np.max(np.abs(axis - direction)) <= direction_tolerance:
            yield permuted
        yield from _fold_parent_axis_turns(parent_axes, permuted, axis, direction, direction_tolerance, bounds)


def _fold_partial_products(left, right):
    """Intermediate terms of a matrix product with one twist-dependent factor."""
    # Matrix kernels can accumulate the dot products in different orders.
    # Each product or partial sum uses a proper subset of at most four terms.
    terms = [left[..., :, k:k+1] * right[..., k:k+1, :] for k in range(left.shape[-1])]
    for count in range(1, len(terms)):
        for subset in combinations(terms, count):
            yield sum(subset)


def _fold_finite_twists(turn_parts, frames, pivot, descendants, relative_parent, local_parts):
    """Split arcs at float limits of completed FK entries and intermediate sums."""
    # Work in units of the float limit, so even the difference between
    # opposite near-maximum positions fits. Only positions use the pivot.
    with np.errstate(under='ignore'):
        columns = np.stack(frames)[:, :3] / np.finfo(float).max
        columns[:, :, 3] -= columns[0, :, 3].copy()
        # Each frame has constant, cosine and sine matrices for the turn.
        world = np.asarray(turn_parts) @ columns[:, None]
        world[:, 0, :, 3] += pivot / np.finfo(float).max
        limits = list(world)
        # At the root the local transform varies. Below it the parent
        # varies, including its absolute position in the fourth column.
        limits.extend(_fold_partial_products(relative_parent, local_parts))
        for parent_index, transform in descendants:
            limits.extend(_fold_partial_products(world[parent_index], transform))
        constant, cosine, sine = np.concatenate(limits, axis=2)
    boundaries = set()
    for a, b, c in zip(constant.flat, cosine.flat, sine.flat):
        radius = math.hypot(b, c)
        if not radius:
            continue
        for level in (-1., 1.):
            if abs(level - a) <= radius:
                center = math.atan2(c, b)
                offset = math.acos((level - a) / radius)
                boundaries.update(((center - offset) % math.tau, (center + offset) % math.tau))
    if boundaries:
        ordered = sorted(boundaries)
        for start, end in zip(ordered, [*ordered[1:], ordered[0] + math.tau]):
            yield (start + end) / 2
        yield from ordered


def _fold_root_transform(parent, frames, pivot, descendants, seed, source, target, target_resolution,
                         fits_after_constraints):
    """Choose a rigid pole turn that is representable as local TRS.

    Pole direction fixes the swing, but leaves a twist about that direction.
    Under a scaled parent the shortest swing can require local shear even when
    another twist preserves the entire closed seed with an ordinary local TRS.
    Orthogonality of each pair of local columns is a degree-two trigonometric
    polynomial in that twist. Its half-angle substitution is a quartic, so
    checking the three finite root sets is bounded and needs no pose iteration.
    """
    # Normalize bounded vectors before the native quaternion helper squares
    # their components. Pole distance must not change a representable ray.
    target_scale = float(np.max(np.abs(target)))
    target, target_resolution = target / target_scale, target_resolution / target_scale
    source, direction = unit(source / np.max(np.abs(source))), unit(target)
    swing = qmatrix(qbetween(source, direction))
    target_length = math.hypot(*target)
    identity = np.eye(3)
    # Cancel root column magnitudes before solving for the world turn. Local
    # bone scales can span many orders even when the parent is well-conditioned.
    root = frames[0][:3, :3]
    column_scales = np.max(np.abs(root), axis=0)
    require(np.all(column_scales > 0), 'RIG_SINGULAR_TRANSFORM',
            'Closed-chain pole steering needs an invertible root transform.')
    scaled_root = root / column_scales
    # The measured turn uses a linear solve. Allow its conditioning to amplify
    # arithmetic roundoff, but cap the error even for poorly resolved frames.
    eps = np.finfo(float).eps
    # Solve against unit-sized parent columns. Restore their scales on the
    # rows of the local solution, together with the root column scales.
    parent_scales = np.max(np.abs(parent), axis=0)
    require(np.all(parent_scales > 0), 'RIG_SINGULAR_TRANSFORM',
            'Closed-chain pole steering needs an invertible parent transform.')
    relative_parent = parent / parent_scales
    # The SVD supplies symmetry candidates and a capped error estimate only.
    # It may lose tiny stretches, so leave invertibility to the scaled solve.
    with np.errstate(under='ignore'):
        parent_axes = np.linalg.svd(parent / np.max(parent_scales))
    stretches = parent_axes[1]
    parent_condition = stretches[0] / max(stretches[-1], stretches[0] / 4096)
    conditioning = max(parent_condition, np.linalg.cond(scaled_root))
    roundoff = min(16 * conditioning, 65536) * eps
    # This scalar only filters candidate generators. Final pole admission uses
    # the independently resolved coordinate intervals below, so a large X
    # origin cannot conceal a well-resolved mismatch in Y or Z.
    direction_tolerance = roundoff + 2 * math.hypot(*target_resolution) / target_length
    extent = target_resolution / target_length + roundoff
    bounds = (direction - extent, direction + extent)

    def pole_matches(axis):
        # A pole specifies a ray, not an elbow distance. Intersect the positive
        # ray with each coordinate's rounding interval without letting a far
        # pole's spacing inherit the first segment's much shorter length.
        lower, upper = 0., math.inf
        for component, observed, spacing in zip(axis, target, target_resolution):
            error = spacing + roundoff * target_length
            if component == 0:
                if abs(observed) > error:
                    return False
                continue
            endpoints = ((observed - error) / component, (observed + error) / component)
            lower, upper = max(lower, min(endpoints)), min(upper, max(endpoints))
            if lower > upper:
                return False
        return upper > 0

    # An overflowing ancestor prevents absolute pivot evaluation. In that
    # case the relative pivot is useful for candidate generation only; every
    # candidate must pass the ordered constraints and full absolute FK.
    unknown_pivot = pivot is None
    if unknown_pivot:
        pivot = frames[0][:3, 3]
    fk_parent = np.eye(4)
    fk_parent[:3, :3] = parent

    def pole_error(oriented):
        try:
            local = compose(rotation=oriented['rotation'], scale=oriented['scale'])
        except RigError as exc:
            if exc.report['code'] == 'RIG_SINGULAR_TRANSFORM':
                return math.inf
            raise
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            candidate = fk_parent @ local
            candidate[:3, 3] = pivot
            root_overflow = not np.isfinite(candidate).all()
            if root_overflow:
                # Check rigidity and pole alignment in seed units even when
                # absolute FK overflows. Only a match warrants an FK error.
                scaled_local = _fold_scale_columns(local[:3, :3], parent_scales[:, None], column_scales)
                world = relative_parent @ scaled_local
            else:
                world = candidate[:3, :3] / column_scales
        if not np.isfinite(world).all():
            return math.inf
        turn = np.linalg.solve(scaled_root.T, world.T).T
        if np.linalg.det(turn) > 0 and np.max(np.abs(turn.T @ turn - identity)) <= roundoff:
            axis = turn @ source
            if pole_matches(axis):
                if unknown_pivot or root_overflow:
                    return (np.max(np.abs(axis - direction))
                            if fits_after_constraints(oriented) else math.inf)
                # A finite root can still overflow a descendant, including
                # branches outside the chain. Replay FK in hierarchy order.
                products = [candidate]
                with np.errstate(over='ignore', invalid='ignore'):
                    for parent_index, transform in descendants:
                        product_world = products[parent_index] @ transform
                        if not np.isfinite(product_world).all():
                            # A local limit may correct the overflow before
                            # the first world read. Check the full pass once.
                            if not fits_after_constraints(oriented):
                                return math.inf
                            break
                        products.append(product_world)
                return np.max(np.abs(axis - direction))
        return math.inf

    def try_world_turn(rotation):
        value = np.eye(4)
        try:
            solved = np.linalg.solve(relative_parent, rotation @ scaled_root)
            value[:3, :3] = _fold_scale_columns(solved, column_scales, parent_scales[:, None])
            if not np.isfinite(value).all():
                return None
            oriented = decompose(value)
        except RigError as exc:
            if exc.report['code'] in ('RIG_SHEAR', 'RIG_SINGULAR_TRANSFORM', 'RIG_NONFINITE'):
                return None
            raise
        columns = value[:3, :3] / oriented['scale']
        if np.max(np.abs(columns.T @ columns - identity)) > 128 * eps:
            return None
        return oriented if math.isfinite(pole_error(oriented)) else None

    oriented = try_world_turn(swing)
    if oriented is not None:
        return oriented
    # Different sign choices can represent the same pole with different
    # rounding after FK. Prefer a well-resolved fit whenever one is available.
    closest, best_error = None, math.inf
    for oriented in _fold_symmetry_candidates(parent_axes, root, seed, source, direction, direction_tolerance, bounds):
        error = pole_error(oriented)
        if error <= 16 * eps:
            return oriented
        if math.isfinite(error) and error <= best_error:
            closest, best_error = oriented, error
    if closest is not None:
        return closest

    parallel = np.outer(direction, direction)
    perpendicular = np.eye(3) - parallel
    x, y, z = direction
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    turn_parts = tuple(part @ swing for part in (parallel, perpendicular, cross))
    world_parts = tuple(part @ scaled_root for part in turn_parts)
    solved = np.linalg.solve(relative_parent, np.stack(world_parts))
    require(np.isfinite(solved).all() and np.any(solved, axis=(0, 1)).all(), 'RIG_SHEAR',
            'Cannot resolve a rigid closed-chain pole turn.')
    # Divide each row by its parent scale, cancelling a common power of
    # two per column across all three parts before restoring the exponents.
    mantissa, exponent = np.frexp(solved)
    scale, shift = np.frexp(parent_scales[:, None])
    exponent -= shift
    # Zero entries have no scale and must not set the column exponent.
    largest = np.max(exponent, axis=(0, 1), where=solved != 0, initial=np.iinfo(exponent.dtype).min)
    with np.errstate(under='ignore'):
        constant, cosine, sine = np.ldexp(mantissa / scale, exponent - largest)
    # For uniform parents every twist preserves orthogonality, so the
    # polynomial roots alone need not sample any finite arc.
    # Parent column scales cancel against the rows of the local solution
    # in each FK product. Restore only the root column scales in limit units.
    local_parts = _fold_scale_columns(solved, column_scales, np.finfo(float).max)
    candidates = list(_fold_finite_twists(turn_parts, frames, pivot, descendants,
                                          relative_parent, local_parts))
    roots = [math.pi]  # The half-angle substitution omits this point.
    for i, j in ((0, 1), (0, 2), (1, 2)):
        c0 = constant[:, i] @ constant[:, j] + .5 * (
            cosine[:, i] @ cosine[:, j] + sine[:, i] @ sine[:, j])
        c1 = constant[:, i] @ cosine[:, j] + cosine[:, i] @ constant[:, j]
        s1 = constant[:, i] @ sine[:, j] + sine[:, i] @ constant[:, j]
        c2 = .5 * (cosine[:, i] @ cosine[:, j] - sine[:, i] @ sine[:, j])
        s2 = .5 * (cosine[:, i] @ sine[:, j] + sine[:, i] @ cosine[:, j])
        coefficients = np.array([c0-c1+c2, 2*s1-4*s2, 2*c0-6*c2, 2*s1+4*s2, c0+c1+c2])
        coefficient_magnitude = float(np.max(np.abs(coefficients)))
        if coefficient_magnitude:
            # Multiple real roots can acquire small imaginary parts in a
            # polynomial solve. Every candidate is checked in the original
            # matrices, so retaining its real part cannot admit local shear.
            for value in np.roots(coefficients / coefficient_magnitude):
                if math.isfinite(float(value.real)):
                    roots.append(2 * math.atan(float(value.real)))
    # Prefer arc interiors to entries at the rounding limit.
    for angle in candidates + sorted(roots, key=abs):
        rotation = (parallel + math.cos(angle) * perpendicular + math.sin(angle) * cross) @ swing
        oriented = try_world_turn(rotation)
        if oriented is not None:
            return oriented
    raise RigError('RIG_SHEAR', 'Closed-chain pole turn is not representable as local TRS.')


def _solve_fk(skeleton, pose, frame):
    """Subtract travel before FK so small joint offsets survive at distant roots."""
    if frame is None:
        return evaluate_fk(skeleton, pose)
    root = skeleton['root']
    bones = pose['bones']
    local = bones.get(root, {})
    rest = next(b['rest'] for b in skeleton['bones'] if b['id'] == root)
    translation = vector(local.get('translation', rest['translation'])) - frame
    relative = {**local, 'translation': translation.tolist()}
    return evaluate_fk(skeleton, {**pose, 'bones': {**bones, root: relative}})


def _chain_points_and_lengths(skeleton: dict, names: list[str], pose=None, frame=None):
    """Use the same evaluated segment boundary for rest and runtime poses."""
    world = _solve_fk(skeleton, pose, frame)
    points = np.array([world[name][:3, 3] for name in names])
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    require(np.all(lengths > 1e-8), 'RIG_IK_LENGTH', 'IK segments must have measurable length.')
    return points, lengths, world


def validate_chain(skeleton: dict, chain: dict) -> None:
    validate_contract(chain, 'IKChain')
    bones = {b['id']: b for b in skeleton['bones']}
    names = chain['bones']
    require(len(set(names)) == len(names) and all(n in bones for n in names), 'RIG_IK_CHAIN', 'IK references invalid bones.')
    require(all(bones[b]['parent'] == a for a, b in zip(names, names[1:])),
            'RIG_IK_CHAIN', 'IK chains must follow direct parent relationships.')
    require(chain['solver'] != 'two-bone' or len(names) == 3, 'RIG_IK_CHAIN', 'Two-bone IK needs two segments and an endpoint.')
    if 'orientation' in chain:
        quaternion(chain['orientation'], strict=True)
    _chain_points_and_lengths(skeleton, names)


def validate_controllers(skeleton: dict, controllers: dict) -> None:
    """Validate every declared controller, including chains unused by clips."""
    validate_contract(controllers, 'RigController')
    ids = set()
    for chain in controllers['ik']:
        require(chain['id'] not in ids, 'RIG_IK_ID', 'IK chain IDs must be unique.', asset=chain['id'])
        ids.add(chain['id'])
        validate_chain(skeleton, chain)
    constraint_order(skeleton, controllers['constraints'])


SCALE_CORRECTION = 'Use uniform scale on the IK chain bones and their ancestors, or choose a pose their scale permits.'


@contextmanager
def _scale_diagnostics(asset: str | None):
    """Report frames sheared by a rotated non-uniform scale as a scale limit.

    decompose() describes shear as a mesh defect. While solving IK the mesh is
    not at fault: a rotation below a non-uniformly scaled bone caused it.
    """
    try:
        yield
    except RigError as exc:
        if exc.report['code'] != 'RIG_SHEAR' or asset is None:
            raise
        raise RigError('RIG_IK_SCALE', 'Non-uniform bone scale shears a frame that this IK solve needs to read.',
                       asset=asset, correction='Use uniform scale on this bone and its ancestors, or choose a pose their scale permits.') from exc


def _scales_uniformly(frame: np.ndarray) -> bool:
    """Whether a frame keeps length ratios and angles, up to scale rounding.

    Bones below it get normalized axes that are off square by at most half of
    this squared-stretch spread. The bound stays inside the 1e-6 that decompose()
    accepts, so imported single-precision scales keep the rigid solution.
    """
    bound = float(np.max(np.abs(frame)))
    require(math.isfinite(bound) and bound > 0, 'RIG_SINGULAR_TRANSFORM',
            'IK needs a finite, invertible parent transform.')
    frame = frame / bound
    try:
        stretches = np.linalg.eigvalsh(frame.T @ frame)
    except np.linalg.LinAlgError as exc:
        raise RigError('RIG_SINGULAR_TRANSFORM', 'IK needs a usable parent transform.') from exc
    return bool(stretches[2] - stretches[0] <= 1.5e-6 * stretches[1])


def _placement_error(bone, desired, placed, tolerance=0.):
    expected = math.hypot(*desired)
    observed = math.hypot(*placed)
    require(math.isfinite(expected) and math.isfinite(observed), 'RIG_NONFINITE',
            'IK segment length exceeds finite representation.')
    change = 'length' if abs(expected - observed) > tolerance else 'direction'
    return RigError('RIG_IK_SCALE', f'Non-uniform bone scale changes the {change} of a rotated IK segment.',
                    asset=bone, expected=expected, observed=observed, correction=SCALE_CORRECTION)


def _ik_distance(first, second):
    distance = math.dist(first, second)
    require(math.isfinite(distance), 'RIG_NONFINITE', 'IK distance exceeds finite representation.')
    return distance


def _segment_scale_error(name, desired, placed, tolerance, reference_length):
    if reference_length is not None:
        desired = (desired / math.hypot(*desired)) * reference_length
    # Even an ordinary rigid turn rounds when converted back through a
    # quaternion and FK. Do not attribute a few ulps of that turn to scale.
    # The final endpoint still has to meet the unmodified chain tolerance.
    roundoff = 32 * np.finfo(float).eps * math.hypot(*desired)
    if _ik_distance(placed, desired) > max(tolerance, roundoff):
        return _placement_error(name, desired, placed, tolerance)
    return None


def _scaled_segment_rotation(frame, bone, override, offset, desired, tolerance, reference_length=None):
    """Rotate one segment below a non-uniformly scaled parent frame.

    Solve in the parent's own coordinates, where the local rotation acts, so a
    sheared world product never has to be decomposed. The direction is exact,
    but the parent scale can still change the segment length. Return that as an
    error beside the rotation: rotations alone cannot reach the requested joint
    position, but an iterative caller may request a better one.
    """
    seed = {**bone['rest'], **override}
    source = np.asarray(seed['scale']) * offset
    try:
        wanted = np.linalg.solve(frame, desired)
    except np.linalg.LinAlgError as exc:
        raise RigError('RIG_SINGULAR_TRANSFORM', 'IK needs an invertible parent transform.') from exc
    require(np.isfinite(wanted).all() and np.max(np.abs(wanted)) > 0,
            'RIG_SINGULAR_TRANSFORM', 'IK needs a usable parent transform.')
    swing = qbetween(qmatrix(seed['rotation']) @ (source / np.max(np.abs(source))),
                     wanted / np.max(np.abs(wanted)))
    rotation = quaternion(qmul(swing, seed['rotation']))
    placed = frame @ qmatrix(rotation) @ source
    return rotation, _segment_scale_error(bone['id'], desired, placed, tolerance, reference_length)


@dataclass
class _SwingAttempt:
    # Keep this across passes, even if a later constraint raises.
    prefer_world: bool = False
    replaced_world: bool = False


def _orient_chain(skeleton: dict, pose: dict, names: list[str], targets: np.ndarray,
                  tolerance: float, attempt: _SwingAttempt, seed_world: dict, solve_frame) -> tuple[dict, RigError | None]:
    """Turn the segments, tracking the first scale error and any discarded world swing."""
    result, scale_error = deepcopy(pose), None
    bones = {b['id']: b for b in skeleton['bones']}
    for i, name in enumerate(names[:-1]):
        world = _solve_fk(skeleton, result, solve_frame)
        current = world[names[i+1]][:3, 3]-world[name][:3, 3]
        desired = targets[i+1]-targets[i]
        if np.linalg.norm(current) < 1e-9 or np.linalg.norm(desired) < 1e-9:continue
        parent = bones[name]['parent']
        if parent:
            # Measure the current offset (including translation constraints)
            # in the seed frame. Subtracting translated targets loses length
            # precision at distant origins, even for a rigid swing.
            child = names[i+1]
            offset = vector({**bones[child]['rest'], **result['bones'].get(child, {})}['translation'])
            length = math.hypot(*(seed_world[name][:3, :3] @ offset))
        if parent and not _scales_uniformly(world[parent][:3, :3]):
            override = result['bones'].setdefault(name, {})
            # Preserve the original world-space swing when it really places the
            # segment. In a half turn, its twist can be essential to a hinge.
            try:
                world_q = qmul(qbetween(current, desired), decompose(world[name])['rotation'])
                parent_q = decompose(world[parent])['rotation']
                candidate = quaternion(qmul(qinverse(parent_q), world_q))
                seed = {**bones[name]['rest'], **override}
                placed = world[parent][:3, :3] @ qmatrix(candidate) @ (np.asarray(seed['scale']) * offset)
                if attempt.prefer_world or _segment_scale_error(name, desired, placed, tolerance, length) is None:
                    override['rotation'] = candidate.tolist()
                    continue
                attempt.replaced_world = True
            except RigError as exc:
                if exc.report['code'] not in ('RIG_SHEAR', 'RIG_SINGULAR_TRANSFORM'):
                    raise
            rotation, error = _scaled_segment_rotation(
                world[parent][:3, :3], bones[name], override, offset, desired, tolerance, length)
            override['rotation'] = rotation.tolist()
            scale_error = scale_error or error
            continue
        swing = qbetween(current, desired)
        world_q = qmul(swing, decompose(world[name])['rotation'])
        parent_q = decompose(world[parent])['rotation'] if parent else [0, 0, 0, 1]
        result['bones'].setdefault(name, {})['rotation'] = quaternion(qmul(qinverse(parent_q), world_q)).tolist()
        if parent:
            # Keep the rigid path for rounded scales, but remember a real
            # segment placement error if the final endpoint also misses.
            frame = world[parent][:3, :3]
            normalized = frame / np.max(np.abs(frame))
            gram = normalized.T @ normalized
            if np.max(np.abs(gram - np.eye(3) * np.trace(gram) / 3)) > 32 * np.finfo(float).eps:
                placed_world = _solve_fk(skeleton, result, solve_frame)
                placed = placed_world[name][:3, :3] @ offset
                # Compare with the same rigid swing before translation so
                # rounding of the current direction cancels as well.
                rigid = qmatrix(swing) @ (world[name][:3, :3] @ offset)
                scale_error = scale_error or _segment_scale_error(name, rigid, placed, tolerance, length)
    return result, scale_error


# Minimum FK-to-IK matching pole distance, far above the 1e-8 m pole-degeneracy
# cutoff in _pole_perpendicular. Ordinary matches keep their reach distance.
MIN_MATCHING_POLE_DISTANCE = 1e-6
_POLE_CUTOFF = 1e-8


def _pole_projection(direction, delta):
    along = np.dot(delta, direction)
    return delta - direction * along, along


def _pole_perpendicular(direction, origin, pole, cutoff=_POLE_CUTOFF):
    perpendicular, _ = _pole_projection(direction, pole - origin)
    if np.linalg.norm(perpendicular) < cutoff:
        perpendicular = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    if np.linalg.norm(perpendicular) <= 1e-10:
        perpendicular = perpendicular / np.max(np.abs(perpendicular))
    return unit(perpendicular)


def _matching_pole(points, reach, reach_axis):
    if len(points) == 3:
        bend = _matching_bend(points[0], points[1], points[-1], reach)
    else:
        # FABRIK steers each joint around its own neighbor axis.
        bend = _pole_perpendicular(reach_axis, points[0], points[1])
    # Keep near-closed matching poles above the solver's projection cutoff.
    return points[0] + bend * max(reach, MIN_MATCHING_POLE_DISTANCE)


def _coordinate_resolution(value):
    return np.array([math.ulp(float(coordinate)) for coordinate in value])


def _normalized_error(value, direction, error):
    """Bound each normalized component over a coordinate box excluding zero."""
    lower, upper = value - error, value + error
    min_abs = np.maximum(np.abs(value) - error, 0.)
    max_abs = np.abs(value) + error
    bounds = np.empty(3)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        near = math.hypot(min_abs[j], min_abs[k])
        far = math.hypot(max_abs[j], max_abs[k])
        # Each component increases with its numerator. Increasing either
        # other magnitude moves it toward zero.
        lo = lower[i] / math.hypot(lower[i], near if lower[i] < 0 else far)
        hi = upper[i] / math.hypot(upper[i], near if upper[i] > 0 else far)
        bounds[i] = max(direction[i] - lo, hi - direction[i])
    return bounds + 4 * _coordinate_resolution(direction)


def _matching_pole_error(points, reach, reach_axis):
    """Propagate coordinate resolution through the matching pole's construction."""
    origin = points[0]
    origin_error = _coordinate_resolution(origin)
    offset = points[-1] - origin
    offset_error = _coordinate_resolution(points[-1]) + origin_error + _coordinate_resolution(offset)
    reach_error = math.hypot(*offset_error) + 3 * math.ulp(reach)
    if reach_error >= reach:
        return None
    axis_error = _normalized_error(offset, reach_axis, offset_error)
    first = points[1] - origin
    first_error = _coordinate_resolution(points[1]) + origin_error + _coordinate_resolution(first)
    bend, along = _pole_projection(reach_axis, first)
    bend_length = np.linalg.norm(bend)
    if bend_length < _POLE_CUTOFF:
        return None
    # Bound the dot product, then carry that scalar only along the reach axis.
    along_error = (np.dot(np.abs(first), axis_error)
                   + np.dot(np.abs(reach_axis) + axis_error, first_error)
                   + 3 * np.finfo(float).eps * np.dot(np.abs(first), np.abs(reach_axis)))
    projected_error = (np.abs(reach_axis) * along_error
                       + (abs(along) + along_error) * axis_error
                       + _coordinate_resolution(reach_axis * along))
    bend_error = first_error + projected_error + _coordinate_resolution(bend)
    if math.hypot(*bend_error) >= bend_length:
        return None
    bend_direction = bend / bend_length
    direction_error = _normalized_error(bend, bend_direction, bend_error)
    distance = max(reach, MIN_MATCHING_POLE_DISTANCE)
    distance_error = min(reach_error, max(0., reach - MIN_MATCHING_POLE_DISTANCE + reach_error))
    return (origin_error + (distance + distance_error) * direction_error
            + np.abs(bend_direction) * distance_error
            + _coordinate_resolution(bend_direction * distance))


def carried_pole_cutoff(skeleton: dict, pose: dict | None, chain: dict) -> float:
    """Scale the pole cutoff by the smallest root-relative stretch."""
    root = skeleton['root']
    if chain['bones'][0] == root:return _POLE_CUTOFF
    bone = next(b for b in skeleton['bones'] if b['id'] == root)
    local = {**bone['rest'], **(pose or {}).get('bones', {}).get(root, {})}
    return _POLE_CUTOFF * float(np.min(np.asarray(local['scale']) / np.asarray(bone['rest']['scale'])))


def carried_pole(skeleton: dict, pose: dict | None, chain: dict) -> np.ndarray:
    """World position of a chain's stored pole after the character's root has moved.

    A stored pole is authored beside the rest pose. It belongs to the character,
    so it takes the whole root transform (travel, turn and scale) since rest.
    When the chain starts at the skeleton root, it follows translation only.
    Without that, a limb that walks past the rest-pose point bends backwards.
    """
    frame, offset = _carried_pole_frame(skeleton, pose, chain)
    if frame is None:
        return offset
    with np.errstate(over='ignore', invalid='ignore'):
        pole = frame + offset
    require(np.isfinite(pole).all(), 'RIG_NONFINITE', 'Carried IK pole exceeds finite representation.')
    return pole


def _carried_pole_frame(skeleton, pose, chain):
    pole = vector(chain['pole'])
    root = skeleton['root']
    bone = next(b for b in skeleton['bones'] if b['id'] == root)
    local = {**bone['rest'], **(pose or {}).get('bones', {}).get(root, {})}
    rest, moved = transform_matrix(bone['rest']), transform_matrix(local)
    if chain['bones'][0] == root:
        # The solver turns this root as a joint of the limb. Only its position
        # is travel; following its rotation would steer the limb by itself.
        moved[:3, :3] = rest[:3, :3]
    if np.array_equal(rest, moved):
        return None, pole
    with np.errstate(over='ignore', invalid='ignore'):
        offset = pole-rest[:3, 3]
        if not np.array_equal(rest[:3, :3], moved[:3, :3]):
            offset = moved[:3, :3] @ np.linalg.solve(rest[:3, :3], offset)
    require(np.isfinite(offset).all(), 'RIG_NONFINITE', 'Carried IK pole exceeds finite representation.')
    return moved[:3, 3], offset


def _orientation_barrier(skeleton: dict, constraints: list[dict], endpoint: str) -> int:
    """Split the validated order before any consumer of the endpoint pose."""
    # Follow the same parent/target edges validated by constraint_order().
    # Keep a contiguous suffix so every constraint still runs once, in order.
    dependents = {b['id']: [] for b in skeleton['bones']}
    for bone in skeleton['bones']:
        if bone['parent']:
            dependents[bone['parent']].append(bone['id'])
    for c in constraints:
        if c['type'] in ('copy-position', 'copy-rotation', 'aim') and 'target' in c:
            dependents[c['target']].append(c['bone'])
    affected, pending = set(), [endpoint]
    while pending:
        name = pending.pop()
        if name in affected:continue
        affected.add(name)
        pending.extend(dependents[name])
    return next((i for i, c in enumerate(constraints) if c['bone'] in affected),
                len(constraints))


def _cross_term_magnitudes(left, right):
    """Sum the two product magnitudes for each cross product component."""
    return left[[1, 2, 0]] * right[[2, 0, 1]] + left[[2, 0, 1]] * right[[1, 2, 0]]


def _pole_determinant(axis, joint, toward, axis_error, joint_error, pole_error):
    """Return the scalar triple product and its coordinate and arithmetic error."""
    cross = np.cross(joint, toward)
    determinant = np.dot(axis, cross)
    linear_error = (np.dot(np.abs(cross), axis_error)
                    + np.dot(np.abs(np.cross(toward, axis)), joint_error)
                    + np.dot(np.abs(np.cross(axis, joint)), pole_error))
    axis_abs, joint_abs, pole_abs = np.abs(axis), np.abs(joint), np.abs(toward)
    # Expand the remaining terms with two or three perturbed coordinates.
    mixed_error = (
        np.dot(axis_abs + axis_error, _cross_term_magnitudes(joint_error, pole_error))
        + np.dot(axis_error, _cross_term_magnitudes(joint_error, pole_abs)
                 + _cross_term_magnitudes(joint_abs, pole_error)))
    # Bound rounding in the determinant and its error terms by the sum of the
    # six absolute products. Each term has two multiplications and at most
    # three additions or subtractions in the cross and dot products.
    magnitude = np.dot(axis_abs + axis_error,
                       _cross_term_magnitudes(joint_abs + joint_error, pole_abs + pole_error))
    rounding_error = 8 * np.finfo(float).eps * magnitude
    return determinant, linear_error + mixed_error + rounding_error


def _within_pole_resolution(start, end, joint, pole):
    """Test the supplied pole against one coordinate step per original point."""
    points = (start, end, joint, pole)
    steps = [_coordinate_resolution(point) for point in points]
    # The short axis can lose precision when its two segments cancel.
    segment_steps = (_coordinate_resolution(joint - start), _coordinate_resolution(end - joint))

    # Binary floats and their steps are dyadic. Scale to common integer
    # units so cancellation in long offsets costs no extra tolerance.
    scale = float(min(map(min, [*steps, *segment_steps]))).as_integer_ratio()[1]

    def scaled(row):
        ratios = (float(x).as_integer_ratio() for x in row)
        return tuple(n * (scale // d) for n, d in ratios)

    def cross(a, b):
        return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

    vertices = list(map(scaled, points))
    a, b, c = [tuple(x - y for x, y in zip(vertex, vertices[0])) for vertex in vertices[1:]]
    gradients = [cross(b, c), cross(c, a), cross(a, b)]
    determinant = sum(x*y for x, y in zip(a, gradients[0]))
    # Moving the origin changes all three offsets together. Combine
    # their signed derivatives before taking any absolute values.
    gradients.insert(0, tuple(-sum(column) for column in zip(*gradients)))
    point_steps = list(map(scaled, steps))
    axis_step = tuple(map(sum, zip(*map(scaled, segment_steps))))

    def bound(axis_end):
        errors = point_steps.copy()
        errors[axis_end] = tuple(x+y for x, y in zip(errors[axis_end], axis_step))
        total = sum(abs(x)*step for gradient, error in zip(gradients, errors)
                    for x, step in zip(gradient, error))
        # In the four-point determinant each pair of perturbations has
        # the opposite edge as coefficient. Triple products have sign +/-1.
        for i, j, k, l in permutations(range(4)):
            total += errors[i][0] * errors[j][1] * errors[k][2]
            if k < l:
                for x, y, z in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    total += errors[i][x] * errors[j][y] * abs(vertices[k][z] - vertices[l][z])
        return total

    # Either neighbor can anchor the axis. Charge segment rounding only
    # to the other end, and require agreement with both choices.
    return abs(determinant) <= bound(0) and abs(determinant) <= bound(1)


def _matched_nested_fold(points, target, pole, pole_cutoff):
    """Recognize an already satisfied pole when its neighbor axes are ill-conditioned."""
    if not np.array_equal(points[-1], target):
        return False
    axes = [points[i+1] - points[i-1] for i in range(1, len(points)-1)]
    lengths = [np.linalg.norm(axis) for axis in axes]
    segment_scale = max(np.linalg.norm(points[i+1] - points[i]) for i in range(len(points)-1))
    if not any(0 < length and pole_cutoff <= length < .01 * segment_scale for length in lengths):
        return False
    # Only admit the actual matching pole, not an independently edited pole.
    reach = np.linalg.norm(target-points[0])
    if not 1e-9 < reach < math.inf:
        return False
    reach_axis = unit(target - points[0])
    expected = _matching_pole(points, reach, reach_axis)
    if not np.array_equal(pole, expected):
        return False
    match_error = _matching_pole_error(points, reach, reach_axis)
    if match_error is None:
        return False
    for i, (axis, length) in enumerate(zip(axes, lengths), 1):
        if length == 0 or length < pole_cutoff:
            continue
        neighbors = (points[i-1], points[i+1])
        errors = tuple(_coordinate_resolution(point) for point in neighbors)
        axis_error = errors[0] + errors[1] + _coordinate_resolution(axis)
        if np.linalg.norm(axis_error) >= length * .01:
            return False
        axis = axis / length
        # The determinant uses the same divisor for each axis component, so
        # only the componentwise division error affects the coplanarity test.
        axis_error = axis_error / length + _coordinate_resolution(axis)
        # The change in the projection operator is the sine of the axis
        # angle. Bound it by the relative axis error plus projection roundoff.
        tilt = np.linalg.norm(axis_error) + 4 * np.finfo(float).eps
        if not _within_pole_resolution(*neighbors, points[i], pole):
            return False
        # Changing the origin along the axis preserves the determinant.
        # Long, nearly parallel offsets can inflate its rounding bound at
        # one end, so require agreement from both neighbors independently.
        for origin, origin_error in zip(neighbors, errors):
            joint = points[i] - origin
            toward = pole - origin
            joint_error = _coordinate_resolution(points[i]) + origin_error + _coordinate_resolution(joint)
            pole_error = _coordinate_resolution(pole) + origin_error + _coordinate_resolution(toward)
            determinant, triple_error = _pole_determinant(
                axis, joint, toward, axis_error, joint_error, pole_error + match_error)
            # Even a zero determinant cannot establish the direction of a
            # projection whose length is lost in roundoff.
            joint_uncertainty = np.linalg.norm(joint_error) + tilt * np.linalg.norm(joint)
            pole_uncertainty = np.linalg.norm(pole_error + match_error) + tilt * np.linalg.norm(toward)
            joint, joint_along = _pole_projection(axis, joint)
            toward, pole_along = _pole_projection(axis, toward)
            jlen, plen = np.linalg.norm(joint), np.linalg.norm(toward)
            if (jlen <= joint_uncertainty or plen - pole_uncertainty < pole_cutoff
                    or np.dot(joint, toward) <= 0):
                return False
            if not abs(determinant) <= triple_error <= .01 * jlen * plen:
                return False
            # Both origins can give large products that nearly cancel.
            # Subtracting any multiple of the axis preserves the determinant,
            # so use the short projected offsets too. Treat the computed
            # multiples as fixed and bound the multiply and subtract steps.
            joint_error += _coordinate_resolution(axis * joint_along) + _coordinate_resolution(joint)
            pole_error += _coordinate_resolution(axis * pole_along) + _coordinate_resolution(toward)
            projected, projected_error = _pole_determinant(
                axis, joint, toward, axis_error,
                joint_error + abs(joint_along) * axis_error,
                pole_error + match_error + abs(pole_along) * axis_error)
            if not abs(projected) <= projected_error:
                return False
    return True


def solve_ik(skeleton: dict, pose: dict, chain: dict, target, *, pole=None,
             constraints=(), orientation=None, pole_cutoff=_POLE_CUTOFF, contact_pose=None) -> IKResult:
    constraints = tuple(constraints)
    attempt = _SwingAttempt()

    def try_world_swings():
        # Constraints can correct the world swing or make a small segment
        # miss matter at the endpoint. Start again from the original pose.
        try:
            alternate = _solve_ik(skeleton, pose, chain, target, pole=pole,
                                  constraints=constraints, orientation=orientation,
                                  pole_cutoff=pole_cutoff, contact_pose=contact_pose,
                                  attempt=_SwingAttempt(prefer_world=True))
        except RigError:
            return None
        return alternate if alternate.converged else None

    try:
        result = _solve_ik(skeleton, pose, chain, target, pole=pole,
                           constraints=constraints, orientation=orientation,
                           pole_cutoff=pole_cutoff, contact_pose=contact_pose, attempt=attempt)
    except RigError:
        # Any later frame read or constraint can depend on the chosen
        # rotation. Only a discarded swing can make a second attempt differ.
        if attempt.replaced_world:
            alternate = try_world_swings()
            if alternate is not None:
                return alternate
        raise
    if not result.converged and attempt.replaced_world:
        return try_world_swings() or result
    return result


def _solve_ik(skeleton: dict, pose: dict, chain: dict, target, *, pole,
              constraints, orientation, pole_cutoff, contact_pose, attempt: _SwingAttempt) -> IKResult:
    validate_chain(skeleton, chain)
    world_target = target = vector(target)
    frame = None
    if contact_pose is not None and pole is None:
        frame, pole = _carried_pole_frame(skeleton, contact_pose, chain)
        pole_cutoff = carried_pole_cutoff(skeleton, contact_pose, chain)
        if frame is not None:
            target = world_target - frame
    else:
        pole = vector(pole if pole is not None else chain['pole'])
    result = deepcopy(pose)
    names = chain['bones']
    points, lengths, seed_world = _chain_points_and_lengths(skeleton, names, result, frame)
    origin = points[0].copy()
    distance = float(np.linalg.norm(target-origin))
    lower = max(0., float(2*lengths.max()-lengths.sum()))
    reachable = lower-1e-7 <= distance <= lengths.sum()+1e-7
    direction = unit(target-origin) if distance > 1e-9 else unit(points[-1]-origin) if np.linalg.norm(points[-1]-origin) > 1e-9 else np.array([0., 1., 0.])
    constrained = constraint_order(skeleton, list(constraints))
    orientation = orientation if orientation is not None else chain.get('orientation')
    barrier = (_orientation_barrier(skeleton, constrained, names[-1])
               if orientation is not None else len(constrained))
    prefix, suffix = constrained[:barrier], constrained[barrier:]

    def apply_pass(current):
        applied = []
        if prefix:
            current, applied = apply_constraints(skeleton, current, prefix, ordered=True,
                                                 frame_diagnostics=_scale_diagnostics)
        if orientation is not None:
            # All endpoint ancestors/targets precede the barrier. Convert the
            # world goal using their finalized FK before limits and followers.
            world = evaluate_fk(skeleton, current)
            parent = next(b['parent'] for b in skeleton['bones'] if b['id'] == names[-1])
            with _scale_diagnostics(parent):
                parent_q = decompose(world[parent])['rotation'] if parent else [0, 0, 0, 1]
            current['bones'].setdefault(names[-1], {})['rotation'] = quaternion(
                qmul(qinverse(parent_q), quaternion(orientation))).tolist()
        if suffix:
            current, following = apply_constraints(skeleton, current, suffix, ordered=True,
                                                   frame_diagnostics=_scale_diagnostics)
            applied.extend(following)
        return current, applied

    def finish(current, applied, count, scale_error=None) -> IKResult:
        final = evaluate_fk(skeleton, current)[names[-1]]
        error = _ik_distance(final[:3, 3], world_target)
        if scale_error and error > tolerance:
            raise scale_error
        with _scale_diagnostics(names[-1]):
            orientation_error = (qangle(decompose(final)['rotation'], orientation)
                                 if orientation is not None else None)
        converged = reachable and error <= tolerance and (orientation_error is None or orientation_error <= 1e-5)
        return IKResult(current, error, bool(reachable), bool(converged), count, applied, orientation_error)

    changes, iterations, scale_error = [], 0, None
    tolerance = chain['tolerance']
    limit = chain['iterations']

    def orient_pass(current, targets):
        return _orient_chain(skeleton, current, names, targets, tolerance, attempt, seed_world, frame)

    with np.errstate(over='ignore', invalid='ignore'):
        pole_delta = pole-origin
    require(np.isfinite(pole_delta).all(), 'RIG_NONFINITE', 'IK pole offset exceeds finite representation.')
    pole_length = math.hypot(*pole_delta)
    # Folded chains use a ray from the origin, with a different default cutoff
    # from the perpendicular projection. Both cutoffs follow the same stretch.
    folded_pole_cutoff = 1e-9 * (pole_cutoff / _POLE_CUTOFF)
    pole_direction = unit(pole_delta / np.max(np.abs(pole_delta))) if pole_length > folded_pole_cutoff else None
    steer_closed_seed = (pole_direction is not None and distance <= 1e-9
                         and np.linalg.norm(points[-1]-origin) <= 1e-9
                         and np.linalg.norm(points[-1]-target) <= tolerance)
    matched_fold = (steer_closed_seed
                    and np.linalg.norm(pole_direction-unit(points[1]-origin)) <= 8*np.finfo(float).eps)
    if chain['solver'] == 'fabrik' and _matched_nested_fold(points, target, pole, pole_cutoff):
        try:
            candidate, candidate_changes = apply_pass(deepcopy(result))
            trial = finish(candidate, candidate_changes, 0)
        except RigError:
            # A failure may depend on the seed pose. Retry from the
            # original and propagate errors from the ordinary solve.
            pass
        else:
            if trial.converged:
                return trial
    if matched_fold:
        result, changes = apply_pass(result)
    elif steer_closed_seed:
        # Rotate the closed seed coherently at its root. Reconstructing every
        # joint from translated world points loses small segments at large
        # origins and changes the seed's internal frames and blended geometry.
        world = seed_world
        root = names[0]
        bones = {bone['id']: bone for bone in skeleton['bones']}
        # Only the pivot needs absolute FK before steering. Travel may
        # overflow a seed descendant that fits after the turn.
        pivot = world[root][:3, 3]
        if frame is not None:
            path = []
            name = root
            while name:
                path.append(bones[name])
                name = bones[name]['parent']
            absolute = None
            try:
                with np.errstate(over='ignore', invalid='ignore'):
                    for ancestor in reversed(path):
                        absolute = bone_world(ancestor, result['bones'].get(ancestor['id'], {}), absolute)
                pivot = absolute[:3, 3]
            except RigError as exc:
                if exc.report['code'] != 'RIG_NONFINITE' or not constrained:
                    raise
                pivot = None
        # Cache descendants in FK order for absolute trial products.
        indices = {root: 0}
        descendants = []
        for name in world:
            parent = bones[name]['parent']
            if parent in indices:
                indices[name] = len(indices)
                local = {**bones[name]['rest'], **result['bones'].get(name, {})}
                descendants.append((indices[parent], transform_matrix(local)))
        frames = [world[name] for name in indices]
        bone = bones[root]
        parent = bone['parent']
        seed = {**bone['rest'], **result['bones'].get(root, {})}
        # Form the first segment before adding the translated world origin.
        # Its native local offset is available exactly; subtracting rounded
        # world points would discard that information at distant origins.
        first = bones[names[1]]
        first_seed = {**first['rest'], **result['bones'].get(names[1], {})}
        source = world[root][:3, :3] @ vector(first_seed['translation'])
        target_resolution = np.array([math.ulp(float(origin[i])) + math.ulp(float(pole[i]))
                                      for i in range(3)])

        def apply_turn(current, oriented):
            current['bones'].setdefault(root, {}).update(
                rotation=oriented['rotation'], scale=oriented['scale'])
            return apply_pass(current)

        fk_overflow = None

        def fits_after_constraints(oriented):
            nonlocal fk_overflow
            # Replay the first rigid match to get the exact failing bone.
            # Only constraints can repair subsequent overflows.
            if fk_overflow is not None and not constrained:
                return False
            try:
                with np.errstate(over='ignore', invalid='ignore'):
                    trial, _ = apply_turn(deepcopy(result), oriented)
                    evaluate_fk(skeleton, trial)
            except RigError as exc:
                if exc.report['code'] != 'RIG_NONFINITE':
                    raise
                if fk_overflow is None:
                    fk_overflow = exc.with_traceback(None)
                return False
            return True

        try:
            oriented = _fold_root_transform(world[parent][:3, :3] if parent else np.eye(3),
                                            frames, pivot, descendants, seed, source, pole_delta,
                                            target_resolution, fits_after_constraints)
        except RigError as exc:
            if exc.report['code'] == 'RIG_SHEAR' and fk_overflow is not None:
                raise fk_overflow from None
            raise
        except np.linalg.LinAlgError as exc:
            raise RigError('RIG_SINGULAR_TRANSFORM',
                           'Closed-chain pole steering needs a numerically invertible transform.') from exc
        result, changes = apply_turn(result, oriented)
        iterations = 1
    elif (len(names) == 3 and distance <= 1e-9
          and abs(lengths[0]-lengths[1]) <= 1e-9):
        # The equal-length folded limit applies to either solver. The pole
        # names the elbow direction directly, without an invented world axis.
        if pole_direction is None:
            bend = unit(points[1]-origin)
        else:
            # Retain the ordinary normalization where the norm is safe.
            with np.errstate(over='ignore', under='ignore'):
                norm = np.linalg.norm(pole_delta)
            bend = pole_delta / norm if EPS < norm < math.inf else pole_direction
        points[1] = origin + bend*lengths[0]
        points[2] = target
        result, scale_error = orient_pass(result, points)
        result, changes = apply_pass(result)
        iterations = 1
    elif chain['solver'] == 'two-bone':
        d = float(np.clip(distance, max(lower, 1e-9), lengths.sum()))
        a, b = lengths
        x = (d*d+a*a-b*b)/(2*d)
        y = math.sqrt(max(0., a*a-x*x))
        points[1] = origin + direction*x + _pole_perpendicular(direction, origin, pole, pole_cutoff)*y
        points[2] = origin + direction*d
        result, scale_error = orient_pass(result, points)
        result, changes = apply_pass(result)
        iterations = 1
    else:
        for iterations in range(1, limit+1):
            if distance >= lengths.sum():
                for i, length in enumerate(lengths):points[i+1] = points[i]+direction*length
            else:
                points[-1] = target
                for i in range(len(points)-2, -1, -1):
                    d = points[i]-points[i+1]
                    points[i] = points[i+1]+unit(d if np.linalg.norm(d) > 1e-10 else [1, 0, 0])*lengths[i]
                points[0] = origin
                for i, length in enumerate(lengths):
                    d = points[i+1]-points[i]
                    points[i+1] = points[i]+unit(d if np.linalg.norm(d) > 1e-10 else direction)*length
                # Pole rotates each intermediate point around its neighbour axis.
                for i in range(1, len(points)-1):
                    axis = points[i+1]-points[i-1]
                    axis_length = np.linalg.norm(axis)
                    if axis_length == 0 or axis_length < pole_cutoff:continue
                    # A scaled contact can have a usable axis shorter than unit() allows.
                    axis = axis / axis_length
                    delta = points[i]-points[i-1]
                    projection = axis*np.dot(delta, axis)
                    radius = np.linalg.norm(delta-projection)
                    points[i] = points[i-1]+projection+_pole_perpendicular(axis, points[i-1], pole, pole_cutoff)*radius
            # An unfinished pass can aim a segment where the scale does not fit
            # and still be corrected by a later one. Only the last error counts.
            result, scale_error = orient_pass(result, points)
            result, current = apply_pass(result)
            changes.extend(current)
            world = _solve_fk(skeleton, result, frame)
            points = np.array([world[name][:3, 3] for name in names])
            if _ik_distance(points[-1], target) <= tolerance or not reachable:break
    return finish(result, changes, iterations, scale_error)


def _matching_bend(root, first, end, reach):
    """Bend direction of a matched seed, resolved relative to its own scale.

    The solver's absolute 1e-8 m perpendicular cutoff would discard the
    measured bend of a valid tiny chain and substitute an arbitrary axis.
    Use the measured perpendicular whenever it exceeds its rounding
    uncertainty; otherwise keep the existing degenerate fallback.
    """
    direction = unit(end-root)
    delta = first-root
    raw = delta-direction*np.dot(delta, direction)
    length = float(np.linalg.norm(raw))
    if length > 0:
        bend = raw/length
        # The first-order change in the signed bend magnitude projects joint
        # coordinate errors along bend, including endpoint-direction error
        # amplified by first-segment length / reach. A large transverse world
        # coordinate must not suppress a resolved bend in the other components.
        coordinate_scale = np.maximum.reduce((np.abs(root), np.abs(first), np.abs(end)))
        rounding = 64*np.finfo(float).eps*np.dot(np.abs(bend), coordinate_scale)
    else:
        rounding = 0.
    if length > rounding*(1.+np.linalg.norm(delta)/reach):
        # Resolved, but possibly below unit()'s absolute 1e-10 floor.
        return bend
    return _pole_perpendicular(direction, root, first)


def match_fk_to_ik(skeleton: dict, pose: dict, chain: dict) -> dict:
    validate_chain(skeleton, chain)
    points, lengths, world = _chain_points_and_lengths(skeleton, chain['bones'], pose)
    reach = float(np.linalg.norm(points[-1]-points[0]))
    if reach <= 1e-9:
        # A valid fully folded chain has a measurable first segment even
        # though its endpoint coincides with its root.
        pole = points[1]
    else:
        pole = _matching_pole(points, reach, unit(points[-1] - points[0]))
    return dict(target=points[-1].tolist(), pole=pole.tolist(),
                orientation=decompose(world[chain['bones'][-1]])['rotation'])
