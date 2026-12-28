"""Static gravity loads for a zero-pose tree, without a physics engine.

``gravity_loads`` takes link and hinge dictionaries. Each link supplies a unique
``link_id``, positive ``mass_kg``, world-space ``com_m`` and three nonnegative
``principal_inertia_kg_m2`` values about its center of mass. Each hinge supplies
``joint_id``, ``parent_link``, ``child_link``, world-space ``origin_m`` and unit
``axis``, ordered ``limits_rad`` containing zero, and nonnegative ``max_torque_nm``. All links
must form one rooted tree. The root's mass is not carried by any hinge.

The result maps joint IDs to absolute holding demand, capacity minus demand
(``margin_nm``), and an ``underpowered`` flag. A demand up to four floating-point
steps above capacity is treated as equal to capacity, with zero margin. Gravity defaults to standard
Earth gravity in world -Z. Positions are metres, mass kilograms, inertia kg m²,
angles radians and torque N m. This is a single-pose static check only.
Invalid input or non-finite intermediate results raise ValueError.
"""
from fractions import Fraction
import math


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label}: expected a finite number')
    try:
        # Check the float range but keep integers exact for moment cancellation.
        finite = math.isfinite(value)
    except (OverflowError, ValueError):
        raise ValueError(f'{label}: expected a finite number') from None
    if not finite:
        raise ValueError(f'{label}: expected a finite number')
    return value


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f'{label}: expected {size} numbers')
    return tuple(_number(v, label) for v in value)


def _id(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{label}: expected a nonempty ID')
    return value


def _load_for_rounding(load_squared):
    """Preserve float rounding of both the load and capacity minus load."""
    # Every binary64 rounding midpoint is a multiple of 2**-1075, even
    # after subtracting an integer or float capacity. Keep exact ties and
    # represent any root between grid points by the middle of its interval.
    scale = 1 << 1075
    scaled = load_squared * scale**2
    lower = math.isqrt(scaled.numerator // scaled.denominator)
    if lower**2 == scaled:
        return Fraction(lower, scale)
    return Fraction(2 * lower + 1, 2 * scale)


def gravity_loads(links, joints, gravity_m_s2=(0, 0, -9.81)):
    """Validate the tree and return joint-specific static holding demands."""
    gravity = tuple(map(Fraction, _vector(gravity_m_s2, 3, 'gravity_m_s2')))
    if not isinstance(links, (list, tuple)) or not links:
        raise ValueError('links: expected a nonempty sequence')
    if not isinstance(joints, (list, tuple)):
        raise ValueError('joints: expected a sequence')
    bodies = {}
    try:
        for link in links:
            name = _id(link['link_id'], 'link_id')
            if name in bodies:
                raise ValueError(f'{name}: duplicate link ID')
            mass = _number(link['mass_kg'], f'{name} mass_kg')
            if mass <= 0:
                raise ValueError(f'{name}: mass must be positive')
            com = _vector(link['com_m'], 3, f'{name} com_m')
            inertia = _vector(link['principal_inertia_kg_m2'], 3, f'{name} inertia')
            smallest, middle, largest = sorted(map(Fraction, inertia))
            if smallest < 0 or largest > smallest + middle:
                raise ValueError(f'{name}: impossible principal inertia')
            bodies[name] = (Fraction(mass), tuple(map(Fraction, com)))
        children = {name: [] for name in bodies}
        incoming = {}
        ids = set()
        records = {}
        for joint in joints:
            name = _id(joint['joint_id'], 'joint_id')
            if name in ids:
                raise ValueError(f'{name}: duplicate joint ID')
            ids.add(name)
            parent = _id(joint['parent_link'], f'{name} parent_link')
            child = _id(joint['child_link'], f'{name} child_link')
            if parent not in bodies or child not in bodies or parent == child or child in incoming:
                raise ValueError(f'{name}: invalid tree reference')
            origin = _vector(joint['origin_m'], 3, f'{name} origin_m')
            axis = _vector(joint['axis'], 3, f'{name} axis')
            length = math.hypot(*axis)
            if not math.isclose(length, 1.0, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f'{name}: axis must be unit length')
            limits = _vector(joint['limits_rad'], 2, f'{name} limits_rad')
            if limits[0] > limits[1]:
                raise ValueError(f'{name}: limits must be ordered')
            if not limits[0] <= 0 <= limits[1]:
                raise ValueError(f'{name}: limits must include zero')
            capacity = _number(joint['max_torque_nm'], f'{name} max_torque_nm')
            if capacity < 0:
                raise ValueError(f'{name}: capacity must be nonnegative')
            incoming[child] = name
            children[parent].append(child)
            records[child] = (name, tuple(map(Fraction, origin)), tuple(map(Fraction, axis)),
                              Fraction(capacity))
    except (KeyError, TypeError) as exc:
        raise ValueError(f'malformed link or joint: {exc}') from None

    roots = set(bodies) - set(incoming)
    if len(roots) != 1:
        raise ValueError('links must form one rooted tree')
    order = []
    stack = [next(iter(roots))]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(children[node])
    if len(order) != len(bodies):
        raise ValueError('links must form one connected tree')

    results = {}
    # Keep exact world moments through translation and projection. Rounding
    # any of these products before cancellation can hide or create a load.
    totals = {}
    for node in reversed(order):
        mass, com = bodies[node]
        try:
            total_mass = mass
            world = [mass * coordinate for coordinate in com]
            for child in children[node]:
                child_mass, child_world = totals.pop(child)
                total_mass += child_mass
                for i in range(3):
                    world[i] += child_world[i]
            totals[node] = total_mass, world
            origin = records[node][1] if node in records else com
            moment = tuple(world[i] - total_mass * origin[i] for i in range(3))
            if not all(math.isfinite(v) for v in (total_mass, *moment)):
                raise ValueError('non-finite mass or first moment')
            if node in records:
                name, origin, axis, capacity = records[node]
                lever = moment
                cross = (lever[1]*gravity[2] - lever[2]*gravity[1],
                         lever[2]*gravity[0] - lever[0]*gravity[2],
                         lever[0]*gravity[1] - lever[1]*gravity[0])
                # Normalize in squared units so a rounded axis length cannot
                # move a load across the four-step tolerance boundary.
                projection = sum(axis[i] * cross[i] for i in range(3))
                load_squared = projection**2 / sum(v**2 for v in axis)
                load = _load_for_rounding(load_squared)
                margin = float(capacity - load)
                demand = float(load)
                if not math.isfinite(demand) or not math.isfinite(margin):
                    raise ValueError(f'{name}: non-finite torque')
                limit = float(capacity)
                # Rounding up already reaches the first float above the rating.
                remaining = 3 if limit > capacity else 4
                for _ in range(remaining):
                    limit = math.nextafter(limit, math.inf)
                underpowered = math.isfinite(limit) and load_squared > Fraction(limit)**2
                if not underpowered and load_squared > capacity**2:
                    margin = 0.0
                results[name] = dict(demand_nm=demand, margin_nm=margin,
                                     underpowered=underpowered)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f'{node}: invalid gravity calculation: {exc}') from None
    return results
