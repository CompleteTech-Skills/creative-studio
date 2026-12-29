"""Plan sequential, straight-line extraction using supplied axis-aligned boxes.

Part bounds are in a common assembled coordinate system; extraction is a full
translation vector in the same units. `after` lists IDs that must move first.
Integer vector components must be exactly representable as floats, and each
dependency list may contain at most as many entries as there are parts.
Categories have strict global priority: fastener, cover, then bearing/shaft/
internal. Every part, including one already moved, remains a stationary obstacle
at its current bounds while another moves. Face/edge contact is permitted;
positive-volume overlap at any time is rejected, including at the initial pose.

Boxes conservatively enclose parts, so hollow or irregular geometry may report
false collisions. This deterministic greedy planner does not search alternative
sequences after committing a stage, and therefore a blocked result is not proof
that no other valid sequence exists. It does not solve mates, certify meshes,
plan simultaneous motion or create animation/export data.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
import math


@dataclass(frozen=True)
class Part:
    id: str
    category: str
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    extraction: tuple[float, float, float]
    after: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stage:
    part: str
    start_offset: tuple[float, float, float]
    end_offset: tuple[float, float, float]


@dataclass(frozen=True)
class Diagnostic:
    kind: str
    pair: tuple[str, str] = ()
    cycle: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    stages: tuple[Stage, ...]
    diagnostic: Diagnostic | None
    pair_checks: int


_PRIORITY = {'fastener': 0, 'cover': 1, 'bearing': 2, 'shaft': 2, 'internal': 2}
_MAX_PARTS = 256
_MAX_PAIR_CHECKS = 100000


def _vector(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f'{name} must contain three finite numbers')
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f'{name} must contain three finite numbers')
        original = item
        try:
            item = float(item)
        except OverflowError:
            raise ValueError(f'{name} must contain three finite numbers') from None
        if not math.isfinite(item):
            raise ValueError(f'{name} must contain three finite numbers')
        if isinstance(original, int) and item != original:
            raise ValueError(f'{name} integers must be exactly representable as floats')
        result.append(item)
    return tuple(result)


def _swept_overlap(lo, hi, delta, other_lo, other_hi):
    # The intersection of open time intervals is nonempty exactly when the
    # box interiors overlap at some t in [0, 1]. A single instant of contact
    # is excluded; initial positive overlap is included.
    enter, leave = 0.0, 1.0
    for a, b, v, c, d in zip(lo, hi, delta, other_lo, other_hi):
        if v == 0:
            if b <= c or d <= a:
                return False
            continue
        # Exact rational comparisons avoid overflow and rounded-away narrow
        # overlap intervals for the finite floating-point input values.
        v = Fraction(v)
        t1 = (Fraction(c) - Fraction(b)) / v
        t2 = (Fraction(d) - Fraction(a)) / v
        enter = max(enter, min(t1, t2))
        leave = min(leave, max(t1, t2))
        if enter >= leave:
            return False
    return enter < leave


def plan_disassembly(parts, *, max_pair_checks=_MAX_PAIR_CHECKS):
    """Return stages and an optional cycle, blocking pair or budget diagnostic.

    `max_pair_checks` counts actual swept-box tests across all candidate moves;
    the hard maximum and part limit bound work even for untrusted inputs.
    A blocked pair is (moving ID, stationary ID); a cycle repeats its first ID.
    Partial stages are retained on blockage or budget exhaustion.
    """
    if (isinstance(max_pair_checks, bool) or not isinstance(max_pair_checks, int)
            or not 0 <= max_pair_checks <= _MAX_PAIR_CHECKS):
        raise ValueError('invalid pair-check budget')
    parts = list(islice(parts, _MAX_PARTS + 1))
    if len(parts) > _MAX_PARTS:
        raise ValueError('too many parts')
    by_id = {}
    for p in parts:
        if not isinstance(p, Part) or not isinstance(p.id, str) or not p.id or p.id in by_id:
            raise ValueError('parts require unique nonempty IDs')
        if p.category not in _PRIORITY:
            raise ValueError('unknown category')
        lo, hi, move = (_vector(p.minimum, 'minimum'), _vector(p.maximum, 'maximum'),
                        _vector(p.extraction, 'extraction'))
        if any(a >= b for a, b in zip(lo, hi)) or not any(move):
            raise ValueError('bounds must have positive volume and extraction must be nonzero')
        if not all(math.isfinite(x + v) for x, v in zip(lo + hi, move + move)):
            raise ValueError('translated bounds must be finite')
        if any(a + v >= b + v for a, b, v in zip(lo, hi, move)):
            raise ValueError('translated bounds lose positive volume')
        if not isinstance(p.after, (tuple, list)):
            raise ValueError('after must contain part IDs')
        if len(p.after) > len(parts):
            raise ValueError('too many dependencies')
        if any(not isinstance(x, str) for x in p.after):
            raise ValueError('after must contain part IDs')
        by_id[p.id] = (p, lo, hi, move)
    ids = sorted(by_id)
    dependencies = {}
    for name in ids:
        p = by_id[name][0]
        if any(dep not in by_id for dep in p.after):
            raise ValueError('unknown dependency')
        dependencies[name] = set(p.after) | {other for other in ids
            if _PRIORITY[by_id[other][0].category] < _PRIORITY[p.category]}

    # Deterministic DFS reports a concrete cycle, including priority edges.
    state, path = {}, []
    def visit(name):
        state[name] = 1
        path.append(name)
        for dep in sorted(dependencies[name]):
            if state.get(dep) == 1:
                return tuple(path[path.index(dep):] + [dep])
            if not state.get(dep):
                cycle = visit(dep)
                if cycle:
                    return cycle
        path.pop()
        state[name] = 2
        return ()
    for name in ids:
        if not state.get(name):
            cycle = visit(name)
            if cycle:
                return Plan((), Diagnostic('cycle', cycle=cycle), 0)

    bounds = {name: (by_id[name][1], by_id[name][2]) for name in ids}
    pending, stages, checks = set(ids), [], 0
    while pending:
        first_block = None
        for name in sorted(pending):
            if dependencies[name] & pending:
                continue
            lo, hi = bounds[name]
            move = by_id[name][3]
            blocked = None
            for other in ids:
                if other == name:
                    continue
                if checks == max_pair_checks:
                    return Plan(tuple(stages), Diagnostic('budget'), checks)
                checks += 1
                if _swept_overlap(lo, hi, move, *bounds[other]):
                    blocked = (name, other)
                    break
            if blocked:
                if first_block is None:
                    first_block = blocked
                continue
            stages.append(Stage(name, (0, 0, 0), move))
            bounds[name] = (tuple(Fraction(a) + Fraction(v) for a, v in zip(lo, move)),
                            tuple(Fraction(b) + Fraction(v) for b, v in zip(hi, move)))
            pending.remove(name)
            break
        else:
            return Plan(tuple(stages), Diagnostic('blocked', pair=first_block), checks)
    return Plan(tuple(stages), None, checks)
