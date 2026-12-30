"""Plan bounded one-way physics bake dependencies without running a solver.

The planner binds each producer to a validated PhysicsWorld digest, checks a
consumer's requested time interval against that world's exact clocks, and
returns deterministic topological batches. Cache verification, execution and
render handoff remain separate operations.
"""
from __future__ import annotations

from fractions import Fraction
import re
from typing import Any, Mapping

from physics_contracts import PhysicsError, document_hash, validate_contract
from physics_timing import bracket, clock, ratio

_DIGEST = re.compile(r'^[0-9a-f]{64}$')


def _fail(code: str, message: str, path: str = '') -> None:
    raise PhysicsError(code, message, path)


def _fraction(value: Any, path: str) -> Fraction:
    """Read an integer or rational time without converting through floats."""
    if type(value) is int:
        return Fraction(value, 1)
    if isinstance(value, dict) and set(value) == {'numerator', 'denominator'}:
        numerator, denominator = value['numerator'], value['denominator']
        if type(numerator) is int and type(denominator) is int and denominator > 0:
            return Fraction(numerator, denominator)
    _fail('PHYSICS_COUPLING_TIME', 'Sample range times must be integers or rational records.', path)


def _rational(value: Fraction) -> dict[str, int]:
    return {'numerator': value.numerator, 'denominator': value.denominator}


def _range(value: Any, path: str) -> tuple[Fraction, Fraction]:
    if not isinstance(value, dict) or set(value) != {'start', 'end'}:
        _fail('PHYSICS_COUPLING_RANGE', 'Sample range must contain start and end.', path)
    start = _fraction(value['start'], path + '/start')
    end = _fraction(value['end'], path + '/end')
    if end <= start:
        _fail('PHYSICS_COUPLING_RANGE', 'Sample range must be nonempty and half-open.', path)
    return start, end


def _world_record(producer: str, record: Any) -> tuple[dict, str]:
    if not isinstance(record, Mapping) or not {'world', 'world_digest'} <= set(record):
        _fail('PHYSICS_COUPLING_WORLD', 'Each producer record must contain world and world_digest.', '/worlds/' + str(producer))
    world, digest = record['world'], record['world_digest']
    validate_contract(world, 'PhysicsWorld')
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest) or document_hash(world) != digest:
        _fail('PHYSICS_COUPLING_DIGEST', 'Producer world digest does not match its validated world.', '/worlds/' + str(producer) + '/world_digest')
    return world, digest


def _coverage(world: dict, start: Fraction, end: Fraction, path: str) -> dict:
    fps = ratio(world['fps'])
    step = ratio(world['solver']['fixed_step']) / world['solver']['substeps']
    frame_start, frame_end = world['frame_range']['start'], world['frame_range']['end']
    available_start = Fraction(frame_start, 1) / fps
    available_end = Fraction(frame_end, 1) / fps
    if start < available_start or end > available_end:
        _fail('PHYSICS_COUPLING_RANGE', 'Requested samples exceed the producer world output range.', path)

    # A fractional endpoint needs the next completed solver state as an
    # interpolation bracket. Check both boundaries through the shared timing
    # functions before admitting this dependency into the plan.
    start_lower, start_upper, start_alpha = bracket(start, step)
    end_lower, end_upper, end_alpha = bracket(end, step)
    timing = clock(world)
    solver_steps = timing['solver_steps']
    missing = []
    if start_upper > solver_steps:
        missing.append('start')
    if end_upper > solver_steps:
        missing.append('end')
    if missing:
        _fail('PHYSICS_COUPLING_BRACKET', 'Producer world is missing a solver bracket for the ' + ' and '.join(missing) + ' sample-range endpoint.', path)
    sample_brackets = []
    sample_time = start
    while sample_time < end:
        lower, upper, alpha = bracket(sample_time, step)
        if upper > solver_steps:
            _fail('PHYSICS_COUPLING_BRACKET', 'Producer world is missing a solver bracket for a required sample.', path)
        sample_brackets.append({'time': _rational(sample_time), 'lower': lower,
                                'upper': upper, 'alpha': _rational(alpha)})
        sample_time += 1 / fps
    return {
        'sample_range': {'start': _rational(start), 'end': _rational(end)},
        'endpoint_brackets': {
            'start': {'lower': start_lower, 'upper': start_upper, 'alpha': _rational(start_alpha)},
            'end': {'lower': end_lower, 'upper': end_upper, 'alpha': _rational(end_alpha)},
        },
        'sample_brackets': sample_brackets,
        'effective_solver_step': timing['effective_solver_step'],
        'output_rate': timing['output_rate'],
    }


def plan_dependencies(
    worlds: Mapping[str, Mapping[str, Any]],
    links: list[Mapping[str, Any]],
    changed_producers: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Return deterministic one-way bake batches and downstream invalidation.

    ``worlds`` maps producer IDs to ``{world, world_digest}``. Each link names
    ``producer``, ``consumer``, ``source_component``, ``destination``,
    ``expected_world_digest`` and a rational-second ``sample_range``. Mode can
    be omitted or equal ``one-way-bake``; other modes are unsupported.
    """
    if not isinstance(worlds, Mapping) or not worlds:
        _fail('PHYSICS_COUPLING_WORLD', 'At least one producer world is required.', '/worlds')
    if not isinstance(links, list):
        _fail('PHYSICS_COUPLING_LINK', 'Links must be a list.', '/links')

    checked: dict[str, tuple[dict, str]] = {}
    for producer in sorted(worlds):
        if not isinstance(producer, str) or not producer:
            _fail('PHYSICS_COUPLING_WORLD', 'Producer IDs must be nonempty strings.', '/worlds')
        world, digest = _world_record(producer, worlds[producer])
        checked[producer] = (world, digest)

    adjacency: dict[str, set[str]] = {producer: set() for producer in checked}
    indegree = {producer: 0 for producer in checked}
    normalized_links = []
    seen_links = set()
    destination_authority: dict[tuple[str, str], str] = {}
    for index, link in enumerate(links):
        path = '/links/' + str(index)
        if not isinstance(link, Mapping):
            _fail('PHYSICS_COUPLING_LINK', 'Each link must be an object.', path)
        required = {'producer', 'consumer', 'source_component', 'destination', 'expected_world_digest', 'sample_range'}
        if not required <= set(link):
            _fail('PHYSICS_COUPLING_LINK', 'Link is missing a required field.', path)
        if link.get('mode', 'one-way-bake') != 'one-way-bake':
            _fail('PHYSICS_COUPLING_FEEDBACK', 'Only one-way bake dependencies are supported.', path + '/mode')
        producer, consumer = link['producer'], link['consumer']
        if producer not in checked or consumer not in checked:
            _fail('PHYSICS_COUPLING_WORLD', 'Link producer and consumer must name known worlds.', path)
        if producer == consumer:
            _fail('PHYSICS_COUPLING_CYCLE', 'A world cannot consume its own bake.', path)
        world, digest = checked[producer]
        component = link['source_component']
        producer_components = {item['id'] for item in world['components']} | {item['id'] for item in world['bodies']}
        if not isinstance(component, str) or component not in producer_components:
            _fail('PHYSICS_COUPLING_COMPONENT', 'Source component is missing from its producer world.', path + '/source_component')
        destination = link['destination']
        if not isinstance(destination, str) or not destination:
            _fail('PHYSICS_COUPLING_DESTINATION', 'Destination must be a nonempty component ID.', path + '/destination')
        consumer_world = checked[consumer][0]
        if destination not in ({item['id'] for item in consumer_world['components']} | {item['id'] for item in consumer_world['bodies']}):
            _fail('PHYSICS_COUPLING_DESTINATION', 'Destination component is missing from its consumer world.', path + '/destination')
        destination_key = (consumer, destination)
        prior_authority = destination_authority.get(destination_key)
        if prior_authority is not None and prior_authority != producer:
            _fail('PHYSICS_COUPLING_AUTHORITY', 'A destination cannot have multiple producer authorities.', path + '/destination')
        destination_authority[destination_key] = producer
        if link['expected_world_digest'] != digest:
            _fail('PHYSICS_COUPLING_DIGEST', 'Link expected digest is stale for its producer.', path + '/expected_world_digest')
        start, end = _range(link['sample_range'], path + '/sample_range')
        coverage = _coverage(world, start, end, path + '/sample_range')
        signature = (producer, consumer, component, destination, start, end)
        if signature in seen_links:
            _fail('PHYSICS_COUPLING_DUPLICATE', 'Duplicate producer-to-consumer authority link.', path)
        seen_links.add(signature)
        if consumer not in adjacency[producer]:
            adjacency[producer].add(consumer)
            indegree[consumer] += 1
        normalized_links.append({
            'producer': producer,
            'consumer': consumer,
            'source_component': component,
            'destination': destination,
            'expected_world_digest': digest,
            'coverage': coverage,
        })

    # Kahn layers are execution batches. A consumer starts after all producers.
    batches = []
    remaining = set(checked)
    while remaining:
        ready = sorted(node for node in remaining if indegree[node] == 0)
        if not ready:
            _fail('PHYSICS_COUPLING_CYCLE', 'One-way bake dependency graph contains a cycle.', '/links')
        batches.append(ready)
        for producer in ready:
            remaining.remove(producer)
            for consumer in adjacency[producer]:
                indegree[consumer] -= 1

    changed = set(changed_producers)
    if changed - set(checked):
        _fail('PHYSICS_COUPLING_WORLD', 'Changed producer is not in the plan.', '/changed_producers')
    recompute = set()
    for producer in changed:
        recompute.add(producer)
        pending = list(adjacency[producer])
        while pending:
            consumer = pending.pop()
            if consumer not in recompute:
                recompute.add(consumer)
                pending.extend(adjacency[consumer])

    def link_key(item: dict) -> tuple:
        span = item['coverage']['sample_range']
        return (item['producer'], item['consumer'], item['source_component'], item['destination'],
                Fraction(span['start']['numerator'], span['start']['denominator']),
                Fraction(span['end']['numerator'], span['end']['denominator']))

    return {
        'batches': batches,
        'links': sorted(normalized_links, key=link_key),
        'recompute': sorted(recompute),
        'plan_only': True,
    }
