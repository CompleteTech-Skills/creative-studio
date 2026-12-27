"""Bounded seeded adjacency collapse for modular tiles on a Scene3D XZ grid.

``generate_layout`` takes a sequence of tile dictionaries with unique string
``id`` and string ``asset`` references, boolean ``walkable``, and four string
``sockets`` (north=-Z, east=+X, south=+Z, west=-X). ``socket_rules`` is a
sequence of unordered compatible socket-label pairs. Labels in ``door_sockets``
(default: ``('door',)``) denote door openings; connectivity requires both sides
of each traversed edge to be doors and both tiles to be walkable. Non-walkable
cells do not participate in reachability; zero or one walkable cell is connected.
Grid edges have no implicit exterior socket constraint.

Returns row-major tile/asset references and canonical unit Scene3D transforms;
these are placements, not complete scene nodes or verified asset manifests.
All retries share one work budget and a private seeded random generator. Failure
raises LayoutError without returning partial placements. Bounded random retries
are not a proof that no solution exists.
"""
from collections import deque
import random


class LayoutError(RuntimeError):
    """The layout could not be completed within the supplied bounds."""


_DIRECTIONS = ((0, -1, 'north', 'south'), (1, 0, 'east', 'west'),
               (0, 1, 'south', 'north'), (-1, 0, 'west', 'east'))


def generate_layout(tileset, socket_rules, width, depth, seed, ensure_connected=True,
                    retries=16, max_work=2_000_000, door_sockets=('door',)):
    """Generate a layout, or raise ValueError for invalid input and LayoutError on exhaustion.

    The work budget counts compatibility checks, domain scans and propagation,
    and connectivity visits across all retries. Limits are deliberately finite:
    1024 cells, 64 tiles, 4096 socket pairs, 32 attempts and 2 million work units.
    """
    def integer(value, lower, upper):
        return type(value) is int and lower <= value <= upper

    if not (integer(width, 1, 1024) and integer(depth, 1, 1024)
            and width * depth <= 1024 and integer(retries, 1, 32)
            and integer(max_work, 1, 2_000_000) and type(seed) is int
            and type(ensure_connected) is bool):
        raise ValueError('Invalid grid, seed, retry or work bound')
    if not isinstance(tileset, (list, tuple)) or not 1 <= len(tileset) <= 64:
        raise ValueError('tileset must contain 1 to 64 tiles')
    if not isinstance(socket_rules, (list, tuple)) or len(socket_rules) > 4096:
        raise ValueError('socket_rules must be a bounded sequence of pairs')
    if not isinstance(door_sockets, (list, tuple, set, frozenset)) or len(door_sockets) > 256:
        raise ValueError('door_sockets must be a bounded collection of labels')

    def label(value):
        return isinstance(value, str) and 0 < len(value) <= 256

    if not all(label(s) for s in door_sockets):
        raise ValueError('Invalid door socket label')
    doors = set(door_sockets)
    ids = set()
    for tile in tileset:
        if (not isinstance(tile, dict) or not label(tile.get('id')) or
                tile['id'] in ids or not label(tile.get('asset')) or
                type(tile.get('walkable')) is not bool or
                not isinstance(tile.get('sockets'), dict) or
                set(tile['sockets']) != {'north', 'east', 'south', 'west'} or
                not all(label(s) for s in tile['sockets'].values())):
            raise ValueError('Invalid tile definition')
        ids.add(tile['id'])
    allowed = set()
    for pair in socket_rules:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(label(s) for s in pair):
            raise ValueError('Invalid socket rule')
        allowed.add(tuple(pair))
        allowed.add((pair[1], pair[0]))

    work = 0

    def spend(amount=1):
        nonlocal work
        work += amount
        if work > max_work:
            raise LayoutError('Layout work budget exhausted')

    count = len(tileset)
    # Bit masks let propagation intersect each neighbor domain without a quadratic
    # scan every time a domain shrinks. Compatibility itself is budgeted too.
    compatible = []
    for _, _, side, opposite in _DIRECTIONS:
        masks = []
        for tile in tileset:
            mask = 0
            for j, other in enumerate(tileset):
                spend()
                if (tile['sockets'][side], other['sockets'][opposite]) in allowed:
                    mask |= 1 << j
            masks.append(mask)
        compatible.append(masks)

    neighbors = []
    for z in range(depth):
        for x in range(width):
            neighbors.append([(d, (z + dz) * width + x + dx)
                              for d, (dx, dz, _, _) in enumerate(_DIRECTIONS)
                              if 0 <= x + dx < width and 0 <= z + dz < depth])
    rng = random.Random(seed)
    full = (1 << count) - 1

    def connected(domains):
        walkable = {i for i, mask in enumerate(domains)
                    if tileset[mask.bit_length() - 1]['walkable']}
        if not walkable:
            return True
        start = min(walkable)
        seen = {start}
        queue = deque([start])
        while queue:
            i = queue.popleft()
            current = tileset[domains[i].bit_length() - 1]
            for d, j in neighbors[i]:
                spend()
                if j not in walkable or j in seen:
                    continue
                _, _, side, opposite = _DIRECTIONS[d]
                other = tileset[domains[j].bit_length() - 1]
                if current['sockets'][side] in doors and other['sockets'][opposite] in doors:
                    seen.add(j)
                    queue.append(j)
        return len(seen) == len(walkable)

    for _ in range(retries):
        domains = [full] * (width * depth)
        queue = deque(range(len(domains)))
        while True:
            failed = False
            while queue and not failed:
                i = queue.popleft()
                for d, j in neighbors[i]:
                    possible = 0
                    remaining = domains[i]
                    while remaining:
                        spend()
                        bit = remaining & -remaining
                        possible |= compatible[d][bit.bit_length() - 1]
                        remaining ^= bit
                    updated = domains[j] & possible
                    if not updated:
                        failed = True
                        break
                    if updated != domains[j]:
                        domains[j] = updated
                        queue.append(j)
            if failed:
                break
            minimum = count + 1
            choices = []
            for i, mask in enumerate(domains):
                spend()
                size = mask.bit_count()
                if 1 < size < minimum:
                    minimum, choices = size, [i]
                elif size > 1 and size == minimum:
                    choices.append(i)
            if not choices:
                if ensure_connected and not connected(domains):
                    break
                return [dict(tile_id=tileset[mask.bit_length() - 1]['id'],
                             asset=tileset[mask.bit_length() - 1]['asset'],
                             transform=dict(translation=[i % width, 0, i // width],
                                            rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
                        for i, mask in enumerate(domains)]
            i = rng.choice(choices)
            options = [j for j in range(count) if domains[i] & (1 << j)]
            domains[i] = 1 << rng.choice(options)
            queue.append(i)
    raise LayoutError('No layout found within retry limit')
