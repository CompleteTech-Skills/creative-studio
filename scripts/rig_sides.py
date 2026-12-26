"""Whose left is meant, and how a file says so.

``.left`` and ``Left`` name the character's own left: +X on a character that
faces +Z with +Y up, as in glTF, VRM, ARKit, Mixamo and Blender's ``.L``.
Skeletons, templates and exported joints made under this rule carry
``side_convention: "character"``. Files without that record were made with the
first templates, which used the viewer's left (-X), and keep that meaning.
"""
from __future__ import annotations

import re
import numpy as np
from rig_errors import require

CHARACTER, VIEWER = 'character', 'viewer'
CONVENTIONS = (CHARACTER, VIEWER)
# Whole words that only look like a side. browRight and eyeLookUpRight are sides.
_WORDS = re.compile(r'(?<![A-Za-z])(?:bright|fright|wright|upright|outright|cleft)$', re.IGNORECASE)
# A lone letter needs a neighbour: blink_L is a side, the viseme L is not.
_TOKEN = re.compile(r'(?<![A-Za-z0-9])(?:left|right|(?<=[^A-Za-z0-9])[lr]|[lr](?=[^A-Za-z0-9]))(?![A-Za-z0-9])', re.IGNORECASE)
_ENDING = re.compile(r'(?:left|right)$', re.IGNORECASE)
_SWAP = {'left': 'right', 'right': 'left', 'l': 'r', 'r': 'l'}


def role_side(role) -> str | None:
    """The side in a joint role such as ``hand.left`` or ``leg.front.right``."""
    ending = role.rpartition('.')[2] if isinstance(role, str) and '.' in role else None
    return ending if ending in ('left', 'right') else None


def swap_role(role: str) -> str:
    side = role_side(role)
    return role if side is None else role[:-len(side)]+_SWAP[side]


def _name_match(name: str):
    matches = list(_TOKEN.finditer(name))
    if matches:return matches[-1]
    return None if _WORDS.search(name) else _ENDING.search(name)


def name_side(name: str) -> str | None:
    """The side in a mesh or morph name: ``eyeBlinkLeft``, ``blink_L``, ``eye-white-left``."""
    match = _name_match(name)
    return None if match is None else 'left' if match.group().lower() in ('left', 'l') else 'right'


def swap_name(name: str) -> str:
    match = _name_match(name)
    if match is None:return name
    found = match.group();value = _SWAP[found.lower()]
    value = value.upper() if found.isupper() else value.capitalize() if found[0].isupper() else value
    return name[:match.start()]+value+name[match.end():]


def side_convention(value: dict) -> str:
    """The recorded meaning; no record means the viewer's left of the first templates."""
    return value.get('side_convention', VIEWER)


def named_convention(skeleton: dict) -> str | None:
    """The convention of a skeleton that names sides at all, else None."""
    return side_convention(skeleton) if any(role_side(b['role']) for b in skeleton['bones']) else None


def left_sign(skeleton: dict) -> int:
    """+1 where ``.left`` means +X on a character that faces +Z, -1 for older files."""
    return 1 if side_convention(skeleton) == CHARACTER else -1


def first_version(convention: str) -> str:
    """Poses, clips and retarget profiles bind the skeleton version, so the two meanings never share one."""
    return '2.0.0' if convention == CHARACTER else '1.0.0'


def imported_sides(joints: list[dict]) -> str | None:
    """The record that exported joints carry beside their role, or None in older files."""
    extras = [joint.get('extras', {}).get('hatchBone', {}) for joint in joints]
    values = [joint.get('side_convention') for joint in extras if role_side(joint.get('role'))]
    require(all(value is None or value in CONVENTIONS for value in values)
            and all(value == values[0] for value in values), 'RIG_SIDES',
            'Joints of one character must agree on whose left their roles mean.')
    return values[0] if values else None


def new_sides_version(skeleton: dict, previous: dict | None) -> None:
    """Start a new major version where left changed its meaning, so older clips and poses stay refused."""
    if previous is not None and side_convention(previous) != side_convention(skeleton):
        skeleton['version'] = f"{int(previous['version'].split('.')[0])+1}.0.0"


def carry_sides(rebuilt: dict, current: dict, original: dict | None) -> None:
    """Keep the record of a corrected skeleton; the first side names on a rig are the character's own."""
    recorded = current.get('side_convention')
    if recorded is None and named_convention(current) is None and named_convention(rebuilt) is not None:
        recorded = CHARACTER
    if recorded is not None:rebuilt['side_convention'] = recorded
    new_sides_version(rebuilt, original)
    require(recorded != CHARACTER or recorded_sides_hold(rebuilt, strict=False), 'RIG_SIDES',
            'A joint named left must stand on the character\'s own left, +X when it faces +Z.')


def _base_pairs(skeleton: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Left/right joints that hang on the middle of the body; limbs can cross, these do not."""
    bones = {b['id']: b for b in skeleton['bones']};roles = {b['role']: b for b in skeleton['bones']}
    result = []
    for role, bone in roles.items():
        if role_side(role) != 'left' or swap_role(role) not in roles:continue
        pair = (bone, roles[swap_role(role)])
        if any(b['parent'] is not None and role_side(bones[b['parent']]['role']) for b in pair):continue
        result.append(tuple((np.asarray(b['head'], dtype=float)+b['tail'])/2 for b in pair))
    return result


def recorded_sides_hold(skeleton: dict, *, strict=True) -> bool:
    """Whether the joints stand where the recorded (or older) meaning puts them.

    ``strict`` also wants a pair that stands apart along X, so that the
    positions support the meaning instead of only not contradicting it.
    """
    offsets = [float(left[0]-right[0])*left_sign(skeleton) for left, right in _base_pairs(skeleton)]
    return min(offsets, default=0.) >= -1e-9 and (not strict or max(offsets, default=0.) > 1e-9)


def swap_facial_sides(facial: dict, previous: dict | None, skeleton: dict) -> None:
    """Keep eyelid and expression bindings on the same side when a new fit swaps the names."""
    if previous is None or named_convention(previous) in (None, side_convention(skeleton)):return
    roles = {b['role']: b['id'] for b in skeleton['bones']}
    names = {b['id']: roles.get(swap_role(b['role']), b['id']) for b in previous['bones'] if role_side(b['role'])}
    facial['eyes'] = [names.get(name, name) for name in facial['eyes']]
    for binding in facial.get('eyelids', []):binding['eye'] = names.get(binding['eye'], binding['eye'])
    for expression in facial['expressions'].values():
        expression['bones'] = {names.get(name, name): value for name, value in expression['bones'].items()}


def own_left_axis(skeleton: dict):
    """(middle, unit vector to the character's own left) from the joints, or None."""
    pairs = _base_pairs(skeleton)
    if not pairs:return None
    direction = np.mean([left-right for left, right in pairs], axis=0)*left_sign(skeleton)
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:return None
    return np.mean([(left+right)/2 for left, right in pairs], axis=0), direction/length


def moved_side(mesh, morph: str, axis) -> int:
    """+1 when a shape moves the character's own left, -1 for the right, 0 when neither."""
    middle, left = axis
    delta = np.asarray(mesh.morphs[morph]['POSITION'], dtype=float)
    peak = float(np.abs(delta).max()) if delta.size else 0.
    if peak <= 0:return 0
    amount = np.linalg.norm(delta/peak, axis=1);total = float(amount.sum())
    place = (np.asarray(mesh.positions, dtype=float)-middle) @ left
    balance = float(amount[place > 0].sum()-amount[place < 0].sum())
    if abs(balance) >= .5*total:return 1 if balance > 0 else -1
    # A centered shape such as jawLeft names the direction it moves in.
    drift = float((delta/peak @ left).sum())
    return (1 if drift > 0 else -1) if abs(drift) >= .5*total else 0


def side_report(rig) -> dict:
    """Compare side-named shapes with the side that the joints call left."""
    result = dict(convention=named_convention(rig.skeleton), agree=[], opposite=[], undecided=[])
    axis = own_left_axis(rig.skeleton)
    # The joints' own word for each side: older files call the other side left.
    sign = left_sign(rig.skeleton)
    for mesh in rig.geometry.meshes:
        for morph in mesh.morphs:
            side = name_side(morph)
            if side is None:continue
            measured = 0 if axis is None else moved_side(mesh, morph, axis)
            expected = sign if side == 'left' else -sign
            key = 'undecided' if measured == 0 else 'agree' if measured == expected else 'opposite'
            result[key].append(mesh.id+'::'+morph)
    return result


def check_fitted_sides(template: dict, specs: list[dict], placed: set, fitted: dict, stated=frozenset()) -> None:
    """Refuse landmarks or part names that put ``.left`` on the character's right.

    ``specs`` holds the final joints, ``placed`` those set by a landmark or a
    named part and ``fitted`` the middle X of the plain bounds fit. ``stated``
    joints come from a landmark file that says whose left it means. Only a
    template that records the character's own sides is checked, so older
    templates and the files made for them behave as before.
    """
    if template.get('side_convention') != CHARACTER:return
    known = {b['role']: b for b in specs if b['id'] in placed}
    def x(value):return (float(value['head'][0])+float(value['tail'][0]))/2
    middles = [x(b) for role, b in known.items() if role_side(role) is None]
    middles += [(x(b)+x(known[swap_role(role)]))/2 for role, b in known.items()
                if role_side(role) == 'left' and swap_role(role) in known]
    ids = {b['role']: b['id'] for b in specs}
    wrong = []
    for role, bone in known.items():
        side = role_side(role);other = swap_role(role)
        if side is None or other not in ids or bone['id'] in stated:continue
        sign = 1 if side == 'left' else -1
        # Only template pairs that stand apart along X say left or right this way.
        if abs(fitted[bone['id']]-fitted[ids[other]]) <= 1e-9:continue
        middle = (x(known[other]) if other in known else float(np.median(middles)) if middles
                  else (fitted[bone['id']]+fitted[ids[other]])/2)
        if (x(bone)-middle)*sign < 0:wrong.append(bone['id'])
    require(not wrong, 'RIG_SIDES', 'These joints are named for the opposite side: '+', '.join(sorted(wrong)[:8])
            +'. In this template left is the character\'s own left, +X when it faces +Z.', observed=sorted(wrong),
            correction='For a landmark file, add "side_convention": "viewer" if it was made for the first '
                       'templates, or "character" if the names are right as they stand. For named mesh parts, '
                       'rename them, supply landmarks, or fit a template from rig-templates/v1.')


def check_region_side(mesh, allowed: list[str], skeleton: dict, distance) -> None:
    """Refuse a skin region that ties a part to the same limb on the other side."""
    if skeleton.get('side_convention') != CHARACTER:return
    bones = {b['id']: b for b in skeleton['bones']};roles = {b['role']: b for b in skeleton['bones']}
    named = [bones[name] for name in allowed if role_side(bones[name]['role'])]
    if len({role_side(b['role']) for b in named}) != 1:return
    others = [roles[swap_role(b['role'])] for b in named if swap_role(b['role']) in roles]
    if len(others) != len(named):return
    center = np.asarray(mesh.positions, dtype=float).mean(axis=0)[None]
    def nearest(values):
        return float(distance(center, np.array([b['head'] for b in values], dtype=float),
                              np.array([b['tail'] for b in values], dtype=float)).min())
    near, far = nearest(named), nearest(others)
    require(near <= far*(1+1e-6)+1e-9, 'RIG_SIDES',
            'This part lies at the opposite limb: its region names '+', '.join(sorted(b['id'] for b in named)[:8])
            +'. In this rig left is the character\'s own left.', asset=mesh.id,
            correction='Swap left and right in a region file or part name made for the first templates.')
