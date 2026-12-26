"""ARKit 52-blendshape vocabulary and its evidence-only mapping onto a rig.

The vocabulary and name rules need no 3D dependency. ``facs_coverage`` reads an
already authored rig: it reports which channels existing morph targets provide
and never creates or edits geometry, weights or the active manifest.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import re

SIDES = ('Left', 'Right')
# Channels authored once per side of the face.
SIDED = ('browDown', 'browOuterUp', 'cheekSquint', 'eyeBlink', 'eyeLookDown', 'eyeLookIn',
         'eyeLookOut', 'eyeLookUp', 'eyeSquint', 'eyeWide', 'mouthDimple', 'mouthFrown',
         'mouthLowerDown', 'mouthPress', 'mouthSmile', 'mouthStretch', 'mouthUpperUp', 'noseSneer')
# Whole-feature movement toward one side. These mirror each other, but one
# unsided morph can never stand for both.
DIRECTIONAL = ('jaw', 'mouth')
CENTRAL = ('browInnerUp', 'cheekPuff', 'jawForward', 'jawOpen', 'mouthClose', 'mouthFunnel',
           'mouthPucker', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower',
           'mouthShrugUpper', 'tongueOut')
SYMMETRY_PAIRS = tuple(tuple(base+side for side in SIDES) for base in sorted(SIDED+DIRECTIONAL))
CHANNELS = tuple(sorted(CENTRAL+tuple(name for pair in SYMMETRY_PAIRS for name in pair)))
MIRROR = {**{name: name for name in CENTRAL},
          **{a: b for left, right in SYMMETRY_PAIRS for a, b in ((left, right), (right, left))}}
DEFAULT_RANGE = dict(minimum=0., maximum=1., default=0.)

# Short names used by existing rigs. The second group means one side only: an
# unsided ``wink`` or ``mouthCorner`` does not say which side it moves.
ALIASES = {'blink': 'eyeBlink', 'squint': 'eyeSquint', 'smile': 'mouthSmile', 'frown': 'mouthFrown',
           'browLower': 'browDown', 'dimple': 'mouthDimple', 'sneer': 'noseSneer'}
SIDED_ALIASES = {'wink': 'eyeBlink', 'mouthCorner': 'mouthSmile'}
CENTRAL_ALIASES = {'funnel': 'mouthFunnel', 'pucker': 'mouthPucker'}

# Joints that already perform a channel without any morph target. Exact roles
# only: a gripper's jaw.left/jaw.right joints are not a face.
SKELETAL_ROLES = {'jaw': ('jawOpen',),
                  **{'eye.'+side.lower(): tuple('eyeLook'+way+side for way in ('Down', 'In', 'Out', 'Up'))
                     for side in SIDES}}


def _both(base, weight=1.):
    return {base+side: weight for side in SIDES}


# Starting-point mixes for the semantic controls of rig_facial. An empty mix is
# the rest face. They are authoring presets, not measured or approved acting.
EXPRESSION_MIXES = {
    'smile': _both('mouthSmile'),
    'sadness': {'browInnerUp': 1., **_both('browDown', .3), **_both('mouthFrown')},
    'anger': {**_both('browDown'), **_both('eyeSquint', .6), **_both('mouthPress', .6)},
    'surprise': {'browInnerUp': 1., **_both('browOuterUp'), **_both('eyeWide', .8), 'jawOpen': .5},
    'fear': {'browInnerUp': 1., **_both('browOuterUp', .5), **_both('browDown', .4), **_both('eyeWide'),
             **_both('mouthStretch', .7), 'jawOpen': .2},
    'squint': _both('eyeSquint'), 'blink': _both('eyeBlink'),
    'wink-left': {'eyeBlinkLeft': 1.}, 'wink-right': {'eyeBlinkRight': 1.},
    'brow-raise': {'browInnerUp': 1., **_both('browOuterUp')}, 'brow-lower': _both('browDown'),
    'jaw-open': {'jawOpen': 1.}, 'jaw-close': {},
    'mouth-corner-left': {'mouthSmileLeft': 1.}, 'mouth-corner-right': {'mouthSmileRight': 1.}}
VISEME_MIXES = {
    'sil': {},
    'PP': {**_both('mouthPress', .6), 'mouthRollLower': .3, 'mouthRollUpper': .3},
    'FF': {'mouthRollLower': .6, **_both('mouthUpperUp', .3), 'jawOpen': .1},
    'TH': {'tongueOut': .5, 'jawOpen': .2},
    'DD': {'jawOpen': .2, **_both('mouthLowerDown', .2), **_both('mouthUpperUp', .2)},
    'kk': {'jawOpen': .3, **_both('mouthLowerDown', .2)},
    'CH': {'mouthFunnel': .5, 'mouthPucker': .3, 'jawOpen': .1},
    'SS': {**_both('mouthStretch', .3), **_both('mouthLowerDown', .2), 'jawOpen': .05},
    'nn': {'jawOpen': .15, **_both('mouthLowerDown', .15)},
    'RR': {'mouthFunnel': .3, 'mouthPucker': .3, 'jawOpen': .15},
    'aa': {'jawOpen': .7, **_both('mouthLowerDown', .3)},
    'E': {'jawOpen': .3, **_both('mouthStretch', .4), **_both('mouthSmile', .2)},
    'ih': {'jawOpen': .2, **_both('mouthStretch', .2), **_both('mouthSmile', .3)},
    'oh': {'jawOpen': .4, 'mouthFunnel': .6},
    'ou': {'jawOpen': .2, 'mouthPucker': .8, 'mouthFunnel': .3}}
MAX_CONTROL_TARGETS = 128  # The FacialController expression contract.


def _key(name):
    # Model import lowercases morph names, so capital letters cannot mark a word
    # boundary. Anything besides separators stays: "Smile (2)" is no known name.
    return re.sub(r'[\s._-]+', '', name.lower())


@lru_cache(maxsize=1)
def _names():
    """Normalized spelling -> (channels, match); full names win over short ones."""
    table = {}
    def add(name, channels, match):table.setdefault(_key(name), (channels, match))
    def sided(name, base, match):
        for side in SIDES:
            for suffix in (side, side[0]):add(name+suffix, (base+side,), match)
    for base in SIDED+DIRECTIONAL:sided(base, base, 'name')
    for base in CENTRAL:add(base, (base,), 'name')
    for alias, base in {**ALIASES, **SIDED_ALIASES}.items():sided(alias, base, 'alias')
    for alias, base in CENTRAL_ALIASES.items():add(alias, (base,), 'alias')
    for name, base in [*((base, base) for base in SIDED), *ALIASES.items()]:
        add(name, tuple(base+side for side in SIDES), 'both-sides')
    return table


def normalize_channel(name):
    """Return the canonical channel for one morph name, or None if it is not exactly one."""
    channels, _ = _names().get(_key(name), ((), None))
    return channels[0] if len(channels) == 1 else None


def _moves(target):
    return any(values.any() for values in target.values())


def _match(rig, roles, eyelids):
    """Assign each mesh's morphs to channels; at most one morph per mesh and channel."""
    targets = {name: [] for name in CHANNELS};unmapped = []
    order = ('name', 'alias', 'eye-region')
    for mesh in rig.geometry.meshes:
        found = {}
        for morph, deltas in mesh.morphs.items():
            channels, match = _names().get(_key(morph), ((), None))
            # An imported region is unchecked source metadata of any JSON type.
            role = roles.get(mesh.region) if isinstance(mesh.region, str) else None
            if match == 'both-sides' and channels[0].startswith('eye') and role in ('eye.left', 'eye.right'):
                # The mesh's explicit region says which eye this shape closes.
                channels, match = (channels[role == 'eye.right'],), 'eye-region'
            entry = dict(mesh=mesh.id, morph=morph, match=match, moves_geometry=_moves(deltas),
                         eyelid_owner=eyelids.get((mesh.id, morph)))
            if len(channels) == 1:found.setdefault(channels[0], []).append(entry)
            else:unmapped.append(dict(mesh=mesh.id, morph=morph, channels=list(channels),
                                      reason='both-sides' if channels else 'no-channel'))
        for channel, entries in found.items():
            # Driving two spellings of one shape would double its effect.
            entries.sort(key=lambda value: (not value['moves_geometry'], order.index(value['match'])))
            targets[channel].append(entries[0])
            unmapped.extend(dict(mesh=e['mesh'], morph=e['morph'], channels=[channel], reason='duplicate')
                            for e in entries[1:])
    return targets, unmapped


def _target_resolver(rig):
    """Resolve expression morph keys as rig_facial.apply_expressions does."""
    holders = {}
    for mesh in rig.geometry.meshes:
        for morph in mesh.morphs:holders.setdefault(morph, set()).add(mesh.id)

    def resolve(expression):
        result = set()
        for key in expression['morphs']:
            mesh_id, morph = key.split('::', 1) if '::' in key else (None, key)
            meshes = holders.get(morph, set())
            result.update((name, morph) for name in (meshes if mesh_id is None else meshes & {mesh_id}))
        return result
    return resolve


def facs_coverage(rig):
    """Report ARKit coverage and ready-to-review controls for existing geometry only.

    A returned control is an ordinary ``FacialController`` expression. It takes
    effect only after an explicit ``expression`` correction installs it, and is
    then evaluated by ``rig_facial.apply_expressions`` like any other.
    """
    from rig_facial import VISEMES, expression_catalog, validate_eyelid_bindings
    skeleton = rig.manifest.get('skeleton')
    bones = skeleton['bones'] if skeleton else []
    eyelids = {(b['mesh'], b['morph']): b['eye'] for b in validate_eyelid_bindings(rig)}
    targets, unmapped = _match(rig, {bone['id']: bone['role'] for bone in bones}, eyelids)

    resolve = _target_resolver(rig)
    joints = {name: [] for name in CHANNELS}
    for bone in bones:
        # rig_facial aims configured eye joints only.
        if bone['role'] == 'jaw' or bone['id'] in rig.manifest['facial']['eyes']:
            for channel in SKELETAL_ROLES.get(bone['role'], ()):joints[channel].append(bone['id'])

    authored = rig.manifest['facial']['expressions']
    owned = {name: resolve(value) for name, value in authored.items()}
    conflicts = {name: set(value['incompatible']) | {other for other, data in authored.items()
                 if name in data['incompatible']} for name, value in authored.items()}

    def control(name, expression):
        # A new name for an authored shape must not evade that shape's conflicts.
        shared = resolve(expression)
        inherited = {other for key in owned if not owned[key].isdisjoint(shared) for other in conflicts[key]}
        return {**expression, 'incompatible': sorted(inherited-{name})}

    def mixed(name, mix):
        wanted = {(t['mesh'], t['morph']): weight for channel, weight in mix.items()
                  for t in targets[channel] if t['moves_geometry']}
        expression = dict(schema_version=1, bones={}, incompatible=[],
                          morphs={mesh+'::'+morph: weight for (mesh, morph), weight in wanted.items()})
        # Offer no control the expression contract cannot hold, or whose keys
        # would not address exactly these shapes (a mesh ID may contain "::").
        if len(wanted) > MAX_CONTROL_TARGETS or resolve(expression) != set(wanted):return None
        return control(name, expression)

    status = {name: 'missing' if not values else 'mapped' if any(t['moves_geometry'] for t in values) else 'empty'
              for name, values in targets.items()}
    channels = {name: dict(status=status[name], **DEFAULT_RANGE, mirror=MIRROR[name], targets=targets[name],
                           bones=joints[name], control=mixed(name, {name: 1.}) if status[name] == 'mapped' else None)
                for name in CHANNELS}

    catalog = expression_catalog(rig)
    def semantic(name, mix):
        missing = [channel for channel in mix if status[channel] != 'mapped']
        value = None
        if name in authored:state, value = 'authored', deepcopy(authored[name])
        elif name in catalog['controls']:state, value = 'direct', control(name, catalog['controls'][name])
        elif not mix:state, value = 'rest', mixed(name, mix)
        elif not missing:state, value = 'composed', mixed(name, mix)
        else:state = 'partial' if len(missing) < len(mix) else 'unavailable'
        return dict(status=state, channels=dict(mix), missing=missing, control=value)

    used = {name: resolve(value) for name, value in catalog['controls'].items()}
    for item in unmapped:
        item['controls'] = sorted(name for name, value in used.items() if (item['mesh'], item['morph']) in value)
    listed = lambda state: [name for name in CHANNELS if status[name] == state]
    return dict(schema_version=1, vocabulary='arkit-52', channels=channels,
                mapped=listed('mapped'), empty=listed('empty'), missing=listed('missing'),
                skeletal=[name for name in CHANNELS if joints[name]], unmapped_morphs=unmapped,
                expressions={name: semantic(name, mix) for name, mix in EXPRESSION_MIXES.items()},
                visemes={'viseme-'+name: semantic('viseme-'+name, VISEME_MIXES[name]) for name in VISEMES},
                automatic_geometry_generation=False)
