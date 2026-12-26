"""Turn a reviewed 2D character decomposition into a rigged stack of flat 3D cards.

Each component becomes one textured rectangle that faces +Z and one bone at its 2D
pivot. Only observed pixels are used; nothing here guesses depth or hidden surfaces.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
from pathlib import Path
import shutil
import tempfile

from rig_errors import RigError, require

# No component ID can contain a dot, so these names never collide with one.
ROOT_BONE = 'cards.root'
CARD_SUFFIX = '.card'
# The z_index that decomposition gives to pixels nobody has assigned to a part.
LEFTOVER_Z_INDEX = -100000
SPACING_RANGE = (1e-6, 10.)
SCALE_RANGE = (1e-3, 1000.)
QUAD = [[0, 1, 2], [0, 2, 3]]


def _need(condition, code, message, **details):
    require(condition, 'BRIDGE_' + code, message, stage='bridge', **details)


def _error(code, message, **details):
    return RigError('BRIDGE_' + code, message, stage='bridge', **details)


def _number(value, limits, option):
    _need(isinstance(value, (int, float)) and not isinstance(value, bool) and limits[0] <= value <= limits[1],
          'OPTION', option + ' is outside its supported range in meters.', expected=list(limits))
    return float(value)


def _paths(source, destination):
    try:
        for path in (source, destination):
            os.fspath(path).encode('utf-8')
        target = Path(destination).absolute()
        exists = os.path.lexists(target)
        source, target = Path(source).resolve(), target.resolve()
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        # Keep the reason out of the report, because it can quote a local path.
        raise _error('PATH', 'A source or destination path cannot be used.',
                     correction='Use existing, valid UTF-8 paths without link loops.') from exc
    _need(not exists, 'DESTINATION', 'The destination already exists; choose a new directory.')
    _need(not target.is_relative_to(source) and not source.is_relative_to(target), 'DESTINATION',
          'The destination must be outside the decomposition.')
    return source, target


def _load(root, allow_unreviewed):
    """Return the manifest and its hash after every source file, hash and pixel check passed."""
    try:
        from asset_contracts import sha
        from character_decomposition import load_decomposition
        digest = sha(root / 'decomposition.json')
        manifest = load_decomposition(root)
        unchanged = sha(root / 'decomposition.json') == digest
    except Exception as exc:  # noqa: BLE001 - damaged runs raise many types, and some quote local paths
        raise _error('DECOMPOSITION', 'The source is not a valid, current character decomposition.',
                     correction='Run hatch.py decompose-validate on it for the exact reason.') from exc
    _need(unchanged, 'DECOMPOSITION', 'The decomposition changed while it was read; retry.', retryable=True)
    status = manifest['review']['status']
    _need(status != 'rejected', 'REJECTED', 'A component of this decomposition was rejected in review.',
          correction='Correct the rejected component and review it again.')
    _need(status == 'approved' or allow_unreviewed, 'UNREVIEWED', 'This decomposition has no complete approval.',
          observed=status, correction='Approve every component, or pass --allow-unreviewed for a draft.')
    return manifest, digest


def layer_depths(components, spacing):
    """Return {component ID: Z in meters}, with later-drawn components nearer the viewer.

    A layer sits at z_index * spacing. Components that share a z_index are drawn in ID
    order, so the later ones move forward by a fraction of one layer. Unassigned leftover
    pixels go one layer behind the character instead of 100000 layers away.
    """
    leftover = {c['id'] for c in components if c['category'] == 'unassigned' and c['z_index'] == LEFTOVER_Z_INDEX}
    behind = min((c['z_index'] for c in components if c['id'] not in leftover), default=1) - 1
    layers = {}
    for component in components:
        layers.setdefault(behind if component['id'] in leftover else component['z_index'], []).append(component['id'])
    return {name: (index + order / len(names)) * spacing
            for index, names in sorted(layers.items()) for order, name in enumerate(sorted(names))}


def _nearest(known, axis, far):
    """Return the position of the nearest known cell along one axis, and its distance (>= far if none)."""
    import numpy as np
    index = np.arange(known.shape[axis]).reshape((-1, 1) if axis == 0 else (1, -1))
    before = np.maximum.accumulate(np.where(known, index, -far), axis=axis)
    after = np.flip(np.minimum.accumulate(np.flip(np.where(known, index, 2 * far), axis), axis=axis), axis)
    use_before = index - before <= after - index
    return np.where(use_before, before, after), np.where(use_before, index - before, after - index)


def fill_hidden_colors(pixels):
    """Copy the nearest visible color under fully transparent pixels; alpha stays as it is.

    Decomposition stores those pixels as black, and texture filtering would mix that
    black into the edge of every card.
    """
    import numpy as np
    result, known = pixels.copy(), pixels[..., 3] > 0
    rows, columns = np.indices(known.shape)
    far = max(known.shape)
    while not known.all():
        (row, down), (column, across) = _nearest(known, 0, far), _nearest(known, 1, far)
        reach = ~known & (np.minimum(down, across) < far)
        if not reach.any():
            break  # Nothing is visible, so there is no color to copy.
        vertical = down < across
        sources = np.where(vertical, row, rows)[reach], np.where(vertical, columns, column)[reach]
        result[reach, :3] = result[sources][:, :3]
        known |= reach
    return result


def _texture(root, component):
    """Return a card's PNG bytes and the glTF alpha mode that keeps all its visible pixels."""
    import numpy as np
    from PIL import Image
    try:
        payload = (root / component['asset']['path']).read_bytes()
        intact = hashlib.sha256(payload).hexdigest() == component['asset']['sha256']
        if intact:
            with Image.open(io.BytesIO(payload), formats=['PNG']) as image:
                pixels = np.asarray(image.convert('RGBA'))
    except (OSError, ValueError, SyntaxError) as exc:
        raise _error('IMAGE', 'A component image cannot be read.', asset=component['id']) from exc
    _need(intact, 'IMAGE', 'A component image changed while it was read; retry.', asset=component['id'], retryable=True)
    alpha = pixels[..., 3]
    stream = io.BytesIO()
    Image.fromarray(fill_hidden_colors(pixels)).save(stream, format='PNG')
    return stream.getvalue(), 'BLEND' if np.any((alpha > 0) & (alpha < 255)) else 'MASK'


def build_cards(root, manifest, digest, *, layer_spacing, scale_meters):
    """Return an in-memory rig with one rigidly bound card per component, and card records."""
    import numpy as np
    from rig_models import Geometry, Mesh, RigAsset, SkinWeights, TextureImage
    from rig_skeleton import evaluate_fk, skeleton_from_heads
    components = manifest['components']
    depths = layer_depths(components, layer_spacing)
    components = sorted(components, key=lambda c: depths[c['id']])
    stored = np.array([depths[c['id']] for c in components], dtype=np.float32)
    _need(np.all(np.diff(stored) > 0), 'LAYER_SPACING', 'Two layers are too close to stay apart in a GLB.',
          correction='Use a larger --layer-spacing, or smaller z_index values.')
    boxes = np.array([c['bbox'] for c in components])
    left, top = boxes[:, :2].min(axis=0).tolist()
    right, bottom = boxes[:, 2:].max(axis=0).tolist()
    center, unit = (left + right) / 2, scale_meters / (bottom - top)

    def place(x, y, z):
        return [(x - center) * unit, (bottom - y) * unit, z]

    specs = [dict(id=ROOT_BONE, role='root', parent=None, head=[0., 0., 0.], tail=[0., scale_meters / 10, 0.], deform=False)]
    meshes, materials, images, cards = [], [], [], []
    for index, component in enumerate(components):
        name, (x0, y0, x1, y1), z = component['id'], component['bbox'], depths[component['id']]
        pivot, origin = component['pivot'], 'authored'
        if pivot is None:
            suggestion = manifest['rig']['suggested_pivots'].get(name)
            pivot, origin = (suggestion['point'], 'suggested') if suggestion else ([(x0 + x1) / 2, (y0 + y1) / 2], 'center')
        head = place(*pivot, z)
        # Bones point straight up, so a bone has no rest rotation and turning it by an
        # angle about Z turns its card by that angle in the picture.
        tail = [head[0], head[1] + max(x1 - x0, y1 - y0) * unit / 2, z]
        specs.append(dict(id=name, role=name, parent=component['parent_id'] or ROOT_BONE, head=head, tail=tail))
        payload, alpha_mode = _texture(root, component)
        images.append(TextureImage(name, 'image/png', payload))
        materials.append(dict(
            name=name, doubleSided=True, alphaMode=alpha_mode, **(dict(alphaCutoff=.5) if alpha_mode == 'MASK' else {}),
            pbrMetallicRoughness=dict(baseColorTexture=dict(index=index), metallicFactor=0., roughnessFactor=1.)))
        meshes.append(Mesh(
            name + CARD_SUFFIX, np.array([place(x0, y1, z), place(x1, y1, z), place(x1, y0, z), place(x0, y0, z)]),
            np.array(QUAD, dtype=np.uint32), index,
            dict(NORMAL=np.array([[0., 0., 1.]] * 4), TEXCOORD_0=np.array([[0., 1.], [1., 1.], [1., 0.], [0., 0.]])),
            name=name + CARD_SUFFIX, region=name))
        cards.append(dict(component=name, mesh=name + CARD_SUFFIX, bone=name, parent_bone=specs[-1]['parent'],
                          z_index=component['z_index'], z_m=z, bbox_px=component['bbox'], pivot_px=pivot,
                          pivot_source=origin, alpha_mode=alpha_mode))
    skeleton = skeleton_from_heads(specs, identifier=manifest['character']['id'] + '-cards', source='semantic-part',
                                   reference='2D decomposition pivots', confidence=0.)
    world = evaluate_fk(skeleton)
    weights = {name + CARD_SUFFIX: SkinWeights(
        name + CARD_SUFFIX, [name], np.zeros((4, 4), dtype=np.uint16), np.array([[1., 0., 0., 0.]] * 4),
        np.linalg.inv(world[name])[None], method='rigid') for name in depths}
    nearest = manifest['canvas']['pixel_art']
    sampler = dict(magFilter=9728 if nearest else 9729, minFilter=9728 if nearest else 9987, wrapS=33071, wrapT=33071)
    geometry = Geometry(meshes, materials, images, [dict(source=i, sampler=0) for i in range(len(images))], [sampler])
    # Approving the 2D parts does not approve the 3D rig, so its own review starts as pending.
    rig = RigAsset(dict(id=manifest['character']['id'], version='1.0.0', skeleton=skeleton,
                        source=dict(sha256=digest, fixture=manifest['source']['fixture']),
                        controllers=dict(ik=[], constraints=[]), review=dict(status='pending')), geometry, weights)
    return rig, dict(meters_per_pixel=unit, origin_px=[center, bottom], cards=cards)


def _warnings(manifest, cards):
    result = []
    if manifest['review']['status'] != 'approved':
        result.append('The decomposition is not fully approved. Treat this rig as a draft.')
    guessed = [card['component'] for card in cards if card['pivot_source'] != 'authored']
    if guessed:
        result.append('No authored pivot, so the bone position is a guess: ' + ', '.join(guessed) + '.')
    if any(component['category'] == 'unassigned' for component in manifest['components']):
        result.append('Some pixels belong to no identified part. They are on a card of their own.')
    if any(component['provenance'].get('reconstruction') for component in manifest['components']):
        result.append('Reconstructed hidden artwork is not used; cards show observed pixels only.')
    return result


def _publish(target, rig):
    """Write the GLB, read it back, then publish its directory without replacing anything."""
    from atomic_publish import _rename_no_replace
    from rig_gltf import export_gltf
    from rig_import import load_character_model
    stage = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='.cards-', dir=target.parent))
        draft = stage / 'draft.glb'
        export_gltf(rig, draft)
        reread = load_character_model(draft)
        _need({b['id'] for b in reread.skeleton['bones']} == {b['id'] for b in rig.skeleton['bones']}
              and set(reread.weights) == set(rig.weights), 'EXPORT', 'The written GLB lost a card or a bone.')
        payload = draft.read_bytes()
        # The staging directory and draft are private; the published ones get ordinary permissions.
        output = stage / 'output'
        output.mkdir()
        name = rig.manifest['id'] + '.glb'
        (output / name).write_bytes(payload)
        _rename_no_replace(output, target)
    except OSError as exc:
        raise _error('OUTPUT', 'The card rig could not be written; nothing was published.',
                     correction='Choose a new path on a writable local disk.') from exc
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
    return dict(path=name, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))


def cards_from_decomposition(source, destination, *, layer_spacing=.01, scale_meters=1., allow_unreviewed=False):
    """Write DESTINATION/<character ID>.glb and return a report about it."""
    layer_spacing = _number(layer_spacing, SPACING_RANGE, '--layer-spacing')
    scale_meters = _number(scale_meters, SCALE_RANGE, '--scale-meters')
    source, target = _paths(source, destination)
    try:
        import jsonschema, numpy, PIL  # noqa: E401, F401
    except ImportError as exc:
        raise _error('DEPENDENCY', 'Card rigs need Pillow and the packages in requirements-rig.txt.',
                     correction='Install both and retry.') from exc
    manifest, digest = _load(source, allow_unreviewed)
    rig, layout = build_cards(source, manifest, digest, layer_spacing=layer_spacing, scale_meters=scale_meters)
    glb = _publish(target, rig)
    return dict(ok=True, id=rig.manifest['id'], glb=glb,
                source=dict(decomposition_sha256=digest, artwork_sha256=manifest['source']['sha256'],
                            fixture=manifest['source']['fixture'], review_status=manifest['review']['status']),
                layer_spacing_m=layer_spacing, scale_m=scale_meters, root_bone=ROOT_BONE, **layout,
                warnings=_warnings(manifest, layout['cards']))


def add_parser(commands):
    parser = commands.add_parser('cards-from-decomp', help='build a rigged 3D cutout GLB from a 2D character decomposition')
    parser.add_argument('--decomp-dir', required=True, help='decomposition run or exported package directory')
    parser.add_argument('--destination', required=True, help='new directory for the GLB')
    parser.add_argument('--layer-spacing', type=float, default=.01, help='meters between two z_index steps (default: 0.01)')
    parser.add_argument('--scale-meters', type=float, default=1., help='height of the visible character in meters (default: 1)')
    parser.add_argument('--allow-unreviewed', action='store_true', help='accept a decomposition that is not fully approved')
    parser.set_defaults(run=lambda args: cards_from_decomposition(
        args.decomp_dir, args.destination, layer_spacing=args.layer_spacing, scale_meters=args.scale_meters,
        allow_unreviewed=args.allow_unreviewed))
