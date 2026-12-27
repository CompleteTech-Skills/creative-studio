#!/usr/bin/env python3
"""Write game-engine metadata for an existing sprite atlas without changing its pixels.

Aseprite and TexturePacker JSON describe the same byte-for-byte atlas copy. This is
file conversion: no game engine or editor is run and no integration is verified.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import warnings

from rig_errors import RigError, decode_json, open_payload, require

VERSION = '1.0.0'
APP = 'creative-studio export_game_2d'
IMAGES = {'png': 'spritesheet.png', 'webp': 'spritesheet.webp'}
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class SpriteSource:
    """One admitted atlas: its validated profile and exact encoded bytes."""
    kind: str
    profile: dict
    image: str
    payload: bytes
    verified: bool


def _need(condition, code, message, **details):
    require(condition, code, message, stage='game-export', **details)


def _dependencies():
    try:
        from PIL import Image
        import profile_spec
    except ImportError as exc:
        raise RigError('GAME2D_DEPENDENCY', 'Reading an atlas needs Pillow.', stage='game-export',
                       correction='Install requirements-delivery.txt and retry.') from exc
    return Image, profile_spec


def _resolve_path(path):
    try:
        return Path(path).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        # Python 3.12 raises RuntimeError for a symlink loop.
        raise RigError('GAME2D_PATH', 'The source or destination path cannot be used.',
                       stage='game-export') from exc


def _read(root, name, limit):
    """Read one fixed member; diagnostics name the member, never its location."""
    try:
        with open_payload(root, name) as (stream, info):
            _need(info.st_size <= limit, 'GAME2D_LIMIT', 'Source file exceeds its size limit.',
                  asset=name, expected=limit, observed=info.st_size)
            payload = stream.read(info.st_size)
            _need(len(payload) == info.st_size, 'GAME2D_INPUT', 'Source file changed during reading.', asset=name)
            return payload
    except (RigError, OSError, RuntimeError) as exc:
        if isinstance(exc, RigError) and exc.report['code'].startswith('GAME2D_'):
            raise
        raise RigError('GAME2D_INPUT', 'Source file is missing, linked or cannot be read safely.',
                       stage='game-export', asset=name) from exc


def _document(payload, name):
    try:
        value = decode_json(payload, max_bytes=MAX_DOCUMENT_BYTES)
    except RigError as exc:
        # The decoder quotes the document's own keys, so report only which file failed.
        raise RigError('GAME2D_JSON', 'Source file is not strict JSON.', stage='game-export', asset=name) from exc
    _need(isinstance(value, dict), 'GAME2D_JSON', 'Source file must hold a JSON object.', asset=name)
    return value


def _profile(payload):
    _, profile_spec = _dependencies()
    try:
        return profile_spec.load_profile(_document(payload, 'profile.json'))
    except RigError:
        raise
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as exc:
        raise RigError('GAME2D_PROFILE', 'The animation profile is not valid.', stage='game-export',
                       asset='profile.json',
                       correction='Run profile_spec.py --profile on this file for the exact reason.') from exc


def _png_headers(payload):
    """Count IHDR chunks: decoders disagree about which of several headers wins."""
    count, offset = 0, 8
    while offset + 8 <= len(payload):
        count += payload[offset + 4:offset + 8] == b'IHDR'
        offset += 12 + int.from_bytes(payload[offset:offset + 4], 'big')
    return count


def _read_atlas(root, name, layout):
    # Keep the existing allowance for small atlases. For larger admitted layouts,
    # allow twice the RGBA scanline size, including filter bytes, for encoding overhead.
    scanline_bytes = 4 * layout['width'] + 1
    limit = max(64 * 1024 * 1024, 2 * scanline_bytes * layout['height'])
    return _read(root, name, limit)


def _check_atlas(payload, name, layout, *, profile_backed):
    """Decode the whole atlas once, after its size is known to match the profile."""
    Image, _ = _dependencies()
    kind = 'PNG' if name.endswith('.png') else 'WEBP'
    expected = [layout['width'], layout['height']]
    try:
        with warnings.catch_warnings():
            # Pillow only warns about large images; the size check below decides.
            warnings.simplefilter('ignore')
            with Image.open(io.BytesIO(payload), formats=[kind]) as image:
                size, mode, frames = list(image.size), image.mode, getattr(image, 'n_frames', 1)
                _need(size == expected, 'GAME2D_ATLAS_SIZE', 'Atlas size differs from the profile layout.',
                      asset=name, expected=expected, observed=size)
                # PNG can store a transparent sample or palette entries in tRNS.
                transparent = 'A' in image.getbands() or (kind == 'PNG' and 'transparency' in image.info)
                # The lossless WebP encoder omits alpha when every pixel is opaque.
                opaque_webp = kind == 'WEBP' and profile_backed and mode == 'RGB'
                _need(frames == 1 and (transparent or opaque_webp), 'GAME2D_ATLAS_FORMAT',
                      'Expected a still atlas with transparency or a profile-backed RGB WebP.', asset=name)
                image.verify()
            with Image.open(io.BytesIO(payload), formats=[kind]) as image:
                image.load()
    except RigError:
        raise
    except Exception as exc:  # noqa: BLE001 - damaged images raise many unrelated types
        raise RigError('GAME2D_ATLAS_DECODE', 'The atlas is damaged or is not the image type its name states.',
                       stage='game-export', asset=name) from exc
    _need(kind != 'PNG' or _png_headers(payload) == 1, 'GAME2D_ATLAS_FORMAT',
          'The atlas has more than one PNG header.', asset=name)


def _choose(root, folder, image, available):
    present = [name for name in available if os.path.lexists(root / folder / name)]
    if image is not None:
        present = [name for name in present if name == IMAGES[image]]
    _need(present, 'GAME2D_ATLAS_MISSING', 'No matching spritesheet.png or spritesheet.webp was found.',
          correction="Include 'atlas' in the profile's export.formats, or choose the other --image type.")
    return present[0]


def _verify_receipt(root, profile, consumed):
    """Bind the admitted profile and consumed bytes to the export's receipt, if present."""
    if not os.path.lexists(root / 'export-receipt.json'):
        return False
    from profile_spec import profile_hash
    receipt = _document(_read(root, 'export-receipt.json', MAX_DOCUMENT_BYTES), 'export-receipt.json')
    version = receipt.get('schema_version')
    _need(type(version) is int and version == 1, 'GAME2D_RECEIPT',
          'The export receipt has an unsupported schema version.', asset='export-receipt.json')
    _need(receipt.get('profile_sha256') == profile_hash(profile), 'GAME2D_RECEIPT',
          'The profile differs from the export receipt.', asset='profile.json')
    files = receipt.get('files')
    _need(isinstance(files, dict), 'GAME2D_RECEIPT', 'The export receipt has no file list.',
          asset='export-receipt.json')
    for name, payload in consumed.items():
        _need(files.get(name) == hashlib.sha256(payload).hexdigest(), 'GAME2D_RECEIPT',
              'File content differs from the export receipt.', asset=name)
    return True


def _load_run(root, image):
    """Use the run controller's own lock and validation gate, as hatch.py export does."""
    import hatch
    try:
        with hatch.ownership(root):
            data = hatch.manifest(root)
            hatch.require_valid(root, data, read_only=True)
            # Ownership serializes controllers, but external editors can still replace files.
            hashes = data['gates']['validated']['hashes']
            document = _read(root, 'profile.json', MAX_DOCUMENT_BYTES)
            if hashlib.sha256(document).hexdigest() != hashes.get('profile.json'):
                raise _run_error()
            profile = _profile(document)
            name = _choose(root, 'final', image, IMAGES.values())
            member = 'final/' + name
            payload = _read_atlas(root, member, profile['layout'])
            if hashlib.sha256(payload).hexdigest() != hashes.get(member):
                raise _run_error()
    except RigError as exc:
        if exc.report['code'].startswith('GAME2D_'):
            raise
        raise _run_error() from exc
    except (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError,
            StopIteration, TypeError, ValueError) as exc:
        raise _run_error() from exc
    return SpriteSource('run', profile, name, payload, True)


def _run_error():
    return RigError('GAME2D_RUN', 'The run is in use or has no current deterministic validation.',
                    stage='game-export', correction='Run hatch.py validate on this run, then retry.')


def load_source(directory, image=None):
    """Admit a validated run, an export or package folder, or a bare pet package.

    A pet package holds only pet.json and its atlas; its timing is the fixed codex-v1
    contract. Every other source carries its own profile.json. PNG wins if both exist.
    """
    _need(image is None or image in IMAGES, 'GAME2D_IMAGE', 'Choose png or webp.')
    _, profile_spec = _dependencies()
    root = _resolve_path(directory)
    _need(root.is_dir(), 'GAME2D_SOURCE', 'The source must be an existing directory.')
    if os.path.lexists(root / 'imagegen-jobs.json'):
        source = _load_run(root, image)
    elif os.path.lexists(root / 'profile.json'):
        document = _read(root, 'profile.json', MAX_DOCUMENT_BYTES)
        profile = _profile(document)
        name = _choose(root, '', image, IMAGES.values())
        payload = _read_atlas(root, name, profile['layout'])
        source = SpriteSource('export', profile, name, payload,
                              _verify_receipt(root, profile, {'profile.json': document, name: payload}))
    elif os.path.lexists(root / 'pet.json'):
        pet = _document(_read(root, 'pet.json', MAX_DOCUMENT_BYTES), 'pet.json')
        declared = pet.get('spritesheetPath')
        _need(isinstance(declared, str) and declared in IMAGES.values(), 'GAME2D_PET',
              'spritesheetPath must be spritesheet.webp or spritesheet.png.', asset='pet.json')
        name = _choose(root, '', image, [declared])
        profile = profile_spec.load_profile()
        source = SpriteSource('pet', profile, name, _read_atlas(root, name, profile['layout']), False)
    else:
        raise RigError('GAME2D_SOURCE', 'The source has no imagegen-jobs.json, profile.json or pet.json.',
                       stage='game-export')
    _check_atlas(source.payload, source.image, source.profile['layout'], profile_backed=source.kind != 'pet')
    return source


def atlas_documents(profile, image):
    """Return (Aseprite, TexturePacker) JSON values for a validated profile."""
    layout = profile['layout']
    width, height = layout['cell_width'], layout['cell_height']
    meta = {'app': APP, 'version': VERSION, 'image': image, 'format': 'RGBA8888',
            'size': {'w': layout['width'], 'h': layout['height']}, 'scale': '1'}
    aseprite, packed, tags, keys, animations = {}, {}, [], [], {}
    for row, state in enumerate(profile['states']):
        first, names = len(aseprite), []
        pivot = state['alignment'].get('pivot')
        for column, duration in enumerate(state['durations']):
            cell = {'frame': {'x': column * width, 'y': row * height, 'w': width, 'h': height},
                    'rotated': False, 'trimmed': False,
                    'spriteSourceSize': {'x': 0, 'y': 0, 'w': width, 'h': height},
                    'sourceSize': {'w': width, 'h': height}, 'duration': duration}
            # Phaser's Aseprite loader looks frames up by their index within the tags.
            aseprite[str(len(aseprite))] = cell
            names.append(f'{state["id"]}/{column:02d}.png')
            # Phaser reads either name; PixiJS reads anchor only.
            packed[names[-1]] = dict(cell) if pivot is None else dict(
                cell, pivot={'x': pivot[0], 'y': pivot[1]}, anchor={'x': pivot[0], 'y': pivot[1]})
        playback = state.get('playback', {})
        mode = playback.get('mode', 'loop')
        start, stop = first, len(aseprite) - 1
        if mode == 'hold':
            start = stop = first + playback.get('hold_frame', 0)
        tag = {'name': state['id'], 'from': start, 'to': stop, 'direction': 'forward', 'color': '#000000ff'}
        if mode == 'once':
            tag['repeat'] = '1'
        tags.append(tag)
        animations[state['id']] = names[start - first:stop - first + 1]
        if pivot is not None:
            keys.append({'frame': first, 'bounds': {'x': 0, 'y': 0, 'w': width, 'h': height},
                         'pivot': {'x': int(pivot[0] * width + .5), 'y': int(pivot[1] * height + .5)}})
        elif keys and keys[-1]['bounds']['w']:
            # A slice key lasts until the next one, so end it where no pivot is declared.
            keys.append({'frame': first, 'bounds': {'x': 0, 'y': 0, 'w': 0, 'h': 0}})
    slices = [{'name': 'pivot', 'color': '#0000ffff', 'keys': keys}] if keys else []
    return ({'frames': aseprite, 'meta': dict(meta, frameTags=tags, slices=slices)},
            {'frames': packed, 'animations': animations, 'meta': meta})


def _publish(destination, files, profile):
    """Write a complete sibling directory, then rename it without replacing anything."""
    from atomic_publish import _rename_no_replace
    from export_assets import write_export_receipt
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.game2d-', dir=destination.parent))
    try:
        # mkdtemp is private to this user; the published directory gets ordinary permissions.
        output = stage / 'output'
        output.mkdir()
        for name, payload in files.items():
            (output / name).write_bytes(payload)
        receipt = write_export_receipt(output, profile)
        _rename_no_replace(output, destination)
        return receipt['files']
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _unexported_playback(profile, *, texturepacker=True):
    state_rules = [state.get('playback', {}) for state in profile['states']]
    omitted = []
    if profile['events']:
        omitted.append('events')
    if profile.get('playback', {}).keys() - {'events'}:
        omitted.append('playback')
    for key in ('completion', 'interruptible', 'reduced_motion_frame'):
        if any(key in rule for rule in state_rules):
            omitted.append(key)
    if texturepacker and any(rule.get('mode') == 'once' for rule in state_rules):
        omitted.append('texturepacker-once')
    return omitted


def _godot_string(value):
    """Quote a string in Godot's text resource syntax."""
    return json.dumps(value, ensure_ascii=False)


def godot_document(profile, image):
    """Serialize the admitted cells and ordered SpriteFrames animations."""
    states = profile['states']
    layout = profile['layout']
    width, height = layout['cell_width'], layout['cell_height']
    count = sum(state['frames'] for state in states)
    lines = [f'[gd_resource type="SpriteFrames" load_steps={count + 2} format=3]', '',
             f'[ext_resource type="Texture2D" path={_godot_string("res://" + image)} id="atlas"]', '']
    for row, state in enumerate(states):
        for column in range(state['frames']):
            lines.extend([f'[sub_resource type="AtlasTexture" id="cell_{row}_{column}"]',
                          'atlas = ExtResource("atlas")',
                          f'region = Rect2({column * width}, {row * height}, {width}, {height})', ''])
    lines.extend(['[resource]', 'animations = ['])
    for row, state in enumerate(states):
        playback = state.get('playback', {})
        mode = playback.get('mode', 'loop')
        indices = [playback.get('hold_frame', 0)] if mode == 'hold' else range(state['frames'])
        lines.extend(['{', '"frames": ['])
        for column in indices:
            # At 100 FPS, each multiplier unit is 10 ms; one decimal exactly
            # represents the integer-millisecond source timing as text.
            duration = state['durations'][column]
            lines.extend(['{', f'"duration": {duration // 10}.{duration % 10},',
                          f'"texture": SubResource("cell_{row}_{column}")', '},'])
        lines.extend(['],', f'"loop": {str(mode != "once").lower()},',
                      f'"name": &{_godot_string(state["id"])},', '"speed": 100.0', '},'])
    lines.extend([']', ''])
    return '\n'.join(lines)


def _export(run_dir, destination, image, *, godot):
    """Publish metadata beside an exact copy of the source atlas."""
    target = Path(destination).absolute()
    _need(not os.path.lexists(target), 'GAME2D_DESTINATION', 'The destination already exists; choose a new path.')
    target, root = _resolve_path(target), _resolve_path(run_dir)
    _need(not target.is_relative_to(root) and not root.is_relative_to(target), 'GAME2D_DESTINATION',
          'The destination and the source must be separate directories.')
    source = load_source(root, image)
    profile = source.profile
    if godot:
        files = {'spritesheet.spriteframes.tres': godot_document(profile, source.image).encode('utf-8')}
    else:
        documents = atlas_documents(profile, source.image)
        names = ('spritesheet.aseprite.json', 'spritesheet.texturepacker.json')
        files = {name: (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')
                 for name, value in zip(names, documents)}
    files[source.image] = source.payload
    try:
        # Case-insensitive volumes may preserve different spellings after resolve().
        for parent in target.parents:
            try:
                overlaps = parent.samefile(root)
            except FileNotFoundError:
                continue
            _need(not overlaps, 'GAME2D_DESTINATION',
                  'The destination and the source must be separate directories.')
        hashes = _publish(target, files, profile)
    except OSError as exc:
        raise RigError('GAME2D_OUTPUT', 'The export could not be written; nothing was published.',
                       stage='game-export', correction='Choose a new path on a writable local disk.') from exc
    return {'ok': True, 'profile_id': profile['id'], 'source': source.kind, 'source_verified': source.verified,
            'image': source.image, 'states': len(profile['states']),
            'frames': sum(state['frames'] for state in profile['states']),
            'files': hashes, 'not_exported': _unexported_playback(profile, texturepacker=not godot),
            'integration_verified': False}


def export_aseprite(run_dir, destination, image=None):
    return _export(run_dir, destination, image, godot=False)


def export_godot2d(source, destination, image=None):
    return _export(source, destination, image, godot=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('export-aseprite', help='Write Aseprite and TexturePacker JSON for one atlas.')
    command.add_argument('--run-dir', required=True, help='Validated run, export or package folder, or pet package.')
    command.add_argument('--destination', required=True, help='New directory for the atlas copy and metadata.')
    command.add_argument('--image', choices=sorted(IMAGES), help='Atlas file to use (default: PNG if present).')
    command = commands.add_parser('export-godot2d', help='Write Godot 4 SpriteFrames for one atlas.')
    command.add_argument('--source', required=True, help='Validated run, export or package folder, or pet package.')
    command.add_argument('--destination', required=True, help='New directory for the atlas copy and resource.')
    command.add_argument('--image', choices=sorted(IMAGES), help='Atlas file to use (default: PNG if present).')
    args = parser.parse_args(argv)
    try:
        if args.command == 'export-godot2d':
            result = export_godot2d(args.source, args.destination, args.image)
        else:
            result = export_aseprite(args.run_dir, args.destination, args.image)
    except RigError as exc:
        error = exc
    except (OSError, ValueError):
        error = RigError('GAME2D_PATH', 'The source or destination path cannot be used.', stage='game-export')
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    print(json.dumps({'ok': False, 'error': error.report}, indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
