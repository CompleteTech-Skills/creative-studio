#!/usr/bin/env python3
"""Export a verified decomposition as a Spine 4.1 setup pose and optional clip.

Coordinates use the source canvas's bottom-left corner as the origin. Missing
pivots fall back to the center of the visible crop and are listed as losses.
Only observed component images are exported; unsupported clip artwork and effects
are listed in the loss report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from asset_contracts import sha
import atomic_publish
from decomposition_package import _validated
from decomposition_spec import safe_path
from production_contracts import validate_structure
from production_performance import evaluate_track


def _pose(manifest, annotation):
    components = manifest['components']
    by_id = {part['id']: part for part in components}
    if len(by_id) != len(components):
        raise ValueError('duplicate component id')
    root_name = 'root'
    while root_name in by_id:
        root_name += '-root'
    height = manifest['canvas']['height']
    points, losses = {}, []
    for part in components:
        pivot = part['pivot']
        if pivot is None:
            x0, y0, x1, y1 = part['bbox']
            pivot = [(x0 + x1) / 2, (y0 + y1) / 2]
            losses.append({'component': part['id'], 'kind': 'missing-pivot',
                           'detail': 'Used visible crop center; joint is not established.'})
        points[part['id']] = (pivot[0], height - pivot[1])
    bones = [{'name': root_name}]
    visiting, emitted = set(), set()

    def add_bone(ident):
        if ident in emitted:
            return
        if ident in visiting:
            raise ValueError('component hierarchy contains a cycle')
        visiting.add(ident)
        parent = by_id[ident]['parent_id']
        if parent is not None:
            if parent not in by_id:
                raise ValueError('missing parent: ' + parent)
            add_bone(parent)
        px, py = points[parent] if parent is not None else (0, 0)
        x, y = points[ident]
        bones.append({'name': ident, 'parent': parent if parent is not None else root_name,
                      'x': x - px, 'y': y - py})
        visiting.remove(ident)
        emitted.add(ident)

    for part in components:
        add_bone(part['id'])
    slots, attachments = [], {}
    for part in sorted(components, key=lambda value: (value['z_index'], value['id'])):
        ident = part['id']
        x0, y0, x1, y1 = part['bbox']
        px, py = points[ident]
        slots.append({'name': ident, 'bone': ident, 'attachment': ident})
        attachments[ident] = {ident: {'path': 'images/' + ident,
            'x': (x0 + x1) / 2 - px, 'y': height - (y0 + y1) / 2 - py,
            'width': x1 - x0, 'height': y1 - y0}}
        if part['provenance'].get('reconstruction'):
            losses.append({'component': ident, 'kind': 'inferred-artwork',
                           'detail': 'Only the observed component image was exported.'})
    extensions = {}
    for source, values in (('manifest', manifest.get('extensions', {})),
                           ('annotation', annotation.get('extensions', {}))):
        for key, value in values.items():
            # JSON identity preserves distinctions such as true versus 1.
            identity = (key, json.dumps(value, sort_keys=True, ensure_ascii=False))
            if identity in extensions:
                extensions[identity]['sources'].append(source)
            else:
                loss = {'kind': 'unsupported-extension', 'name': key, 'value': value,
                        'sources': [source],
                        'detail': 'Extension metadata, including any layer effects, is not applied.'}
                extensions[identity] = loss
                losses.append(loss)
    return ({'skeleton': {'spine': '4.1', 'width': manifest['canvas']['width'], 'height': height},
             'bones': bones, 'slots': slots,
             'skins': [{'name': 'default', 'attachments': attachments}], 'animations': {}},
            {'losses': losses, 'scope': 'Observed setup pose only; animation and layer effects are not exported.'})


def _clip_animation(clip, bindings, fps, components, root_name):
    """Convert supported local production tracks to setup-relative Spine timelines."""
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0 or fps > 1000:
        raise ValueError('fps must be a finite positive number')
    if not isinstance(bindings, dict):
        raise ValueError('clip bindings must explicitly map clip components to verified components')
    known = {part['id'] for part in components}
    if any(type(k) is not str or type(v) is not str or v not in known for k, v in bindings.items()):
        raise ValueError('clip binding refers to an unknown decomposition component')
    validate_structure(clip, 'clip')
    tracks = clip['tracks']
    authored = {cid for channel in ('body', 'face', 'gaze', 'mouth') for cid in tracks.get(channel, {})}
    missing = authored - set(bindings)
    if missing:
        raise ValueError('clip components have no explicit binding: ' + ', '.join(sorted(missing)))
    if len(set(bindings.values())) != len(bindings):
        raise ValueError('clip bindings must be one-to-one')
    if set(bindings) != authored:
        raise ValueError('bindings must name exactly the clip components with authored tracks')
    for prop, track in clip['root'].items():
        if prop not in ('offset', 'facing'):
            raise ValueError('unsupported root clip property: ' + prop)
        if track['interpolation'] not in ('step', 'linear') or not track['keys'] or track['keys'][0]['frame'] != 0:
            raise ValueError('root tracks must use supported interpolation and start at frame 0')
        if prop == 'facing' and track['interpolation'] != 'step':
            raise ValueError('root facing track must use step interpolation')
        previous = -1
        for key in track['keys']:
            frame = key['frame']
            if type(frame) is not int or frame < 0 or frame > clip['duration_frames'] or frame <= previous:
                raise ValueError('root track frames must be strictly increasing and within the clip')
            previous = frame
            if prop == 'offset' and (not isinstance(key['value'], list) or len(key['value']) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in key['value'])):
                raise ValueError('root offset keys must contain two finite numbers')
    allowed = {'offset', 'rotation', 'visible', 'drawing'}
    for channel in ('body', 'face', 'gaze', 'mouth'):
        for cid, properties in tracks.get(channel, {}).items():
            if not properties or set(properties) - allowed:
                raise ValueError('unsupported or empty component track for ' + cid)
            for prop, track in properties.items():
                if (track['interpolation'] not in ('step', 'linear') or not track['keys'] or
                        track['keys'][0]['frame'] != 0):
                    raise ValueError('component tracks must use supported interpolation and start at frame 0')
                if prop in ('visible', 'drawing') and track['interpolation'] != 'step':
                    raise ValueError('visibility and drawing tracks must use step interpolation')
                prior = -1
                for key in track['keys']:
                    frame, value = key['frame'], key['value']
                    if type(frame) is not int or frame < 0 or frame > clip['duration_frames'] or frame <= prior:
                        raise ValueError('track frames must be strictly increasing and within the clip')
                    prior = frame
                    if prop == 'offset' and (not isinstance(value, list) or len(value) != 2 or
                            any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
                        raise ValueError('offset keys must contain two finite numbers')
                    if prop == 'rotation' and (type(value) not in (int, float) or not math.isfinite(value)):
                        raise ValueError('rotation keys must be finite numbers')
                    if prop == 'visible' and type(value) is not bool:
                        raise ValueError('visibility keys must be boolean')
                    if prop == 'drawing' and type(value) is not str:
                        raise ValueError('drawing keys must be strings')
    anim_bones, anim_slots, losses = {}, {}, []
    def time(frame):
        return frame / fps
    def add_curve(key, track):
        if track['interpolation'] == 'step': key['curve'] = 'stepped'
    if 'offset' in clip['root']:
        track = clip['root']['offset']; keys = []
        for item in track['keys']:
            keys.append({'time': time(item['frame']), 'x': item['value'][0], 'y': -item['value'][1]})
            add_curve(keys[-1], track)
        anim_bones[root_name] = {'translate': keys}
    if 'facing' in clip['root']:
        losses.append({'kind': 'unsupported-facing',
            'detail': 'Facing changes require alternate reviewed artwork and are not represented by bone timelines.'})
    for channel in ('body', 'face', 'gaze', 'mouth'):
        for clip_id, properties in tracks.get(channel, {}).items():
            target = bindings[clip_id]
            for prop in ('offset', 'rotation'):
                track = properties.get(prop)
                if track is None: continue
                name = 'translate' if prop == 'offset' else 'rotate'
                keys = []
                for item in track['keys']:
                    key = {'time': time(item['frame'])}
                    if prop == 'offset':
                        key.update(x=item['value'][0], y=-item['value'][1])
                    else:
                        key['value'] = -item['value']
                    add_curve(key, track); keys.append(key)
                anim_bones.setdefault(target, {})[name] = keys
            visibility = properties.get('visible')
            drawing_track = properties.get('drawing')
            if visibility or drawing_track:
                frames = sorted({key['frame'] for track in (visibility, drawing_track) if track
                                 for key in track['keys']})
                keys = []
                for frame in frames:
                    visible = evaluate_track(visibility, frame, True)
                    drawing = evaluate_track(drawing_track, frame, target)
                    if drawing not in (target, 'default'):
                        losses.append({'component': target, 'kind': 'unsupported-drawing-substitution',
                            'detail': 'Clip drawing ' + str(drawing) + ' has no verified exported attachment.'})
                    key = {'time': time(frame), 'name': target if visible else None}
                    step = any(track and track['interpolation'] == 'step' and
                               any(k['frame'] == frame for k in track['keys'])
                               for track in (visibility, drawing_track))
                    if step: key['curve'] = 'stepped'
                    keys.append(key)
                anim_slots.setdefault(target, {})['attachment'] = keys
    for override in clip.get('full_frames', []):
        losses.append({'kind': 'missing-artwork', 'detail':
            'Full-frame drawing override at frames ' + str(override['start_frame']) + '-' + str(override['end_frame']) +
            ' references clip artwork that was not supplied as a verified decomposition component.'})
    if clip.get('contacts') or clip.get('events'):
        losses.append({'kind': 'unsupported-events-or-contacts',
            'detail': 'Production contacts and events are not represented by Spine bone or slot timelines.'})
    result = {'bones': anim_bones, 'slots': anim_slots}
    return result, losses


def export_spine_json(source, destination, clip=None, bindings=None, fps=None):
    """Validate and export to a new directory, returning the output path."""
    source = Path(source).resolve()
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise ValueError('export requires a new destination outside the source tree')
    destination = destination.parent.resolve() / destination.name
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('export requires a new destination outside the source tree')
    manifest, _, _ = _validated(source)
    annotation_bytes = safe_path(source, manifest['annotation']['path']).read_bytes()
    if hashlib.sha256(annotation_bytes).hexdigest() != manifest['annotation']['sha256']:
        raise ValueError('source annotation changed during export')
    annotation = json.loads(annotation_bytes)
    skeleton, losses = _pose(manifest, annotation)
    if clip is not None:
        if isinstance(clip, (str, Path)):
            clip = json.loads(Path(clip).read_text(encoding='utf-8'))
        if fps is None:
            raise ValueError('fps is required when exporting a production clip')
        parts = manifest['components']
        root_name = skeleton['bones'][0]['name']
        animation, clip_losses = _clip_animation(clip, bindings, fps, parts, root_name)
        skeleton['animations'] = {clip['id']: animation}
        losses['losses'].extend(clip_losses)
        losses['scope'] = 'Observed setup pose and supported production clip tracks; unsupported effects and drawing substitutions are listed.'
    elif bindings is not None or fps is not None:
        raise ValueError('bindings and fps require a clip')
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.spine-export-', dir=destination.parent))
    try:
        (stage / 'images').mkdir()
        for part in manifest['components']:
            asset = safe_path(source, part['asset']['path'])
            target = stage / 'images' / (part['id'] + '.png')
            shutil.copyfile(asset, target)
            if sha(target) != part['asset']['sha256']:
                raise ValueError('component image changed during export: ' + part['id'])
        for filename, value in [('skeleton.json', skeleton), ('loss_report.json', losses)]:
            (stage / filename).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        current, _, _ = _validated(source)
        if current != manifest:
            raise ValueError('source decomposition changed during export')
        atomic_publish._rename_no_replace(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='verified decomposition directory')
    parser.add_argument('destination', help='new output directory')
    parser.add_argument('--clip', help='local validated production clip JSON file')
    parser.add_argument('--fps', type=float, help='explicit output frame rate for clip export')
    parser.add_argument('--bindings', help='JSON object mapping clip component IDs to decomposition component IDs')
    args = parser.parse_args()
    bindings = None
    if args.bindings:
        bindings = json.loads(Path(args.bindings).read_text(encoding='utf-8'))
    export_spine_json(args.source, args.destination, clip=args.clip, bindings=bindings, fps=args.fps)


if __name__ == '__main__':
    main()
