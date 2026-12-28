#!/usr/bin/env python3
"""Export a character decomposition as Spine-compatible 2D skeleton JSON.

Writes skeleton.json, the part images and loss_report.json to a new directory. With a
production project, the clips of one character become animations. This is file
conversion: no Spine editor or runtime is run and no integration is verified.

Use --source and --destination for Spine 4.2. Two positional paths retain
the Spine 4.1 setup pose with its bottom-left origin and separate loss format.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import warnings

from rig_errors import RigError, portable_name, require
from spine_contracts import (FORMAT, MAX_CLIPS, MAX_PARTS, REPORT, SPINE_VERSION, VERSION, skeleton_hash,
                             validate_report, validate_skeleton)

MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
# The same bound a production project puts on its rendered frames.
MAX_CLIP_FRAMES = 18000
TOLERANCE = 1e-6


def _need(condition, code, message, **details):
    require(condition, 'SPINE_' + code, message, stage='spine-export', **details)


def _error(code, message, **details):
    return RigError('SPINE_' + code, message, stage='spine-export', **details)


@contextmanager
def _reading(code, message, correction):
    """Turn any failure of a loader into one report; loaders quote local paths and document keys."""
    try:
        with warnings.catch_warnings():
            # Loader warnings can include local paths and break JSON-only stderr.
            warnings.simplefilter('ignore')
            from PIL import Image
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            yield
    except RigError as exc:
        if exc.report['code'].startswith('SPINE_'):
            raise
        raise _error(code, message, correction=correction) from exc
    except Exception as exc:  # noqa: BLE001 - damaged images raise many unrelated types
        raise _error(code, message, correction=correction) from exc


def _number(value):
    """Round spatial values to six decimals and normalize negative zero."""
    value = round(value, 6) + 0
    return int(value) if value == int(value) else value


class Losses:
    """What the export kept, changed or dropped, counted per feature."""

    def __init__(self):
        self.features = []

    def add(self, feature, count, reason=None, disposition='unsupported'):
        if count:
            self.features.append({'feature': feature, 'disposition': disposition if reason else 'preserved',
                                  'count': count, **({'reason': reason} if reason else {})})


@contextmanager
def _decomposition(source, require_approved):
    """Yield the root, verified manifest, digest and omitted extension count for a run or package."""
    temporary = None
    try:
        with _reading('DECOMPOSITION', 'The source is not a valid, current character decomposition.',
                      'Run hatch.py decompose-validate on it for the exact reason.'):
            from decomposition_package import RECEIPT, _verified_snapshot, import_decomposition, verify_package
            # Let the package verifier check the supplied path before resolving links.
            source = Path(source).absolute()
            if source.is_file():
                temporary = tempfile.TemporaryDirectory(prefix='spine-import-')
                root = Path(temporary.name).resolve() / 'run'
                manifest, digest, accepted = import_decomposition(source, root, return_snapshot=True)
            else:
                receipt = verify_package(source) if os.path.lexists(source / RECEIPT) else None
                root = source.resolve()
                manifest, digest, accepted = _verified_snapshot(root, receipt)
            extension_count = len(_extension_losses(root, manifest))
        _need(accepted or not require_approved, 'APPROVAL', 'The decomposition has no current approval.',
              correction='Approve every component, or leave out --require-approved.')
        yield root, manifest, digest, extension_count
    finally:
        if temporary is not None:
            with _reading('DECOMPOSITION', 'Could not remove the temporary decomposition.',
                          'Check temporary directory permissions and retry.'):
                temporary.cleanup()


def _valid_png_chunks(payload):
    """Pillow can accept multiple headers or stop before checking the final CRC."""
    offset = 8
    while offset + 12 <= len(payload):
        kind = payload[offset + 4:offset + 8]
        if (kind == b'IHDR') != (offset == 8):
            return False
        if kind == b'IEND':
            # IEND has zero data bytes and a fixed checksum.
            return offset + 12 == len(payload) and payload[offset:] == bytes.fromhex('00000000 49454e44 ae426082')
        offset += 12 + int.from_bytes(payload[offset:offset + 4], 'big')
    return False


def _picture(path, digest, size, name):
    """Return PNG bytes for one verified image: the source bytes, or a lossless copy of a WebP."""
    from PIL import Image
    with _reading('IMAGE', 'A part image is missing, damaged or changed.', 'Restore the exact file and retry.'):
        with Path(path).open('rb') as stream:
            payload = stream.read(MAX_IMAGE_BYTES + 1)
        _need(len(payload) <= MAX_IMAGE_BYTES and hashlib.sha256(payload).hexdigest() == digest,
              'IMAGE', 'A part image differs from its recorded hash.', asset=name)
        with Image.open(io.BytesIO(payload), formats=['PNG', 'WEBP']) as image:
            _need(list(image.size) == list(size) and getattr(image, 'n_frames', 1) == 1, 'IMAGE',
                  'A part image must be one still picture of its recorded size.', asset=name)
            kind, pixels = image.format, image.convert('RGBA')
        if kind == 'PNG':
            _need(_valid_png_chunks(payload), 'IMAGE', 'A part image has invalid PNG chunks.', asset=name)
            return payload
        stream = io.BytesIO()
        pixels.save(stream, format='PNG')
        return stream.getvalue()


class Skeleton:
    """The setup pose: one bone and one slot per component, in Spine's Y-up pixels.

    The root bone is at the bottom center of the source canvas. A bone sits at its
    component's pivot and has no rotation, so a child's position is a pivot difference.
    """

    def __init__(self, root, manifest, losses):
        self.components = sorted(manifest['components'], key=lambda item: (item['z_index'], item['id']))
        _need(len(self.components) <= MAX_PARTS, 'LIMIT', 'The decomposition has too many components.', expected=MAX_PARTS)
        self.by_id = {item['id']: item for item in self.components}
        self.canvas = manifest['canvas']
        # Component IDs have no underscore, so the fallback name is always free.
        self.root = '_root' if 'root' in self.by_id else 'root'
        self.pivots, self.skin, self.images, self.bytes = {}, {}, {}, 0
        for item in self.components:
            x0, y0, x1, y1 = item['bbox']
            self.pivots[item['id']] = item['pivot'] or [(x0 + x1) / 2, (y0 + y1) / 2]
            self.show(item['id'], item['id'], root / item['asset']['path'], item['asset']['sha256'],
                      [x1 - x0, y1 - y0], [self.pivots[item['id']][0] - x0, self.pivots[item['id']][1] - y0])
        self.bones = [{'name': self.root}]
        children = {}
        for item in self.components:
            children.setdefault(item['parent_id'], []).append(item['id'])
        pending = children.get(None, [])[::-1]
        while pending:
            name = pending.pop()
            parent = self.by_id[name]['parent_id']
            x, y = self.pivots[name]
            px, py = self.pivots[parent] if parent else (self.canvas['width'] / 2, self.canvas['height'])
            self.bones.append({'name': name, 'parent': parent or self.root, 'x': _number(x - px), 'y': _number(py - y)})
            pending += children.get(name, [])[::-1]
        losses.add('component', len(self.components))
        losses.add('pivot', sum(item['pivot'] is None for item in self.components),
                   'No approved pivot, so the bone is at the center of the part.', 'approximated')
        losses.add('attachment-point', sum(len(item['attachments']) for item in self.components),
                   'Named attachment points are not exported.')
        losses.add('inferred-artwork', sum(bool(item['provenance'].get('reconstruction')) for item in self.components),
                   'Only observed pixels are exported, not reconstructed hidden artwork.')

    def show(self, component, name, path, digest, size, pivot):
        """Add an image to a slot, placed so that its own pivot lies on the bone."""
        self.images[name] = _picture(path, digest, size, name)
        self.bytes += len(self.images[name])
        _need(self.bytes <= MAX_TOTAL_BYTES, 'LIMIT', 'The part images exceed the export size limit.',
              expected=MAX_TOTAL_BYTES, observed=self.bytes)
        self.skin.setdefault(component, {})[name] = {
            'x': _number(size[0] / 2 - pivot[0]), 'y': _number(pivot[1] - size[1] / 2),
            'width': size[0], 'height': size[1]}

    def document(self, animations, events, fps):
        boxes = [item['bbox'] for item in self.components]
        left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
        right, bottom = max(box[2] for box in boxes), max(box[3] for box in boxes)
        head = {'hash': '', 'spine': SPINE_VERSION, 'x': _number(left - self.canvas['width'] / 2),
                'y': _number(self.canvas['height'] - bottom), 'width': right - left, 'height': bottom - top,
                'images': './images/'}
        if fps is not None:
            head['fps'] = fps
        document = {'skeleton': head, 'bones': self.bones,
                    'slots': [{'name': item['id'], 'bone': item['id'], 'attachment': item['id']} for item in self.components],
                    'skins': [{'name': 'default', 'attachments': self.skin}], 'events': events, 'animations': animations}
        head['hash'] = skeleton_hash(document)
        return document


def _load_production(project, character, clips, costume):
    """Return the verified bundle, the character, its costume ID and the clips to export."""
    with _reading('PROJECT', 'The production project is not valid.',
                  'Run production_contracts.py on it for the exact reason.'):
        from production_contracts import load_project
        bundle = load_project(project)
    actor = bundle['characters'].get(character)
    _need(actor is not None, 'CHARACTER', 'The project has no character with this id@version.')
    costumes = [item['id'] for item in actor['costumes']]
    costume = costumes[0] if costume is None else costume
    _need(costume in costumes, 'COSTUME', 'The character has no such costume.')
    available = {key: clip for key, clip in bundle['clips'].items() if clip['character'] == character}
    chosen = list(available) if clips is None else list(dict.fromkeys(clips))
    _need(chosen and all(key in available for key in chosen), 'CLIP',
          'Every chosen clip must be an id@version of this character, and there must be at least one.')
    _need(len(chosen) <= MAX_CLIPS and sum(available[key]['duration_frames'] for key in chosen) <= MAX_CLIP_FRAMES,
          'LIMIT', 'Too many clips or clip frames for one export; choose fewer with --clip.',
          expected=[MAX_CLIPS, MAX_CLIP_FRAMES])
    return bundle, actor, costume, {key: available[key] for key in chosen}


def _match_rest_pose(skeleton, actor):
    """Offsets and rotations only mean the same thing if both rest poses are the same."""
    parts = {part['id']: part for part in actor['components']}
    hint = 'Build the production character from this decomposition, with the same component IDs, parents and pivots.'
    for name, part in parts.items():
        own, parent = skeleton.by_id.get(name), part['parent']
        _need(own is not None and own['parent_id'] == parent, 'CHARACTER',
              'A character part is missing from the decomposition or has another parent.', asset=name, correction=hint)
        _need(own['pivot'] is not None, 'PIVOT', 'An animated part needs an approved pivot in the decomposition.', asset=name)
        if parent is not None:
            anchor, base = parts[parent]['anchors'][part['parent_anchor']], parts[parent]['pivot']
            _need(all(abs(anchor[i] + part['offset'][i] - base[i] - own['pivot'][i] + skeleton.pivots[parent][i]) <= TOLERANCE
                      for i in (0, 1)), 'CHARACTER', 'A character part rests at another position than in the decomposition.',
                  asset=name, correction=hint)
    order = [part['id'] for part in sorted(actor['components'], key=lambda part: part['z'])]
    _need(order == [item['id'] for item in skeleton.components if item['id'] in parts], 'CHARACTER',
          'The character draws its parts in another order than the decomposition.', correction=hint)
    return parts


class Animator:
    """Convert production clips; every key reproduces the clip's own evaluated frames."""

    def __init__(self, bundle, actor, costume, skeleton):
        self.actor, self.costume, self.skeleton = actor, costume, skeleton
        self.parts = _match_rest_pose(skeleton, actor)
        # Align the canvas-based setup pose with the actor origin in local Y-up pixels.
        base = next(part for part in self.parts.values() if part['parent'] is None)
        x, y = skeleton.pivots[base['id']]
        self.origin_x = base['offset'][0] - (x - skeleton.canvas['width'] / 2)
        self.origin_y = -base['offset'][1] - (skeleton.canvas['height'] - y)
        self.files, self.shown = bundle['root'], {}
        rate = bundle['project']['render']['fps']
        self.rate, self.fps = rate, rate['numerator'] / rate['denominator']

    def time(self, frame):
        # Rounding decimal seconds can shift a discrete key past its frame in a float32 reader.
        return frame * self.rate['denominator'] / self.rate['numerator']

    def picture(self, clip, name, drawing):
        """Return the attachment name of one drawing, adding its image on first use."""
        key = (name, drawing)
        record = self.parts[name]['drawings'][drawing]
        _need(record['viewpoint'] == clip['viewpoint'] and record['costume'] == self.costume, 'DRAWING',
              'A clip shows a drawing of another viewpoint or costume.', asset=name,
              correction='Choose the matching --costume, or leave this clip out.')
        if key not in self.shown:
            image, own = record['image'], self.skeleton.by_id[name]
            pivot = self.parts[name]['pivot']
            if image['sha256'] == own['asset']['sha256'] and all(
                    abs(own['pivot'][i] - own['bbox'][i] - pivot[i]) <= TOLERANCE for i in (0, 1)):
                self.shown[key] = name
            else:
                self.shown[key] = f'{name}/{drawing}'
                with _reading('DRAWING', 'A drawing ID is a reserved file name on Windows.', 'Rename the drawing.'):
                    portable_name(self.shown[key] + '.png')
                self.skeleton.show(name, self.shown[key], self.files / image['path'], image['sha256'], image['size'], pivot)
        return self.shown[key]

    def numeric(self, clip, track, convert, last):
        """Return keys for an offset or rotation track, cut at the last frame the clip evaluates."""
        from production_performance import evaluate_track
        keys = [(key['frame'], key['value']) for key in track['keys'] if key['frame'] <= last]
        if keys[-1][0] < last and track['keys'][-1]['frame'] > last:
            keys.append((last, evaluate_track(track, last)))
        stepped = track['interpolation'] == 'step'
        if last < clip['duration_frames'] and clip['completion'] == 'return-to-start' and keys[-1][1] != keys[0][1]:
            if keys[-1][0] < last:
                keys.append((last, keys[-1][1]))
            keys.append((clip['duration_frames'], keys[0][1]))
        if all(value == keys[0][1] for _, value in keys):
            keys = keys[:1]
        output = [{'time': self.time(frame), **convert(value)} for frame, value in keys]
        for index, (frame, _) in enumerate(keys[:-1]):
            if stepped or (frame == last and last < clip['duration_frames']):
                output[index]['curve'] = 'stepped'
        return output

    def slots(self, clip, tracks):
        """Return attachment timelines. Spine slots do not inherit visibility, so it is resolved here."""
        from production_performance import selected_drawing
        length = clip['duration_frames']

        def steps(track, default):
            values, keys = [], track['keys'] if track else [{'frame': 0, 'value': default}]
            for key, following in zip(keys, [*keys[1:], {'frame': length}]):
                values += [key['value']] * (min(following['frame'], length) - key['frame'])
            return values

        visible, timelines = {self.skeleton.root: [True] * length}, {}
        # Parents come first, including decomposition-only parents.
        for bone in self.skeleton.bones[1:]:
            name = bone['name']
            parent_visibility = visible[bone['parent']]
            part = self.parts.get(name)
            if part is None:
                visible[name] = parent_visibility
                drawings = [name] * length
            else:
                properties = tracks.get(name, {})
                own = steps(properties.get('visible'), part['visible'])
                visible[name] = [a and b for a, b in zip(own, parent_visibility)]
                with _reading('DRAWING', 'A part has no drawing for this clip and costume.', 'Choose another --costume or clip.'):
                    default = selected_drawing(part, clip['viewpoint'], self.costume, self.actor)
                drawings = steps(properties.get('drawing'), default)
            states = [drawing if shown else None for shown, drawing in zip(visible[name], drawings)]
            if clip['mode'] != 'loop' and clip['completion'] != 'hold':
                states.append(None if clip['completion'] == 'exit' else states[0])
            keys = [(frame, state) for frame, state in enumerate(states) if frame == 0 or state != states[frame - 1]]
            keys = [{'time': self.time(frame),
                     'name': self.picture(clip, name, state) if part is not None and state is not None else state}
                    for frame, state in keys]
            if len(keys) > 1 or keys[0]['name'] != name:
                timelines[name] = {'attachment': keys}
        return timelines

    def animation(self, clip):
        length = clip['duration_frames']
        last = length if clip['mode'] == 'loop' else length - 1
        tracks = {}
        for channel in ('body', 'face', 'gaze', 'mouth'):
            for name, properties in clip['tracks'].get(channel, {}).items():
                tracks.setdefault(name, {}).update(properties)
        bones = {}
        for name, properties in tracks.items():
            timelines = {
                # Production angles turn clockwise on screen; Spine angles turn counterclockwise.
                'rotate': ('rotation', 0, lambda value: {'value': _number(-value)}),
                'translate': ('offset', [0, 0], lambda value: {'x': _number(value[0]), 'y': _number(-value[1])})}
            for target, (source, rest, convert) in timelines.items():
                keys = self.numeric(clip, properties[source], convert, last) if source in properties else []
                if len(keys) > 1 or keys and properties[source]['keys'][0]['value'] != rest:
                    bones.setdefault(name, {})[target] = keys
        # Root motion is in world pixels, which the character scale does not multiply.
        scale = self.actor['relative_scale']
        path = clip['root'].get('offset', {'interpolation': 'linear', 'keys': [{'frame': 0, 'value': [0, 0]}]})
        root = self.numeric(dict(clip, completion='hold'), path,
                            lambda value: {'x': _number(self.origin_x + value[0] / scale),
                                           'y': _number(self.origin_y - value[1] / scale)}, length)
        if root[-1]['time'] < self.time(length):
            # A Spine animation ends at its last key, so the root always holds the clip's full length.
            root.append({**{key: root[-1][key] for key in ('x', 'y')}, 'time': self.time(length)})
        bones[self.skeleton.root] = {'translate': root}
        result = {'slots': self.slots(clip, tracks), 'bones': bones}
        if clip['events']:
            result['events'] = [{'time': self.time(event['frame']), 'name': event['id'], 'string': event['type']}
                                for event in sorted(clip['events'], key=lambda event: event['frame'])]
        return result


def _clip_losses(losses, animator, clips):
    values = list(clips.values())
    actor = animator.actor
    losses.add('clip', len(values))
    losses.add('static-component', len(animator.skeleton.components) - len(animator.parts),
               'These parts keep their local setup pose, follow their ancestors and hide when a clip exits.',
               'approximated')
    losses.add('unused-drawing', sum((name, drawing) not in animator.shown for name, part in animator.parts.items()
                                    for drawing in part['drawings']),
               'Only drawings shown by the exported clips are exported as production drawings.')
    losses.add('production-anchor', sum(len(part['anchors']) for part in animator.parts.values()),
               'Named production anchors are not exported as separate locations. Joint anchors inform bone placement.')
    losses.add('component-mask', sum(part.get('mask') is not None for part in actor['components']),
               'Raster masks are not applied, so the unmasked drawing shows. Bake the mask into the drawing first.')
    losses.add('full-frame-drawing', sum(len(clip['full_frames']) for clip in values),
               'Full-frame replacement artwork is not exported. The separate parts show instead.')
    losses.add('actor-scale', int(actor['relative_scale'] != 1),
               'The skeleton stays in source pixels, and root motion is divided by the scale. Scale the skeleton in the game.',
               'approximated')
    losses.add('loop-root-motion', sum(clip['mode'] == 'loop' and any(clip['displacement']) for clip in values),
               'The root returns to its start on every loop. Production adds the displacement of each cycle.', 'approximated')
    losses.add('playback-rules', len(values),
               'Spine animations do not store looping, completion, entry, exit or interruption rules. Set them in the game.')
    losses.add('event', sum(len(clip['events']) for clip in values))
    losses.add('event-binding', sum('component' in event or 'target' in event for clip in values for event in clip['events']),
               'Events keep their time, name and type, but not their part, anchor or target.')
    losses.add('contact', sum(len(clip['contacts']) for clip in values), 'Foot and hand contact intervals are not exported.')


def _check_output_parents(destination, inputs):
    # On case-insensitive volumes resolve() can preserve another spelling of an input.
    for parent in destination.parents:
        for item in inputs:
            try:
                overlaps = parent.samefile(item)
            except FileNotFoundError:
                continue
            _need(not overlaps, 'DESTINATION', 'The destination must be outside the source directories.')


def _publish(destination, files, inputs):
    """Write a complete sibling directory, then rename it without replacing anything."""
    from atomic_publish import _rename_no_replace
    stage = None
    try:
        _check_output_parents(destination, inputs)
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='.spine-', dir=destination.parent))
        # mkdtemp is private to this user; the published directory gets ordinary permissions.
        output = stage / 'output'
        for name, payload in files.items():
            (output / name).parent.mkdir(parents=True, exist_ok=True)
            (output / name).write_bytes(payload)
        _rename_no_replace(output, destination)
    except (OSError, RecursionError) as exc:
        raise _error('OUTPUT', 'The export could not be written; nothing was published.',
                     correction='Choose a new path on a writable local disk.') from exc
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def _encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _file(name, payload):
    return {'path': name, 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}


def export_spine(source, destination, project=None, character=None, clips=None, costume=None, require_approved=False):
    """Export one decomposition, and optionally the clips of a matching production character."""
    try:
        import PIL  # noqa: F401
    except ImportError as exc:
        raise _error('DEPENDENCY', 'Reading part images needs Pillow.',
                     correction='Install requirements-delivery.txt and retry.') from exc
    _need((project is None) == (character is None) and (project is not None or not clips and costume is None),
          'OPTIONS', 'Give --project and --character together; --clip and --costume need both.')
    try:
        target = Path(destination).absolute()
        _need(not os.path.lexists(target), 'DESTINATION', 'The destination already exists; choose a new path.')
        target = target.resolve()
        inputs = [Path(source).resolve()]
        if project is not None:
            folder = Path(project).resolve()
            inputs.append(folder.parent if folder.is_file() else folder)
        _need(not any(target.is_relative_to(item) or item.is_relative_to(target) for item in inputs), 'DESTINATION',
              'The destination must be outside the source directories.')
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, RigError):
            raise
        # Before Python 3.13, resolving a link loop raises RuntimeError.
        raise _error('PATH', 'A source or destination path cannot be used.') from exc
    losses, animations, events, production, animator = Losses(), {}, {}, None, None
    with _decomposition(source, require_approved) as (root, manifest, digest, extension_count):
        skeleton = Skeleton(root, manifest, losses)
        losses.add('decomposition-extension', extension_count,
                   'The exporter copies observed artwork without applying layer effects or exporting extension metadata.')
        nearest = skeleton.canvas['pixel_art']
        if project is not None:
            bundle, actor, costume, chosen = _load_production(project, character, clips, costume)
            nearest = nearest or bundle['project']['render']['resampling'] == 'nearest'
            animator = Animator(bundle, actor, costume, skeleton)
            records = []
            for key, clip in chosen.items():
                # Two versions of one clip need their full keys to stay apart.
                shared = sum(other['id'] == clip['id'] for other in chosen.values()) > 1
                name = key if shared else clip['id']
                animations[name] = animator.animation(clip)
                events.update((event['id'], {}) for event in clip['events'])
                records.append({'clip': key, 'animation': name, 'mode': clip['mode'],
                                'completion': clip['completion'], 'frames': clip['duration_frames']})
            _clip_losses(losses, animator, chosen)
            from production_contracts import asset_key
            production = {'project': asset_key(bundle['project']),
                          'project_sha256': bundle['project_sha256'], 'fixture': bundle['project']['fixture'],
                          'character': character, 'costume': costume, 'fps': dict(animator.rate), 'clips': records}
        origin = {'decomposition_sha256': digest, 'artwork_sha256': manifest['source']['sha256'],
                  'fixture': manifest['source']['fixture'], 'semantic_status': manifest['review']['status']}
    losses.add('nearest-filter', int(nearest),
               'Skeleton JSON has no filter setting. Set nearest filtering where the texture atlas is packed.')
    document = validate_skeleton(skeleton.document(animations, events, animator.fps if animator else None))
    files = {'skeleton.json': _encode(document),
             **{f'images/{name}.png': payload for name, payload in skeleton.images.items()}}
    records = [_file(name, payload) for name, payload in files.items()]
    report = validate_report({'schema_version': 1, 'kind': REPORT, 'id': manifest['character']['id'], 'version': VERSION,
                              'direction': 'export', 'format': FORMAT, 'source': origin, 'production': production,
                              'target': records[0], 'images': records[1:], 'features': losses.features})
    files['loss_report.json'] = _encode(report)
    _publish(target, files, inputs)
    return {'ok': True, 'format': FORMAT, 'bones': len(document['bones']), 'slots': len(document['slots']),
            'images': len(skeleton.images), 'animations': list(animations),
            'fixture': origin['fixture'] or (production is not None and production['fixture']),
            'semantic_status': origin['semantic_status'], 'skeleton_sha256': records[0]['sha256'],
            'not_preserved': sorted({item['feature'] for item in report['features'] if item['disposition'] != 'preserved'}),
            'integration_verified': False}


def _pose(root, manifest):
    """Spine 4.1 uses bottom-left coordinates and explicit image paths."""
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
    losses.extend(_extension_losses(root, manifest))
    return ({'skeleton': {'spine': '4.1', 'width': manifest['canvas']['width'], 'height': height},
             'bones': bones, 'slots': slots,
             'skins': [{'name': 'default', 'attachments': attachments}], 'animations': {}},
            {'losses': losses, 'scope': 'Observed setup pose only; animation and layer effects are not exported.'})


def _extension_losses(root, manifest):
    """Include annotation values replaced by generated metadata in the manifest."""
    from character_decomposition import _decode_json, _read_json_bytes
    from decomposition_spec import safe_path

    descriptor = manifest['annotation']
    payload = _read_json_bytes(safe_path(root, descriptor['path']))
    if hashlib.sha256(payload).hexdigest() != descriptor['sha256']:
        raise ValueError('source annotation changed during export')
    annotation = _decode_json(payload)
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
    return list(extensions.values())


def export_spine_json(source, destination):
    """Export the original Spine 4.1 setup pose and return its directory."""
    import atomic_publish
    from asset_contracts import sha
    from decomposition_package import _validated
    from decomposition_spec import safe_path

    source = Path(source).resolve()
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise ValueError('export requires a new destination outside the source tree')
    destination = destination.parent.resolve() / destination.name
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('export requires a new destination outside the source tree')
    manifest, _, _ = _validated(source)
    skeleton, losses = _pose(source, manifest)
    _check_output_parents(destination, [source])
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


class _SpineParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's diagnostic can include private paths and unknown arguments.
        raise _error('OPTIONS', 'Invalid command arguments. See --help for usage.')


def main(argv=None):
    parser = _SpineParser(description=__doc__)
    parser.add_argument('paths', nargs='*', metavar='PATH', help='Spine 4.1 only: source directory and new output directory.')
    parser.add_argument('--source', help='Decomposition run, or its exported package directory or ZIP.')
    parser.add_argument('--destination', help='New directory for skeleton.json, images/ and loss_report.json.')
    parser.add_argument('--project', help='Production project whose clips become animations.')
    parser.add_argument('--character', help='Character id@version in that project, built from this decomposition.')
    parser.add_argument('--clip', action='append', help='Clip id@version to export; repeat for more (default: all).')
    parser.add_argument('--costume', help="Costume ID (default: the character's first).")
    parser.add_argument('--require-approved', action='store_true', help='Refuse a decomposition without current approval.')
    try:
        args = parser.parse_args(argv)
        if args.paths:
            options = (args.source, args.destination, args.project, args.character, args.clip, args.costume)
            _need(len(args.paths) == 2 and all(value is None for value in options) and not args.require_approved,
                  'OPTIONS', 'Spine 4.1 requires exactly two positional paths and no export options.')
            with _reading('DECOMPOSITION', 'Could not export the Spine 4.1 setup pose.',
                          'Check the decomposition and choose a new, writable destination.'):
                export_spine_json(*args.paths)
            return 0
        _need(args.source is not None and args.destination is not None, 'OPTIONS',
              'Give both --source and --destination for Spine 4.2.')
        result = export_spine(args.source, args.destination, args.project, args.character, args.clip, args.costume,
                              args.require_approved)
    except RigError as exc:
        print(json.dumps({'ok': False, 'error': exc.report}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
