#!/usr/bin/env python3
"""Export a verified decomposition as a Spine 4.1 setup pose.

Coordinates use the source canvas's bottom-left corner as the origin. Missing
pivots fall back to the center of the visible crop and are listed as losses.
Only observed component images are exported, without animation or effects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from asset_contracts import sha
import atomic_publish
from decomposition_package import _validated
from decomposition_spec import safe_path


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


def export_spine_json(source, destination):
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
    args = parser.parse_args()
    export_spine_json(args.source, args.destination)


if __name__ == '__main__':
    main()
