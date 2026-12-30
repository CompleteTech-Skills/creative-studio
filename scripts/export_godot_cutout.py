#!/usr/bin/env python3
"""Export a verified decomposition as a Godot 4 cutout scene.

The scene uses the source canvas's top-left origin, matching Godot's Y-down
2D coordinates. Missing pivots use the center of the observed crop.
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


def _number(value):
    """Format a finite coordinate as a stable Godot numeric literal."""
    value = float(value)
    if not (float('-inf') < value < float('inf')):
        raise ValueError('nonfinite scene coordinate')
    if value == 0:
        return '0'
    return str(int(value)) if value.is_integer() else repr(value)


def _scene(manifest):
    components = manifest['components']
    by_id = {part['id']: part for part in components}
    if len(by_id) != len(components):
        raise ValueError('duplicate component id')

    # Emit parents before children, while checking references and cycles.
    ordered_bones, visiting, emitted = [], set(), set()

    def visit(ident):
        if ident in emitted:
            return
        if ident in visiting:
            raise ValueError('component hierarchy contains a cycle')
        visiting.add(ident)
        parent = by_id[ident]['parent_id']
        if parent is not None:
            if parent not in by_id:
                raise ValueError('missing parent: ' + parent)
            visit(parent)
        visiting.remove(ident)
        emitted.add(ident)
        ordered_bones.append(ident)

    for part in components:
        visit(part['id'])

    root_name = 'root'
    while root_name in by_id:
        root_name += '-root'
    pivots, fallback = {}, []
    for part in components:
        pivot = part['pivot']
        if pivot is None:
            x0, y0, x1, y1 = part['bbox']
            pivot = [(x0 + x1) / 2, (y0 + y1) / 2]
            fallback.append(part['id'])
        pivots[part['id']] = pivot

    lines = [f'[gd_scene load_steps={len(components) + 1} format=3]', '']
    for index, part in enumerate(components, 1):
        lines.append(f'[ext_resource type="Texture2D" path="res://images/{part["id"]}.png" id="texture_{index}"]')
    lines.extend([
        '', '[node name="Skeleton2D" type="Skeleton2D"]', '',
        f'[node name="{root_name}" type="Bone2D" parent="."]', '',
    ])
    for ident in ordered_bones:
        part = by_id[ident]
        pivot_x, pivot_y = pivots[ident]
        parent_id = part['parent_id']
        parent_x, parent_y = pivots[parent_id] if parent_id is not None else (0, 0)
        if parent_id is None:
            node_parent = root_name
        else:
            node_parent = (parent_id if by_id[parent_id]['parent_id'] is None
                           else f'{by_id[parent_id]["parent_id"]}/{parent_id}')
        lines.extend([
            f'[node name="{ident}" type="Bone2D" parent="{node_parent}"]',
            f'position = Vector2({_number(pivot_x - parent_x)}, {_number(pivot_y - parent_y)})',
            '',
        ])

    # Sprite z indices are absolute ranks, so branch depth cannot change the
    # source's total order. Sorting by id breaks ties deterministically.
    draw_order = sorted(components, key=lambda part: (part['z_index'], part['id']))
    texture_ids = {part['id']: f'texture_{index}' for index, part in enumerate(components, 1)}
    for rank, part in enumerate(draw_order):
        ident = part['id']
        x0, y0, x1, y1 = part['bbox']
        pivot_x, pivot_y = pivots[ident]
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        lines.extend([
            f'[node name="{ident}_sprite" type="Sprite2D" parent="{ident}"]',
            f'texture = ExtResource("{texture_ids[ident]}")',
            f'position = Vector2({_number(center_x - pivot_x)}, {_number(center_y - pivot_y)})',
            f'z_index = {rank}',
            'z_as_relative = false',
            '',
        ])
    return '\n'.join(lines), fallback


def export_godot_cutout(source, destination):
    """Validate and export a .tscn scene and observed images to a new directory."""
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
    scene, fallback = _scene(manifest)

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.godot-cutout-export-', dir=destination.parent))
    try:
        (stage / 'images').mkdir()
        for part in manifest['components']:
            asset = safe_path(source, part['asset']['path'])
            target = stage / 'images' / (part['id'] + '.png')
            shutil.copyfile(asset, target)
            if sha(target) != part['asset']['sha256']:
                raise ValueError('component image changed during export: ' + part['id'])
        (stage / 'cutout.tscn').write_text(scene, encoding='utf-8', newline='\n')
        if fallback:
            report = {'fallback_pivots': [
                {'component': ident, 'kind': 'crop-center',
                 'detail': 'No authored pivot was present; the visible crop center was used.'}
                for ident in fallback]}
            (stage / 'pivot_fallbacks.json').write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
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
    export_godot_cutout(args.source, args.destination)


if __name__ == '__main__':
    main()
