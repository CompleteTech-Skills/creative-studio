"""Compile a deliberately small plain-English Scene3D edit language.

Grammar (one clause per line, or clauses joined by ``and then``)::

    rename <node id or exact name> to <new name>
    move <node id or exact name> <signed number> meters along <x|y|z|east|west|up|down|north|south>
    set <node id or exact name> visible|hidden

Use matching single or double quotes for names with spaces. Names are exact. Ambiguous names and every unrecognized clause are errors.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

from rig_errors import RigError
from scene3d_contracts import load_project
from scene3d_edit import apply_commands
from scene3d_graph import SceneGraph, require
from scene3d_prefabs import PrefabLibrary

_CLAUSE = re.compile(r"\s+and\s+then\s+|\r?\n+")
_MOVE = re.compile(r"move\s+(.+?)\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+meters?\s+along\s+(x|y|z|east|west|up|down|north|south)\s*\Z", re.I)
_RENAME = re.compile(r"rename\s+(.+?)\s+to\s+(.+?)\s*\Z", re.I)
_VISIBILITY = re.compile(r"set\s+(.+?)\s+(visible|hidden)\s*\Z", re.I)
_AXIS = {'x': (0, 1), 'east': (0, 1), 'west': (0, -1),
         'y': (1, 1), 'up': (1, 1), 'down': (1, -1),
         'z': (2, 1), 'north': (2, 1), 'south': (2, -1)}


def _unquote(value):
    value = value.strip()
    if value.startswith(('\"', "'")):
        require(len(value) >= 2 and value[-1] == value[0], 'Quoted names must use matching quotes.', 'SCENE3D_LANGUAGE')
        if value[0] == '\"':
            try:
                decoded = json.loads(value)
            except (ValueError, TypeError) as exc:
                raise RigError('SCENE3D_LANGUAGE', 'Invalid quoted name.', stage='scene3d-language') from exc
            require(isinstance(decoded, str), 'A quoted name must be text.', 'SCENE3D_LANGUAGE')
            return decoded
        return value[1:-1]
    return value


def _resolve(graph, selector):
    selector = _unquote(selector)
    require(bool(selector), 'A node selector is required.', 'SCENE3D_LANGUAGE')
    nodes = graph.document()['nodes']
    by_id = {node['id']: node for node in nodes}
    if selector in by_id:
        return selector
    matches = [node['id'] for node in nodes if node['name'] == selector]
    require(bool(matches), 'No exact node identifier or name matches: ' + selector, 'SCENE3D_LANGUAGE_TARGET')
    require(len(matches) == 1,
            'Ambiguous node name ' + selector + '; candidates: ' + ', '.join(sorted(matches)), 'SCENE3D_LANGUAGE_AMBIGUOUS')
    return matches[0]


def compile_description(description, graph):
    """Compile text against *graph*, returning an immutable revision-bound preview."""
    require(isinstance(description, str) and description.strip(), 'Description must be nonempty text.', 'SCENE3D_LANGUAGE')
    base_revision, base_digest = graph.revision, graph.digest
    staged = SceneGraph(graph.document(), external_references=graph._references,
                        asset_bounds=graph._asset_bounds, animation_documents=graph._animation_documents,
                        animation_payloads=graph._animation_payloads)
    commands = []
    clauses = [part.strip() for part in _CLAUSE.split(description.strip()) if part.strip()]
    require(0 < len(clauses) <= 256, 'Provide between 1 and 256 edit clauses.', 'SCENE3D_LANGUAGE')
    for clause in clauses:
        match = _RENAME.fullmatch(clause)
        if match:
            identifier, name = _resolve(staged, match.group(1)), _unquote(match.group(2))
            require(bool(name), 'A replacement name is required.', 'SCENE3D_LANGUAGE')
            params = {'identifier': identifier, 'name': name}
            staged.rename(identifier, name)
            commands.append({'operation': 'rename', 'parameters': params})
            continue
        match = _VISIBILITY.fullmatch(clause)
        if match:
            identifier, visible = _resolve(staged, match.group(1)), match.group(2).lower() == 'visible'
            staged._editable(identifier)
            params = {'identifier': identifier, 'visible': visible}
            staged.set_node_flags(identifier, visible=visible)
            commands.append({'operation': 'node-flags', 'parameters': params})
            continue
        match = _MOVE.fullmatch(clause)
        if match:
            identifier = _resolve(staged, match.group(1))
            try:
                distance = float(match.group(2))
            except (ValueError, OverflowError):
                distance = float('nan')
            require(math.isfinite(distance), 'Move distance must be finite.', 'SCENE3D_LANGUAGE')
            axis, sign = _AXIS[match.group(3).lower()]
            matrix = [row[:] for row in staged.transform(identifier, space='world')]
            matrix[axis][3] += distance * sign
            params = {'identifier': identifier, 'transform': matrix, 'space': 'world'}
            staged.set_transform(identifier, matrix, space='world')
            commands.append({'operation': 'transform', 'parameters': params})
            continue
        raise RigError('SCENE3D_LANGUAGE_UNSUPPORTED', 'Unsupported clause; no edit was guessed: ' + clause,
                       stage='scene3d-language')
    return {'schema_version': 1, 'source_revision': base_revision, 'source_digest': base_digest,
            'description': description,
            'commands': {'schema_version': 1, 'commands': commands}, 'summary': f'{len(commands)} edit(s) previewed'}


def apply_preview(graph, library, preview):
    """Apply a compiled preview only to the unchanged source revision."""
    require(isinstance(preview, dict) and preview.get('schema_version') == 1,
            'Expected a version-one language preview.', 'SCENE3D_LANGUAGE_PREVIEW')
    require(graph.revision == preview.get('source_revision') and graph.digest == preview.get('source_digest'),
            'The source scene changed after this preview was compiled.', 'SCENE3D_STALE_PREVIEW')
    expected = compile_description(preview.get('description'), graph)
    require(expected['commands'] == preview.get('commands'),
            'Preview commands do not match the compiled description.', 'SCENE3D_LANGUAGE_PREVIEW')
    return apply_commands(graph, library, preview['commands'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('description', help='Plain-English clauses using the grammar above')
    parser.add_argument('--project', required=True, type=Path, help='Existing Scene3D project directory')
    parser.add_argument('--scene', required=True, help='Exact project-relative scene manifest')
    args = parser.parse_args(argv)
    bundle = load_project(args.project)
    graph = SceneGraph.from_bundle(bundle, args.scene, source_root=args.project)
    preview = compile_description(args.description, graph)
    print(json.dumps(preview, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RigError, OSError, UnicodeError) as exc:
        report = exc.report if isinstance(exc, RigError) else dict(code='SCENE3D_IO', stage='scene3d-language', message=str(exc))
        print(json.dumps(dict(ok=False, error=report), ensure_ascii=True), file=sys.stderr)
        raise SystemExit(2)
