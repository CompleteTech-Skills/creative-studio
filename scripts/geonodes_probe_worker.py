"""Trusted Blender-side check of the node catalog. Run through geonodes.py.

It creates each allowlisted node in an empty tree and compares the real sockets
with the catalog for every combination of the listed property values. It opens no
file, evaluates no graph and writes only the report path that it is given.
"""
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geonodes_contracts import CATALOG, NODES, socket_state

SOCKETS = {'GEOMETRY': 'geometry', 'VALUE': 'float', 'INT': 'int', 'BOOLEAN': 'boolean', 'VECTOR': 'vector',
           'ROTATION': 'rotation', 'RGBA': 'color', 'STRING': 'string', 'MATRIX': 'matrix'}


def observed(sockets):
    return tuple((socket.identifier, SOCKETS.get(socket.type, socket.type) if socket.enabled else None,
                  socket.is_multi_input) for socket in sockets)


def check(tree, bl_idname):
    """Return (combinations checked, first differences) for one node type."""
    node = tree.nodes.new(bl_idname)
    properties = NODES[bl_idname].properties
    differences = [dict(node=bl_idname, property=name, catalog=default, blender=getattr(node, name))
                   for name, (_, default) in properties.items() if getattr(node, name) != default]
    count = 0
    for values in itertools.product(*(allowed for allowed, _ in properties.values())):
        chosen = dict(zip(properties, values))
        for name, value in chosen.items():
            setattr(node, name, value)
        for side, expected in zip(('inputs', 'outputs'), socket_state(bl_idname, chosen)):
            actual = observed(getattr(node, side))
            if actual != expected and len(differences) < 4:
                differences.append(dict(node=bl_idname, side=side, properties=chosen, catalog=expected, blender=actual))
        count += 1
    tree.nodes.remove(node)
    return count, differences


def main(report):
    import bpy
    tree = bpy.data.node_groups.new('catalog-probe', 'GeometryNodeTree')
    count, differences = 0, []
    for bl_idname in NODES:
        try:
            checked, found = check(tree, bl_idname)
        except (AttributeError, RuntimeError, TypeError) as exc:    # Unknown node, property or enum value.
            checked, found = 0, [dict(node=bl_idname, error=str(exc)[:500])]
        count += checked
        differences += found
    Path(report).write_text(json.dumps(dict(
        ok=not differences, catalog=CATALOG, blender_version='.'.join(map(str, bpy.app.version)),
        node_types=len(NODES), combinations=count, differences=differences), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--') + 1])
