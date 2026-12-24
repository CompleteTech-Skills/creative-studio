# Geometry Nodes contracts

`scripts/geonodes_contracts.py` defines three strict JSON documents for procedural
Blender geometry. They are data only: validating one never imports `bpy`, starts a
process or evaluates code. Compiling a graph in Blender is separate work
([#583](https://github.com/CompleteTech-Skills/creative-studio/issues/583)).

```bash
python scripts/geonodes.py capabilities
python scripts/geonodes.py capabilities --verify-catalog   # needs Blender 4.5
python scripts/geonodes.py validate --file examples/geonodes/displaced-grid.graph.json
python -m unittest discover -s tests -p 'test_rig_geonodes_contracts.py' -v
```

`capabilities` exits 0 with or without Blender. It reads `HATCH_BLENDER`, then `PATH`.
Validation needs `requirements-rig.txt`; `capabilities` needs only Python.

## Documents

| Kind | Holds | Checked beyond the schema |
| --- | --- | --- |
| `geonodes-graph` | nodes, links, group inputs and outputs, seed, budgets | allowlist, properties, socket indices and types, cycles, one link per single input, interface order |
| `geonodes-preset` | one graph and its `float`, `int`, `vec3` and `enum` sliders | bindings, slider range inside the group input's range, the graph each enum option gives |
| `geonodes-build` | graph SHA-256, Blender version, realized counts, `.blend` and `.glb` hashes | counts inside the budgets, portable paths, optional match with a supplied graph |

`resolve_preset(preset, values, seed=...)` returns the validated graph for chosen
slider values. `graph_sha256(graph)` hashes the normalized graph, so `1` and `1.0`
in a float socket give the same digest. A build receipt's file hashes and counts are
claims until the builder checks the actual files.

## Graph rules

- A link is `{"from": {"node", "socket"}, "to": {"node", "socket"}}`. Socket numbers
  are positions in Blender's own `node.outputs` and `node.inputs`, hidden sockets
  included. A link or literal on a socket that the node's properties hide is rejected.
- Three node IDs are reserved: `group_input`, `group_output` and `graph_seed`. The
  last has one integer output, the graph's `seed`; link it wherever a node takes a seed.
- Omitted properties take the initial values recorded in the catalog. A compiler must
  set every property explicitly rather than rely on Blender's own defaults.
- Rotation literals are XYZ Euler angles in radians. Coordinates in a graph are
  Blender's Z-up meters; conversion to the canonical Y-up basis happens once, on export.
- String literals exist only for attribute names.
- Limits: 256 nodes, 1,024 links, 2 MiB per document. Budget ceilings are the mesh
  export contract's one million vertices and two million triangles.

## The allowlist

`NODES` lists 85 node types with their sockets and permitted property values for
Blender 4.5 (`"catalog": "blender-4.5"`). Anything else is rejected: script, group,
image, environment, file-import, object, collection, font, bake and simulation nodes
among them. It includes seven `ShaderNode*` math nodes besides the textures, because
Geometry Nodes has no other scalar or vector arithmetic. Curve-widget nodes such as
Float Curve are not listed, since their control points need a contract of their own.

The catalog was written from the Blender 4.5.3 node declarations. The `blender` job in
`rig-3d.yml` runs `--verify-catalog`, which creates every listed node in real Blender
4.5.3 and compares each socket's position, identifier, type and visibility for every
combination of listed property values.

## Not covered

A valid graph can still be a poor or empty model. The contract does not tell fields
from single values, estimate how much geometry a graph will make, or judge the result.
The compiler must enforce the budgets on the evaluated mesh and set its own timeout.
