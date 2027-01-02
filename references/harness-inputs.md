# Harness Input Contracts and CLI

`scripts/harness.py` exposes deterministic discovery and offline validation for the `pcb-assembly-spec` and `wire-harness-spec` v1 contracts defined in `scripts/harness_contracts.py`. Validation delegates directly to `validate_contract` and `validate_pair` so the contract module remains the single validation owner.

## Commands

Discover supported contracts, commands, limits and unimplemented stages (uses only the Python standard library; no numeric, CAD, rendering or `jsonschema` packages are required):

```bash
python scripts/harness.py capabilities
```

Validate a standalone PCB assembly document (`requires` `jsonschema` from `requirements-rig.txt`):

```bash
python scripts/harness.py validate --file <board.json>
```

Validate a standalone wire harness document (local schema, range, bend-radius, distinct-endpoint and guide checks only):

```bash
python scripts/harness.py validate --file <harness.json>
```

Validate a wire harness document together with its matching board inventory (adds connector reference, pin reference and unique pin assignment checks via `validate_pair`):

```bash
python scripts/harness.py validate --file <harness.json> --boards <board.json>
```

## Input bounds and error reporting

- Each input must be a regular file no larger than `4,194,304` bytes (4 MiB).
- JSON decoding is strict: duplicate object keys, non-finite numbers (`NaN`, `Infinity`) and nesting deeper than 64 containers are rejected.
- Results and errors are emitted as deterministic JSON with sorted keys and JSON Pointer field locations (such as `/connectors/0/board_id` or `/wires/1/from`) instead of absolute file paths.
- Validation never builds geometry, certifies physical clearance, modifies shared schema registration or makes network calls.

## Reported checks

| Mode | `contract` | `board_references` | `connector_and_pin_references` | `unique_pin_assignments` | `geometry_built` | `physical_clearance_checked` |
| --- | --- | --- | --- | --- | --- | --- |
| PCB standalone | `true` | `true` | `false` | `false` | `false` | `false` |
| Harness standalone | `true` | `false` | `false` | `false` | `false` | `false` |
| Harness with `--boards` | `true` | `true` | `true` | `true` | `false` | `false` |

## Two-connector example

Board inventory (`board.json`):

```json
{
  "schema_version": 1,
  "kind": "pcb-assembly-spec",
  "coordinate_system": "canonical_world_m:+Y_up,+Z_forward",
  "boards": [
    {
      "id": "main",
      "outline_local_m": [[0, 0], [0.1, 0], [0.1, 0.08], [0, 0.08]],
      "thickness_m": 0.0016,
      "mounting_holes": [
        {"id": "h1", "position_local_m": [0.005, 0.005], "diameter_m": 0.003}
      ],
      "components": [
        {"id": "u1", "footprint_local_m": [0.01, 0.01], "height_min_m": 0.001, "height_max_m": 0.008}
      ]
    }
  ],
  "connectors": [
    {
      "id": "j1",
      "board_id": "main",
      "pose": {"translation_world_m": [0.02, 0.02, 0], "rotation_xyzw": [0, 0, 0, 1]},
      "pins": [{"id": "1"}, {"id": "2"}]
    },
    {
      "id": "j2",
      "board_id": "main",
      "pose": {"translation_world_m": [0.08, 0.02, 0], "rotation_xyzw": [0, 0, 0, 1]},
      "pins": [{"id": "1"}, {"id": "2"}]
    }
  ],
  "heat_sinks": [
    {
      "id": "hs1",
      "board_id": "main",
      "width_m": 0.02,
      "length_m": 0.015,
      "base_thickness_m": 0.002,
      "fin_height_m": 0.01,
      "fin_thickness_m": 0.001,
      "fin_count": 8
    }
  ]
}
```

Matching wire harness (`harness.json`):

```json
{
  "schema_version": 1,
  "kind": "wire-harness-spec",
  "wires": [
    {
      "id": "w1",
      "from": {"connector_id": "j1", "pin_id": "1"},
      "to": {"connector_id": "j2", "pin_id": "1"},
      "awg": 22,
      "outer_diameter_m": 0.001,
      "bend_radius_m": 0.004,
      "slack_factor": 1.1,
      "color": "red",
      "guides": []
    },
    {
      "id": "w2",
      "from": {"connector_id": "j1", "pin_id": "2"},
      "to": {"connector_id": "j2", "pin_id": "2"},
      "awg": 30,
      "outer_diameter_m": 0.0005,
      "bend_radius_m": 0.002,
      "slack_factor": 1.0,
      "color": "black",
      "guides": []
    }
  ]
}
```
