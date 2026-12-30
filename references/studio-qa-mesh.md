# Local mesh rubric evaluation

`studio_qa_mesh.py` measures the 3D rules in a version 1 Studio QA rubric against a supplied native rig asset. It validates the rubric with `studio_qa_contracts.validate_rubric` and reports each rule separately with its identifier, result, measurement, threshold, affected mesh identifiers, and evidence limitations. Rule IDs must be unique. A failed or unavailable measurement is not a pass.

## Rules and measurements

The rubric uses `kind: "studio-qa-rubric"`, `schema_version: 1`, an `evidence_scope`, and a nonempty `rules` array. The mesh evaluator supports these 3D rules:

| Rule | Threshold | Evidence |
| --- | --- | --- |
| `manifold_watertight` | `{"required": true}` | Reuses `model3d_topology.topology_report` to detect boundary, nonmanifold and inconsistent edges and degenerate faces. A closed box can pass; an open shell cannot. The topology report does not prove the absence of all surface intersections. |
| `texel_density` | `{"min": ..., "max": ..., "unit": "pixels_per_meter"}` | Reuses `uv_diagnostics.inspect_uvs`. Explicit positive texture width and height are required; without them, density is unavailable. Missing `TEXCOORD_0` is reported as missing evidence. |
| `bone_weight_norm` | `{"max_error": ...}` | Measures the largest absolute deviation of each supplied vertex's skin-weight sum from 1. Missing skin data is reported as unavailable. |
| `aabb_scale_m` | `{"min": ..., "max": ..., "unit": "meters"}` | Measures world-space axis-aligned bounds and their scale in meters. Geometry coordinates must be in meters; the evaluator does not infer a unit conversion. |

Threshold equality passes: values at either inclusive `min`/`max` bound meet the rule; weight normalization passes when its measured error equals `max_error`. Results identify missing skin, UVs, or texture resolution so a rubric cannot silently pass on absent evidence. Mixed rubrics retain non-mesh rules in the report as unavailable for this evaluator rather than claiming that they were checked.

## Evaluating a local rig

The command accepts a local validated rig asset directory containing `rig.json`, followed by a rubric JSON file. Pass the actual texture dimensions for any density rule and optionally choose an output report path:

```bash
python scripts/studio_qa_mesh.py assets/character-rig rubric.json \
  --texture-width 2048 --texture-height 2048 \
  --output mesh-qa-report.json
```

The Python API accepts a `Mesh` or `Geometry`, rubric document, optional skin data, and optional texture dimensions:

```python
from rig_models import load_rig
from studio_qa_mesh import evaluate_mesh

model = load_rig("assets/character-rig")
report = evaluate_mesh(
    model.geometry,
    rubric_document,  # parsed version 1 studio-qa-rubric JSON document
    skin=skin_data,
    texture_dimensions=(2048, 2048),
)
```

Pass texture dimensions explicitly for density rules. The evaluator does not alter or repair input geometry. The command and API operate locally and need no network or provider access.

3D dependencies are loaded only when mesh evaluation runs. Importing or using the atlas measurement path must not import NumPy; Pillow-only atlas checks remain usable in a lightweight environment. Install the repository's 3D requirements only for the mesh workflow.

## Evidence boundary

The report establishes quantitative measurements on the supplied local geometry and named thresholds only. It does not establish material appearance, render quality, artistic acceptance, application integration, or owner approval. `fixture_gate` results demonstrate gate behavior; `production_visual_review` still requires the separate persisted visual review described in [the general QA rubric](qa-rubric.md). A passing mesh rubric also does not establish watertightness beyond the findings exposed by the topology report or prove that the mesh has no self-intersections.
