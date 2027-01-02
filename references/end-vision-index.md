# End-vision entry points

Run commands from the repository root. For the complete index, use the tested
Python 3.12 environment. Python 3.10+ supports ordinary 2D work; Python 3.11+
is required for `requirements-rig.txt` and the test environment that includes it.
These are bounded offline entry points, not a single Studio application. The
`scripts/studio.py` dispatcher provides a shared command index for the existing
2D, production, rig, Model3D, interchange and doctor entry points. Its
capabilities output also identifies the CAD, Geometry Nodes and bridge commands
as unavailable where their entry scripts are absent. The underlying interfaces
below retain separate inputs and ownership. [Setup](../docs/setup.md)
lists environments; `requirements-rig.txt` supplies NumPy, jsonschema and other
rig dependencies, while Pillow is included in `requirements-rig-test.txt`.
Blender, FreeCAD, OpenSCAD, USD tools, engine applications and browser tooling
are separate optional installations; discovery does not install or exercise them.

## Studio and review

[studio.py](../scripts/studio.py) provides `capabilities` discovery and forwards
`doctor` arguments to [studio_doctor.py](../scripts/studio_doctor.py), which
probes local dependencies only. Use `python scripts/studio.py doctor --help`
for doctor options. [doctor.py](../scripts/doctor.py) also checks filesystem
behavior. The dispatcher leaves the [hatch.py](../scripts/hatch.py) 2D
workflow unchanged.

Both `capabilities` commands list available operations. Use `doctor --json`
to get the dependency inventory.

```sh
python scripts/studio.py capabilities
python scripts/studio.py doctor --json
python scripts/studio_qa.py capabilities
```

[studio_qa.py](../scripts/studio_qa.py) validates rubrics and evaluates finished
sprite sheets with `atlas`. It checks supported rules against read-only pixel
measurements from [studio_qa_runner.py](../scripts/studio_qa_runner.py).
Add `--profile profile.json` to use a custom layout.

```sh
python scripts/studio_qa.py atlas --atlas sheet.png --rubric rubric.json
```

Atlas evaluation reports
the rubric's `evidence_scope` (`fixture_gate` or `production_visual_review`) and
never grants visual approval. [review_ui.py](../scripts/review_ui.py) builds an
offline review workspace for an existing run without performing or granting
review. See [extraction and review](extraction-and-review.md). The
[dependency graph](3d-foundations.md#project-dependency-graphs) and
[artifact cache](studio-artifact-cache.md) are independent utilities.

## OpenCAD and CAD kinematics

[opencad_contracts.py](../scripts/opencad_contracts.py) validates build
receipts using jsonschema; it does not open declared files, run a CAD backend,
or verify their hashes. [opencad_gears.py](../scripts/opencad_gears.py)
calculates sampled planar gear profiles offline; it does not certify manufacture
or interference. Other focused modules include sheet metal, lattice, threads,
and DXF slicing. [cad_kinematics_contracts.py](../scripts/cad_kinematics_contracts.py)
validates linkage declarations; [cad_kinematics_couplers.py](../scripts/cad_kinematics_couplers.py)
contains analytical four-bar geometry, not a full CAD simulation.

```sh
python -c "import sys; sys.path.insert(0, 'scripts'); from opencad_gears import spur_pair; print(spur_pair(0.001, 20, 40)['center_distance_m'])"
```

The result is a 0.03 meter center distance. Source CAD basis and units must be
explicit in build receipts; conversion to canonical coordinates is not implicit.
[Model3D contracts](model3d-contracts.md) describe the adjacent asset boundary.

## Geometry Nodes

[geonodes_contracts.py](../scripts/geonodes_contracts.py) validates a data-only
graph with fixed cube, transform and join node configurations. It checks graph
and socket semantics and declared budgets; it does not run Blender or prove
execution stays within those budgets. [geonodes_presets_scatter.py](../scripts/geonodes_presets_scatter.py)
computes reference placements and [geonodes_sweep.py](../scripts/geonodes_sweep.py)
plans parameter sweeps and contact sheets, independently of graph execution.

```sh
python -c "import sys; sys.path.insert(0, 'scripts'); from geonodes_contracts import validate_graph; g = dict(schema_version=1, kind='geonodes-graph', seed=0, max_vertices=100, max_triangles=100, max_instances=100, nodes=[dict(id='cube', bl_idname='GeometryNodeMeshCube')], links=[], group_inputs=[], group_outputs=[dict(id='mesh', node='cube', socket=0, type='geometry')]); print(validate_graph(g)['kind'])"
```

Validation requires jsonschema from `requirements-rig.txt`. For actual scene
ownership and evaluation see [Scene3D](scene3d-service.md).

## Interchange, VRM and BVH

[interop.py](../scripts/interop.py) provides offline `capabilities` and
`validate --file FILE` for a USD export request. Validation needs jsonschema;
it does not export USD. Discovery checks for `pxr`, `pygltflib`,
`io_scene_vrm`, `usdchecker` and Blender, without proving Blender USD support.
`HATCH_BLENDER` can specify the Blender executable. VRM helpers such as
[vrm_humanoid.py](../scripts/vrm_humanoid.py) resolve a supplied template and
exported node hierarchy; this is not a complete VRM export or application test.
[rig_bvh.py](../scripts/rig_bvh.py) reads BVH with an explicit source unit and
basis, but does not resample or convert it to a native rig/clip. Native rig
import and export are documented in [3D rigging](3d-rigging.md).

```sh
python scripts/interop.py capabilities
python -c "import sys; sys.path.insert(0, 'scripts'); from interop_contracts import validate_usd_export_spec; validate_usd_export_spec(dict(schema_version=1, kind='usd-export-spec', format='usda', upAxis='Y', metersPerUnit=1, material_mode='UsdPreviewSurface')); print('valid request')"
```

## Sprite bridge

[rig_2d_bridge.py](../scripts/rig_2d_bridge.py) actually renders native rig
triangles on the CPU and imports selected frames into an existing 2D run; the
[bridge guide](rig-2d-bridge.md) gives the required rig, profile, hashes and
review steps. The rendering uses base colors and fixed lighting, not full
texture or PBR shading. Separately, [bridge_2d3d_contracts.py](../scripts/bridge_2d3d_contracts.py)
validates projection requests without rendering, and
[bridge_2d3d_turntable.py](../scripts/bridge_2d3d_turntable.py) calculates
framing without evaluating a pose or rendering. Pillow-backed
[bridge_2d3d_pixelart.py](../scripts/bridge_2d3d_pixelart.py) processes frames.

```sh
python -c "import sys; sys.path.insert(0, 'scripts'); from bridge_2d3d_turntable import frame_turntable; print(len(frame_turntable([[(0, 0, 0), (1, 1, 1)]], directions=4)['views']))"
```

This computes four views only. Actual imports retain the 2D profile, atlas,
source and review gates; neither a valid contract nor a render is artistic approval.

## Other focused workflows

- **Facial rig:** [rig_facial.py](../scripts/rig_facial.py) provides expressions,
  gaze and controls on a compatible native rig; available anatomy and results
  depend on that rig. See [3D rigging](3d-rigging.md).
- **LookDev and OCIO:** [lookdev_styles.py](../scripts/lookdev_styles.py) maps
  styles to materials; [LookDev styles](lookdev-styles.md) describes execution
  and optional Blender/OCIO requirements. Validation is not a rendered look.
- **Vector SVG:** [vector_svg.py](../scripts/vector_svg.py) inspects and
  rasterizes a supported subset with Pillow; unsupported features are documented
  in the [SVG guide](vector-svg.md).
- **Game engines:** [export_game_3d.py](../scripts/export_game_3d.py) writes a
  sidecar for a native rig and GLB for Godot 4, Unity or Unreal. It does not
  modify the GLB or prove engine import or humanoid configuration. See
  [3D rigging](3d-rigging.md).

Runnable offline discovery and focused fixture checks, with the test requirements
installed, include:

```sh
python scripts/export_game_3d.py --help
python scripts/vector_svg.py --help
python -m unittest discover -s tests -p 'test_rig_bvh.py'
python -c "import sys, unittest; sys.path.insert(0, 'scripts'); suite = unittest.defaultTestLoader.discover('tests', pattern='test_rig_facial_idle.py'); sys.exit(not unittest.TextTestRunner().run(suite).wasSuccessful())"
python -m unittest discover -s tests -p 'test_rig_lookdev_styles.py'
python -m unittest discover -s tests -p 'test_rig_vrm_humanoid.py'
```

## Coordinates and time

Native 3D uses right-handed meters, +X right, +Y up, +Z forward, XYZW unit
quaternions, radians, and column-vector transforms. Blender's Z-up conversion is
`(x, y, z) -> (x, -z, y)`; the scatter helper uses that same conversion.
Native clips use seconds; Animation3D uses rational frame time with explicit
conversion, as described in [animation contracts](3d-animation-contracts.md).
The 2D bridge samples cumulative integer profile durations in milliseconds,
starting at zero, and uses top-left pixel coordinates. Do not reinterpret 2D
pixels or frame durations as 3D coordinates or seconds without an adapter.
