# Surface crossing diagnostic for rig motion ranges

`test_motion_ranges` can optionally inspect intersections between nonadjacent
triangles at each of its tested constraint poses. The diagnostic uses the
positions returned by real skin deformation, then prunes triangle pairs whose
axis-aligned bounds do not overlap before checking for proper crossings.
Triangles sharing a vertex are treated as adjacent and omitted. The default
motion range report is unchanged; this extra work is opt-in.

Run this example from the repository root after installing
`requirements-rig-test.txt`. It uses the checked-in humanoid rig and only local
files and Python code:

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))
from rig_models import load_rig
from rig_validation import test_motion_ranges

rig = load_rig(Path("examples/rig-3d/humanoid"))
result = test_motion_ranges(rig, surface_crossings=True)

print(json.dumps(result["surface_crossings"], indent=2))
print("surface-intersections:", result["report"]["checks"][-1]["status"])
```

The diagnostic separates crossings found in the undeformed rest mesh from
crossings found in each tested pose. Its `introduced` results identify pose
crossings that were not present at rest. Examples include mesh, pose and face
IDs; the count can exceed the number of examples because example lists are
capped.

Coverage is explicitly incomplete when a candidate pair is coplanar or
degenerate and cannot be classified as a proper crossing, or when the
configured pair work budget is exhausted. Read the coverage fields before
interpreting a zero crossing count. This bounded diagnostic does not establish
general collision clearance, detect every surface contact, or certify that a
rig is collision-free.
