# Read-only Editor3D outliner

The outliner presents the hierarchy already bound by an Editor3D project and a
Scene3D snapshot. It keeps the editor node ID and native node ID in separate
fields, so duplicate display names do not merge rows. Parent and sibling order
come from the validated editor bindings; effective editor and render visibility
and inherited locks come from `SceneGraph` evaluation. Selection is read from
the validated session. A locked node or collection, or an ancestor that hides a
node, is reported as a reason editing is disabled.

The function accepts the project, its complete scene and node bindings, the
session, and the matching native scene document. Supply documents from the same
saved snapshot. Runtime validation rejects a stale session, a project hash
mismatch, or scene/node bindings that do not match the project. The function
returns structured rows as well as a text view; it makes no changes to those
documents and does not add a selection store or editing commands.

```python
from pathlib import Path
import json
import sys

sys.path.insert(0, "scripts")
from editor3d_outliner import build_outliner, format_tree


def read(relative_path):
    return json.loads(Path(relative_path).read_text(encoding="utf-8"))


# These files must be loaded from one locally verified project snapshot.
project = read("project.json")
scene = read("editor-scenes/scene-binding.json")
nodes = [read("editor-nodes/mesh-binding.json"),
         read("editor-nodes/parent-binding.json")]
session = read("session.json")
native_scene = read("native/scene.json")

result = build_outliner(project, [scene], nodes, session, native_scene)
print(format_tree(result))
for row in result["nodes"]:
    print(row["id"], row["native_id"], row["name"],
          row["collections"], row["selected"], row["editor_visible"],
          row["render_visible"], row["editing_disabled_reason"])
```

The example uses ordinary local JSON inputs and does not contact a service. In
an application, first open and verify the project and native snapshot with their
own owners, then pass the resulting documents together. A successful outliner
result describes the validated inputs; it is not a visual review, a native
render, or approval to edit.
