# Editor3D selection

`editor3d_selection` provides shared selection behavior for an Editor3D outliner and viewport. It operates on existing project, scene, node and session contract records. It does not persist commands or change contract schemas.

## Update selection

Call `select(project, scenes, nodes, session, operation, node_ids=(), collection_id=None)`. The operation is `replace`, `add`, `toggle`, `clear` or `collection`. It returns a validated deep copy of the session with the new selection. The supplied session and node records are not modified.

- `replace` selects the requested selectable nodes and drops the previous selection.
- `add` keeps the current selection and adds the requested selectable nodes.
- `toggle` adds unselected targets and removes selected targets. Repeating the same click reverses its effect.
- `clear` removes every selected node. It is valid when the active scene is empty or absent.
- `collection` selects selectable nodes assigned to `collection_id` in the active scene. A node can belong to more than one collection; selecting one collection does not change other memberships.

Only nodes whose `selectable` field is true can enter the selection. Locked nodes remain selectable: `locked` controls permission to edit, not whether a node can be selected. Selection operations do not grant edit permission or modify node records.

The operation validates that the session belongs to the project and matches its current revision and canonical digest. Selected IDs must resolve to nodes in the active scene. Stale sessions, foreign IDs, unavailable collections and invalid targets raise `RigError`; there is no partial update. Duplicate target IDs are rejected.

Selection entries use deterministic hierarchy order: parent before descendants, then sibling order, with stable IDs breaking ties. Only active-scene nodes are resolved. The project/session contract validation remains the authority for existing session selections.

## Keyboard hierarchy navigation

`hierarchy_neighbor(project, scenes, nodes, session, direction)` returns the adjacent selectable node ID for `direction="next"` or `direction="previous"`. It follows sibling order and stable IDs, and returns `None` when there is no neighbor, including at either end. Apply the returned ID with `select(..., "replace", [node_id])` to update the selection. Locked nodes are included if selectable. Empty scenes have no neighbor.

## Example

```python
from editor3d_selection import hierarchy_neighbor, select

selected = select(project, scenes, nodes, session, "replace", ["mesh-a"])
added = select(project, scenes, nodes, selected, "add", ["mesh-b"])
collection = select(project, scenes, nodes, added, "collection", collection_id="props")
next_id = hierarchy_neighbor(project, scenes, nodes, collection, "next")
if next_id is not None:
    selected_next = select(project, scenes, nodes, collection, "replace", [next_id])
```

These calls update session selection only. They do not change transforms, save commands, render a browser view, or alter project/node/session schemas.
