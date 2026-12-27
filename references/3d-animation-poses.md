# Pose editing and the pose library

`animation3d_poses` edits, blends, mirrors, compares and stores the poses of a loaded rig. It uses the rig's own `hatch-3d-pose` document (`profiles/rig-pose.schema.json`), so every result works with `rig.py pose`, `rig.py render` and the authored keyframes of `rig.py animate`. Install `requirements-rig.txt` first.

```python
from animation3d_poses import PoseLibrary, blend_pose, edit_pose, mirror_pose, pose_transition
from rig_models import load_rig
from rig_skeleton import neutral_pose

rig = load_rig('examples/rig-3d/humanoid')
rest = neutral_pose(rig.skeleton)
bow = edit_pose(rig, rest, bones={'chest': {'rotation': [0.0998334, 0, 0, 0.9950042]}})
half = blend_pose(rig, rest, bow, 0.5)
clip = pose_transition(rig, rest, bow, identifier='bow', duration_seconds=0.8)

library = PoseLibrary(rig)
digest = library.add({**bow, 'id': 'bow'})
library.save('bow', digest, 'output/poses/bow.json')
```

## What every function checks

A function returns a new pose and leaves its input alone. Both are checked: the pose contract, the skeleton version, existing bones and morphs, morph weights within [-2, 2], the joint limits of the rig and the skinned vertices. A failure is a `RigError` with a code.

- **Joint limits** (`hinge`, `ball`, `swing-twist`, `locked`, `translation`): a pose beyond a limit is refused with `ANIMATION_POSE_LIMIT`, not moved back silently. A joint at rest is always accepted. Two allowed poses that lie far apart can have a blend beyond a limit; go through a pose in between. `aim` and `copy` constraints work at playback, so a stored pose does not have to satisfy them.
- **Not checked:** which character a pose was made for. A pose names a skeleton version, not a rig.
- **Not solved here:** IK, contacts and gaze. Run `rig_ik` or `rig_facial` and edit their result.

## Functions

| Function | Result |
| --- | --- |
| `validate_pose(rig, pose)` | a checked copy |
| `duplicate_pose(rig, pose, identifier)` | the same pose under another ID |
| `reset_pose(rig, pose)` | the rest pose, named `neutral` unless `identifier` says otherwise |
| `edit_pose(rig, pose, bones=..., morphs=...)` | the given local channels and morph weights replaced, the rest kept |
| `blend_pose(rig, source, target, weight)` | the pose in between. A channel that the target leaves out goes to rest |
| `mirror_pose(rig, pose, approved=True)` | left and right swapped across X = 0, with `-mirrored` added to the ID |
| `compare_poses(rig, first, second)` | the largest world matrix difference of each bone and the largest vertex distance of each mesh in meters |
| `transition_samples(rig, source, target, samples=2)` | 2 to 256 evenly spaced poses, both ends included. The whole way between them has to stay within the joint limits, whatever the number of samples |
| `pose_transition(rig, source, target, duration_seconds=1.0, fps=24)` | a rig animation clip in seconds. Rational Animation3D frame rates need `transition_samples` and their own keys |

`transition_samples` allows a joint to stay at rest even if its limit excludes rest. A joint that moves must satisfy its limits at both ends and through the blend. Translation bounds are checked at the endpoints, and rotation bounds are checked over the shortest quaternion arc. Default clip playback applies hard limits to every joint, including those without tracks. `pose_transition` therefore refuses a clip if a held or locked joint would be clamped beyond the pose tolerance. For moving joints it checks the combined correction over each key interval. Consecutive axis locks act on the union of their axes. For mixed rotation limits the bound is conservative, so a clip may be refused if the corrections could add up to more than 1e-6 radians.

**Locks.** `edit_pose`, `reset_pose`, `blend_pose`, `mirror_pose` and both transition functions take `locked_bones=['arm.left']`. A locked bone keeps its local channels, so it still travels with its parent. Editing a locked bone is an error.

**Symmetry.** Partners come from the rig's `mirror` fields, never from bone names. `mirror_pose` takes other pairs through `mapping={'left': 'right', 'right': 'left'}`; `None` leaves a bone without a partner. Face shapes stay as they are unless `morph_mapping={'face': {'smile.left': 'smile.right', 'smile.right': 'smile.left'}}` names their pairs. `edit_pose(..., symmetric=True, approved=True)` sets the same channels of the partner bones, and morph weights only where they are given.

## Files

`save_pose(rig, path, pose)` writes a new file. With `replace=True` the existing file must pass the pose contract before it can be replaced. `load_pose(rig, path)` reads one of at most 32 MiB. Neither follows a symbolic link to the file. Use one writer for each file.

## Pose library

`PoseLibrary(rig)` holds named poses in memory, for one rig. `add` returns the SHA-256 of the pose, which is `rig_errors.object_hash(pose)`. A name never changes its content: adding the same pose again does nothing, and another pose under that name is refused. `entries()` lists the names with their hashes. `get`, `duplicate`, `save` and `compare` need both, so a stale hash is noticed. Add poses from one thread at a time.

The library holds up to 4,096 poses and 64 MiB of JSON; `max_poses` and `max_bytes` lower that.
