# Evaluate an Animation3D clip pose

`animation3d_clip_pose` samples a complete, single-actor Animation3D clip into a fresh native rig pose. It composes local bone channels and morph weights from all tracks at one requested source time. Install the optional `requirements-rig.txt` environment first.

```python
from animation3d_clip_pose import animation3d_clip_pose
from animation3d_registry import TargetRegistry
from rig_models import load_rig
from rig_skeleton import evaluate_fk
from rig_skinning import evaluate_deformation

rig = load_rig('output/rig')
registry = TargetRegistry.from_rig('output/rig', 'hero')
pose = animation3d_clip_pose(rig, clip, {'frame': 12, 'subframe_ticks': 250000}, registry)
world = evaluate_fk(rig.skeleton, pose)
geometry = evaluate_deformation(rig, pose)
```

The returned pose is a new `hatch-3d-pose` document; the clip and rig are not modified. Every track must resolve through the supplied `TargetRegistry` to the same actor and verified native rig. Optional `rig_binding` and `skeleton_signature` fields are checked against that rig when present. Bone and morph tracks must use local space. Track sampling uses the existing Animation3D interpolation and time contracts, including exact subframe positions and the terminal frame `N` at `duration_frames`.

An explicit sampled value of zero is retained, including a morph weight of zero. Omitted channels remain neutral/rest values, and a morph without a track keeps its native default. Use `evaluate_fk` and `evaluate_deformation` for world transforms and skinned vertices; those native modules remain the owners of forward kinematics and skinning.

## Limits

This call evaluates one clip at one source time. It does not play or loop clips, render, write rig files, or apply scene playback timing. It refuses clips that request root-motion extraction or application, contacts, constraints, procedural modifiers, or other unimplemented solvers. It also refuses mixed actors, a changed or mismatched rig, non-local bone/morph track spaces, and targets outside the registry's native rig. Use the existing pose and rig APIs for supported rig work; this function does not solve IK, contacts, retargeting, or scene integration.
