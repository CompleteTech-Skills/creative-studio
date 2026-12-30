# Editable breathing and body sway

`animation3d_idle_motion` makes a small procedural idle clip for an existing native rig. Choose the torso bones explicitly; the module does not infer anatomy from names or regenerate a facial idle overlay. It samples motion relative to each selected bone's rest transform and returns ordinary native rig pose and animation data.

## Supported controls

`sample_idle_motion(rig, time, *, bones=..., seed=0, amplitude=0.08, period=4.0, duration_seconds=4.0, fps=24, enabled=True)` returns a pose at one time in seconds. `time` can be a `Fraction`. `bake_idle_motion(rig, *, bones=..., seed=0, amplitude=0.08, period=4.0, duration_seconds=4.0, fps=24, enabled=True, identifier='idle-motion')` creates an editable clip at the requested frame rate.

| Control | Meaning |
| --- | --- |
| `bones` | Explicit, nonempty selection of existing torso bone IDs. The root is not moved, and no other bones or channels are authored. |
| `seed` | Unsigned 32-bit integer input to deterministic per-bone phases. The same parameters and seed reproduce the same samples; another seed changes the motion. |
| `amplitude` | Finite value from 0 to 0.5 radians controlling generated local rotations. |
| `period` | Finite breathing and sway cycle length from above zero through 3600 seconds. |
| `duration_seconds`, `fps` | Positive finite duration within the rig limit and integer frame rate within the rig limit. |
| `enabled` | Set `False` to return selected bones at rest. |
| `identifier` | Native clip ID used by the baked result. |

The module checks bone availability, parameter ranges, rig pose and animation limits, and the total requested sample/key budget before producing a clip. The root cannot be selected, which preserves root placement. It uses the rig's existing pose and animation validation, FK and playback behavior. A rejected input raises the repository's structured `RigError`.

## Exact-time sampling and baking

Each sample is computed directly from the requested time. No previous sample or accumulated phase is used, so seeking to a time, replaying it, or requesting samples in chunks gives the same result. The selected rotations are calculated relative to rest; omitted channels retain their existing rig behavior. Root placement and unrelated channels remain untouched. Setting amplitude to zero or disabling motion produces rest rotations for the selected bones.

The baked result is a native editable rig clip with ordinary key tracks. Playback uses the existing `rig_animation` evaluator. Between bake keys, native interpolation approximates the procedural curve; check the midpoint error at the frame rate appropriate to the shot. Direct sampling remains the reference for procedural values. Baking does not run a Blender scene, render, or approve the visual result.

## Local example

Run from the repository root after installing `requirements-rig.txt`:

```python
from fractions import Fraction

from animation3d_idle_motion import bake_idle_motion, sample_idle_motion
from rig_animation import evaluate_animation
from rig_models import load_rig
from rig_skeleton import evaluate_fk

rig = load_rig('examples/rig-3d/humanoid')
bones = ['spine', 'chest']
options = dict(bones=bones, seed=23, amplitude=0.025, period=3.2,
               duration_seconds=4.0, fps=24)

# Samples can be requested in any order at their exact requested time.
time = Fraction(3, 4)
pose = sample_idle_motion(rig, time, **options)
direct_world = evaluate_fk(rig.skeleton, pose)

clip = bake_idle_motion(
    rig, **options,
)
playback_pose = evaluate_animation(rig, clip, float(time))['pose']
playback_world = evaluate_fk(rig.skeleton, playback_pose)
print('direct chest:', direct_world['chest'][:3, 3])
print('baked chest:', playback_world['chest'][:3, 3])
```

Replace the example bone IDs with the IDs in the supplied rig. The guide's sample rates and amplitudes are examples; the rig's own limits remain authoritative.
