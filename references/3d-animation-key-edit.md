# Editing keys in Animation3D clips

`animation3d_key_edit` makes non-destructive edits to a validated `animation_clip_3d`. It locates a track by its existing ID and a key by exact `time` (`frame` plus optional `subframe_ticks`). A missing `subframe_ticks` and zero ticks identify the same time. Every operation returns a detached clip; the input is left unchanged. The edited clip is validated before it is returned.

```python
from copy import deepcopy
from rig_errors import read_json
from animation3d_key_edit import replace_key

clip = read_json('authored/locomotion.clip.json')
original = deepcopy(clip)

# The existing upper-arm rotation track gets a new pose at frame 12.
posed = replace_key(clip, 'upper-arm.turn', {'frame': 12}, {
    'time': {'frame': 12},
    'value': [0, 0.2588190451, 0, 0.9659258263],
    'interpolation': 'quaternion-slerp',
})

assert clip == original
```

The quaternion above represents a 30-degree turn around Y in XYZW order. Track IDs, target identity, events, contacts, dependencies, and fixture provenance stay as supplied. The result can be sampled using the existing native target registry and `sample_track` from [`3d-animation-contracts.md`](3d-animation-contracts.md); sampling returns a channel value, not a composed pose or rendered frame.

## Operations

| Function | Effect |
| --- | --- |
| `insert_key(clip, track_id, key, *, replace=False)` | Insert `key` at its exact time. A collision is an error unless `replace=True`. |
| `replace_key(clip, track_id, time, key)` | Replace the key at `time`; the replacement key must have that same time. |
| `move_key(clip, track_id, from_time, to_time)` | Move a key to `to_time`; a missing source key or occupied destination is an error. |
| `remove_key(clip, track_id, time)` | Remove the key at `time`; a missing key is an error. |

The `time` arguments use the clip contract's frame-time object, such as `{'frame': 12, 'subframe_ticks': 250000}`. Adjacent ticks remain distinct. Keys stay ordered by exact time. The clip contract still governs enabled tracks and key values; for example, quaternion values must be finite normalized XYZW quaternions. A failed edit raises `RigError` and returns no partial result. Removing a key is allowed to leave a track with no keys when the resulting clip remains valid.

Hermite keys carry controls for their adjacent segments. An edit that would leave missing, extra, or invalid Hermite controls is rejected; interpolation data is not silently removed. File writing and timeline UI are outside this module.
