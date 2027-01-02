# Camera3D storyboard sampling

`camera3d_storyboard_samples.sample_storyboard(root, registry,
storyboard_reference, frame)` samples an admitted Camera3D storyboard at one
global output-frame position. It calls `camera3d_contracts.load_registry` to
verify the registry's byte closure, then requires the supplied storyboard
reference to match a reference in that exact registry. The reference includes
`id`, `version`, `path`, `sha256` and `kind`; a matching ID or a newer version
is not a substitute. Missing, stale or mismatched pins fail.

The position is an integer frame or an exact `Fraction`, so subframes do not
need float rounding. Results identify the global frame and seconds at the
storyboard's rational frame rate. Each active shot entry reports its exact
reference, shot-local frame and seconds, contribution weight, transition
reference and overlap progress when applicable. Shot-local frame zero is the
shot's own head even when that head begins inside an earlier shot's tail.

```python
from fractions import Fraction
from camera3d_storyboard_samples import sample_storyboard

sample = sample_storyboard(root, registry, storyboard_reference, 12)
subframe = sample_storyboard(root, registry, storyboard_reference,
                             Fraction(25, 2))
for shot in subframe['shots']:
    print(shot['reference']['id'], shot['local_frame'], shot['local_seconds'],
          shot['weight'], shot['overlap_progress'])
```

The storyboard output interval is half-open: frame zero is included and
`total_frames` is outside the sampleable range. At a hard cut, the outgoing
shot ends where the incoming shot starts. During a tail-head overlap, both
shots are returned throughout the overlap, including the incoming shot at
weight zero on the first sample. `overlap_progress` is exact and runs from zero
through positions strictly below one; the incoming shot has full weight after
the overlap. The two references describe the source inputs and their
contributions; they do not imply that transition pixels were rendered.

The result flags a wrapped legacy 2D shot as `legacy_2d`. Its existing 2D
camera data remains in its original coordinate system; sampling does not
translate it into a Camera3D. Three active shots at one sample are ambiguous
and rejected. Out-of-range positions and invalid or missing exact pins also
fail.

This module only resolves timing and active references. It does not process
pixels, render transitions, solve camera motion or establish that external
scene/camera payloads were evaluated. The registry and its resource bytes must
remain stable for the duration of sampling, as `load_registry` is a read-only
admission snapshot rather than a filesystem transaction.
