# Read-only timing charts

`scripts/storyboard_dopesheet.py` produces a standalone SVG and an offline HTML
view with lane toggles and hover details. It draws timing data only; it does not
edit keys, render animation, or establish visual approval. No optional 3D Python
modules are needed.

```sh
python scripts/storyboard_dopesheet.py project.json --format production-project --svg timing.svg --html timing.html
```

Use two distinct, new output paths. Existing files and links are refused.

Choose `production-project`, `production-scene`, `production-clip`, `rig-clip`,
`animation3d-clip`, or `animation3d-sequence` to identify the input contract.
A [production project](production-contracts.md) loads its scene and clip references relative to the project
file and verifies supplied SHA-256 hashes. References must use portable relative
paths without symlinks. Production manifests must be regular files of at most
16 MiB each.
A standalone scene shows placement spans but cannot show clip-local details
without the referenced clips; use a project for those. The Python functions
`from_production`, `from_rig_clip`, `from_animation3d_clip`, and
`from_animation3d_sequence` also accept already loaded records, and `to_svg`
and `to_html` return strings.

Production shots are concatenated in scene/project order. Placements, instance
keys and ownership changes are relative to the shot start. Clip keys, events,
contacts and full-frame drawings are relative to the placement start.
Each active `full_frames` override has its own bar on the instance lane. Hover over
the bar to see the image path and frame interval. Looped clips repeat their
local marks and intervals, trimming the last repeat at the placement end.
A placed `hold` samples local frame zero for the entire placement. Contacts
active at zero span the placement. Frame-zero keys and entry events appear once.
Within the placement, the drawing active at zero lasts until the actor exits
or the placement ends. For example, a 12-frame hold with `exit` completion
placed at `[3, 27)` shows the drawing at `[3, 15)` and keeps the full placement bar.
Standalone clips show all authored intervals and keys.
When a `once` placement outlasts its source, `hold` and `exit` keep the last
pose. Contacts active on the last frame continue to the placement end, even
while the actor is hidden. With `return-to-start`, contacts and drawings
return to frame zero instead.

The clip bar always ends at the authored placement end. If a gap follows,
separate drawing and contact bars show the pose retained until the next
placement on that instance or the end of the shot. The clip clock freezes
at the elapsed placement duration, applying the same loop, hold and completion
rules. For example, if a 36-frame `once` clip is placed at `[0, 12)` in a
36-frame shot, a drawing authored at `[12, 18)` appears at `[12, 36)`.
The gap adds no keys or events.

By default, `exit` hides the actor when the clip clock reaches the source
duration. An earlier stop keeps the actor visible through the gap. An
instance's `tracks.root.visible` step track overrides this default during both
placements and gaps. Only drawings follow visibility changes. Contacts remain
on the chart even when the actor is hidden.

Shot boundaries appear on the Cuts lane. Each placement transition appears
on the instance lane, even in a standalone scene. A cut marks the placement
start. An `interpolate` bar starts there and lasts `transition.frames` frames,
once per placement even when the clip loops.

Audio lanes group clips and mouth cues by speaker. Sounds without a speaker
share a separate lane. Audio starts at the shot start plus `start_frame`
and lasts `duration_frames`. Both mouth cue endpoints are relative to the
shot start. Hover over a cue to see its shape. Mouth drawing keys remain
independent on the instance lane.

Animation3D shot and placement positions are already sequence-relative.
The Shots lane shows each shot for its full duration, even when it has no
clip placements. Hover over a bar to see the shot and scene IDs. Cuts
appear on a separate lane at the start of the incoming shot.

The chart groups enabled placements by actor and layer, or by layer alone
when the actor is absent.
Overlapping placements in the same group use additional numbered rows.
On the placement lane, a `blend_in` bar covers the first `blend_in_frames`
sequence frames and a `blend_out` bar covers the last `blend_out_frames`.
Zero-length blends have no bar.

The chart treats inline `actor_overrides` keys as offsets from the shot start
and `weight_track` keys as offsets from the placement start. Both use sequence
frames, independent of source clip playback. Standalone clips keep clip-local
frames. All three track types preserve subframe ticks at one million ticks per
frame. Sequence references appear as spans without loading external clips or
scenes.

Animation3D clips without tracks have a dedicated bar showing the clip name
and full duration. Overlapping contacts use separate rows within their lane.
Identical keys on the same lane and exact frame (such as multiple component or
property tracks keyed together) are merged into one key mark. Distinct point
markers still use separate rows when their plotted widths overlap, even at
distinct frame times. The lane toggle controls all its rows.
Tracks named `Events` or `Contacts` have separate toggles from the corresponding
event and contact lanes.
Rig event tooltips include the target and any supplied value.

Rig clips use seconds multiplied by their frame rate exactly, using decimal input values;
`from_rig_clip` can accept a rational output rate override. Terminal boundaries
are displayed as boundaries, not additional rendered frames.

Long lane names show their beginning and end. The horizontal axis scales to
the full timeline and has eleven frame labels. A label starting with ≈ shows
a rounded frame value. Hover over a lane name or frame label to read it in full.
SVG elements carry exact `data-frame` and `data-end` values (fractions where
needed). All bars are at least 12 pixels wide for hovering.
Bars that would overlap at this width use separate rows. For short spans,
read the exact interval in the tooltip or frame attributes.
The plot width is fixed, with at most 512 rows (including subrows)
and 50,000 marks;
exceeding the limits raises an error rather than silently dropping content.
The HTML and SVG escape labels. Existing contract validation remains the caller's
responsibility; these views do not validate assets or prove animation behavior.
