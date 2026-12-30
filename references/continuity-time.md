# Continuity shot time mapping

`continuity_time.py` maps exact presentation time to a shot-local frame position
and independently authored story time. It is a stateless query helper. It does
not append events, replay world state, render frames, or change any legacy
timing contract.

## Units and segment model

All times and rates use exact rational arithmetic. Presentation and story times
are seconds. Frame positions and counts are frames (ticks). A frame rate is
frames per presentation second. A story rate is story seconds per presentation
second; zero means that story time is held while presentation advances. Values
are reduced fractions with positive denominators. Do not convert through binary
floating point when exact boundaries matter.

Construct `Segment` values with these fields:

| Field | Meaning |
| --- | --- |
| `shot_id` | Stable shot identity for this segment. |
| `presentation_start` | Global presentation time of local tick zero, in seconds. |
| `story_start` | Independently authored story time at local tick zero, in seconds. |
| `frame_rate` | Positive local frame rate in frames per presentation second. |
| `frame_count` | Positive number of displayed frames in the segment. |
| `story_rate` | Story seconds per presentation second; zero holds story time. |

`TimelineMap(world_id, timeline_id, branch_id, segments)` binds those segments
to their world, timeline, and branch. The identity values are carried through
queries; this mapping does not infer or merge identities. Segment presentation
intervals have duration `frame_count / frame_rate` seconds. Story time is
calculated from each segment's own `story_start` and `story_rate`, so a new
segment can intentionally jump story time, change rate, or hold it without
changing the presentation clock.

## Resolving presentation time

Call `TimelineMap.resolve(presentation_time, boundary=None)` with an exact
presentation time in seconds at a frame boundary. The result reports the selected segment and its
world, timeline and branch identity, plus reduced rational
presentation time, local frame position, and story time. Resolution computes
from the segment origin each time; shuffled query order cannot accumulate drift.

Displayed frames occupy integer local positions from zero through `frame_count - 1`.
The endpoint at `frame_count` is the terminal boundary and is not another
displayed frame. A query that does not land on a frame boundary, is before the
start, or is after the terminal endpoint is out of range.
For direct shot-local addressing, `TimelineMap.resolve_shot(shot_id, tick)`
accepts integer ticks from zero through `frame_count`; the endpoint returns the
shot's terminal boundary.

Adjacent presentation intervals share a cut boundary. That time has two valid
meanings, so `boundary` is required there:

* `boundary="before"` selects the outgoing segment at its terminal local
  position `frame_count`.
* `boundary="after"` selects the incoming segment at local position zero.

At an unambiguous displayed frame boundary, no `boundary` argument is needed;
the query resolves to the frame beginning at that local position. The ordinary
result uses the existing continuity query side value `after`.

At the final endpoint, `boundary="terminal"` explicitly selects the final
segment's terminal position. The terminal choice does not turn the last
displayed frame into a boundary. Invalid boundary values and ambiguous cuts
without a choice are rejected.

Segments may leave uncovered presentation intervals. Resolving a time in a gap
fails rather than guessing a neighboring shot. Overlapping presentation
intervals are rejected when the map is constructed. `resolve_shot` rejects
ticks outside its inclusive query range `[0, frame_count]`. For global
presentation queries, the terminal endpoint is available only through the
explicit final-terminal or outgoing-cut boundary selection.

## Examples

For a segment beginning at presentation `0` and story `12`, with 24 frames per
second, 48 displayed frames, and story rate `1`, presentation `1` second
resolves to local frame `24` and story time `13` seconds. An adjacent 30 fps
segment beginning at presentation `2` seconds can start story time at `80`
seconds: resolving the cut with `before` returns the first segment's terminal
tick `48`, while `after` returns the next segment's tick `0` and story time
`80`. The presentation time is continuous while story time jumps.

A segment with story rate `0` maps every covered presentation time to its
`story_start`, representing a held story moment. A flashback uses a later
presentation start and an earlier `story_start`; no negative presentation
duration or reverse frame rate is needed.

For a long fractional-rate segment, such as `24000/1001` frames per second,
resolve requested frame boundaries from the exact segment origin.
Results remain reduced rationals regardless of request order; repeated
per-frame additions are not used, so there is no accumulated timing drift.

## Boundary with continuity behavior

The query retains world, timeline and branch identity
and distinguishes presentation seconds, story seconds, displayed ticks and
terminal boundaries. It supplies timing coordinates only. It does not evaluate
continuity events, mutate state, create snapshots, replay branches, render,
provide visual review, or establish production approval. It does not replace
the existing continuity document contracts or alter 2D atlas, profile, review,
archive, or command-line timing behavior.
