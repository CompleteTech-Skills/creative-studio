# Animation3D placement time mapping

`animation3d_placement` maps one exact timeline request to a source clip sample. It does not evaluate tracks, blend layers, deliver events, or produce a pose. Those remain the responsibility of separate consumers.

Call `sample_placement(placement, clip, source_bytes, timeline_time, timeline_fps, terminal=False)`. It returns an exact clip `{frame, subframe_ticks}` position or `None` when the placement is inactive. Pass the decoded clip and its original bytes; the mapper checks that they agree with the placement's source reference.

## Source binding

A placement must bind to the exact clip document and bytes it names. Resolve the clip reference using its `id`, semantic `version`, and lowercase SHA-256 digest; verify the loaded document's identity and version and hash the original source bytes before using its timing fields. A mismatch is an error, not a request to use a similarly named or newer clip. The mapper verifies the clip's exact bytes, identity, version, duration, and frame rate; it does not perform full-schema clip validation. Placement timing uses the same placement validator as layer validation.

## Time domains

The timeline and clip each have their own rational frame rate. A request is a timeline `{frame, subframe_ticks}` position, where one frame is 1,000,000 ticks. Convert it to exact seconds with `animation3d_time`; do not round through float seconds. A placement occupies the half-open timeline interval `[start_frame, start_frame + duration_frames)`. Outside it, the mapping is inactive. A disabled placement is always inactive.

`source_in_frame` is inclusive and `source_out_frame` is exclusive. When `source_out_frame` is omitted, the clip's `duration_frames` is the exclusive end. The trim must be nonempty and within the clip. `playback_rate` is a positive rational multiplier. The exact clip-time offset is elapsed placement seconds multiplied by playback rate, converted into clip frames using the clip's own rate. `reverse` measures that offset back from the exclusive trim end, so the first reverse sample is the last position immediately inside the trim.

The placement's `loop_override` selects `once`, `loop`, or `ping_pong`; `inherit` uses the clip's `loop_mode`. Clip `hold` and unsupported inherited timing modes are refused by this mapper. A mapper does not silently approximate an unsupported mode.

## Boundaries and repeated playback

Normal playback samples use half-open intervals. The placement's closing timeline boundary is not sampled unless the caller explicitly requests terminal access. Terminal access is a boundary query: it returns the exact source boundary reached at the placement end, including the exclusive source trim end for forward `once` playback. It does not make that boundary an ordinary playback sample.

`once` advances until the trim is exhausted and then holds the terminal source boundary for the remaining placement duration. `loop` wraps within the trimmed source span; an exact wrap point starts again at the trim's first sample. `ping_pong` reflects at each trim endpoint without duplicating an endpoint as an additional sample. Its turnaround direction is determined from the number of complete source-span traversals, so exact seeks before and after a turnaround agree regardless of seek order. Reverse playback reverses the source direction before applying the selected loop behavior.

A one-frame trim has one ordinary source sample. Loop and ping-pong playback of that span remain at that sample; they do not invent a second endpoint. Terminal access can still address the trim boundary explicitly.

## Exactness and limits

The result is computed directly from the requested timeline position with rational arithmetic. No intervening frames are stepped, so shuffled and repeated seeks return the same result. If the requested time cannot be represented at the configured tick precision, or the computed tick/frame exceeds the shared clock bounds, the mapper reports an explicit timing error. It likewise refuses invalid source identity, digest, trim, rate, or loop combinations. These checks establish a source-time mapping only; they do not certify that a clip's tracks can be evaluated or that any resulting pose is valid.
