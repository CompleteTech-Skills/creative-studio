# Director MVP frame admission

`director_mvp_frames.py` joins two independently verified Render3D shot outputs
into a silent-video request. It is an offline admission step. It does not render,
encode, publish a video, or establish artistic approval.

## Inputs

Call `build_director_mvp_request(shots, image_root)` with exactly two entries in
intended playback order. Each entry contains `request`, the passed
`render3d-verification` document as `report`, `expected_snapshot_sha256`, the
expected `expected_backend`, and `inventory`, a mapping from local frame index
0 through 59 to a PNG path relative to `image_root`. Keep the shot-specific
request, report, snapshot identity, backend identity, and inventory together;
the builder checks the report's request, settings, snapshot, and backend hashes
before considering its images. A report for another snapshot or a reordered
pair of entries is not interchangeable.

Each shot covers 60 frames at 24 fps, with a 640 by 360 opaque PNG output and
the `combined` pass. The inventories must provide one regular local PNG for
every requested index, with no duplicate or missing indices. The builder checks
the recorded byte count and SHA-256 against the current file bytes before
admission. Only the combined image for each frame is used; auxiliary passes do
not enter the video source.

## Timeline and video request

Render3D's `frame_times` supplies the exact rational presentation and source
times for every admitted frame. The first shot maps to output frames 0 through
59 and the second to 60 through 119. The camera changes at presentation frame
60. The two half-open intervals end at frame 120, which is a boundary and is
excluded from the 120-image source.

The ordered images are reopened through `silent_video.build_source` at 24 fps.
This checks PNG dimensions, opacity, supported color format, order, byte counts,
and digests from the bytes on disk. The resulting source is wrapped with the
existing silent-video request builder using the `h264-mp4` profile, whose audio
policy forbids audio. Admission returns a request description; encoding and
independent MP4 verification are separate operations.

## Evidence limits

Passing admission establishes contract binding and local image inventory
integrity at the time of the check. It does not independently re-run the
Render3D verifier, prove how images were produced, execute a renderer or video
encoder, validate a finished MP4, or establish visual quality or approval.
Render reports retain their own verification status and evidence limitations.
The source builder reopens the files, but subsequent changes to those files
would require admission again.
