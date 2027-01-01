# Offline character silhouette comparison

`scripts/continuity_silhouettes.py` compares two already supplied character masks.
It is an offline inspection aid for locating outline changes. It does not render
frames or create masks. The request names both masks with explicit subject, frame,
view and image dimensions, and identifies their exact input bytes by SHA-256.
Mask paths are relative to the supplied root. Each mask is an 8-bit binary PGM P5 image. Inputs are bounded regular files;
malformed, oversized, changed or hash-mismatched inputs are rejected. The tool
uses the declared dimensions as-is and does not align, crop or resize either mask.

Run it with a JSON request containing `left` and `right` mask records:

```sh
python scripts/continuity_silhouettes.py --root project --request comparison.json --output review
```

A mask record contains `subject`, `frame`, `view`, `width`, `height`, `path` and
`sha256`. The exact accepted mask encoding and resource limits are enforced by
the module. The callable `compare_masks(root, left, right, output_dir)` API accepts the
same explicit mask records and writes the same artifacts. Output writes `report.json`, `overlay.ppm` and `side-by-side.ppm` in the
requested output directory. The report links each source and generated artifact with
its SHA-256 digest, and records dimensions, pair status, intersection over union,
gained and lost foreground pixels, foreground bounds, and centroid displacement
in the original image coordinate system where those values are available.

Comparisons require matching subject, view and image dimensions; the explicit frame
values may differ because the pair is intended to compare different frames. A mismatch
is reported as incompatible coverage and is never repaired implicitly. Empty
masks and unavailable masks remain explicit statuses; metrics that cannot be
computed are null rather than fabricated. For nonempty compatible masks, IoU is
intersection divided by union. Both-empty IoU is null because no union exists.
Gained pixels belong to the right mask only and lost pixels belong to the left
mask only. Bounds list inclusive source pixel coordinates; centroid displacement
is right centroid minus left centroid in pixels. These are
image-space measurements and do not establish 3D movement or identity.

The overlay colors shared pixels yellow, left-only pixels red and right-only
pixels blue, with black background. The side-by-side image preserves each
input at its original dimensions. Both output images are deterministic from the
validated inputs and metadata. Consumers should verify artifact hashes from the
report before relying on the saved files.

This comparison does not perform segmentation, landmark or geometry comparison,
renderer validation, visual identity classification, review decisions or
production approval. Matching metadata and a high IoU do not prove that two
frames depict the same approved character. Real renderer outputs and human visual
review remain necessary for the broader continuity issue.
