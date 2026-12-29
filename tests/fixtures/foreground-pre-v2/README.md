# Historical foreground preview fixtures

These two synthetic overlays retain the output of the drawing operations in
the pre-v2 worker at `9ce5a5e8`. The source was 168 × 38 pixels of RGBA
`(24, 60, 90, 77)`, and the worker drew `candidate-1: traffic light` for mask
bounds `(1, 2, 98, 24)`, then `candidate-2: fire hydrant` for bounds
`(31, 8, 151, 36)`. No image or masks from a dataset were used.

`aileron.png` uses the Pillow 13.0.0 default font with FreeType 2.14.3.
`bitmap.png` uses the same Pillow's default bitmap font, which the old worker
used on builds without FreeType. Tests replay the saved overlays with both
default-font configurations.

The [replay atlas](../../../scripts/foreground-aileron-10.png) contains grayscale
coverage for 10-pixel [Aileron Regular](https://dotcolon.net/fonts/aileron/)
by Sora Sagano (CC0 1.0), from Pillow 13.0.0's embedded subset with BASIC layout
and FreeType 2.14.3. It contains ASCII characters 32 through 126 in row-major
order, in 16 × 13 tiles, with each glyph drawn at `(2, 0)` with white ink and
its integer `getlength` value recorded in the PNG's `advances` text field.
