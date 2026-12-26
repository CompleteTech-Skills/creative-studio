# Streaming GLB output and image checks

`scripts/streaming_media_io.py` writes large GLB files and measures large PNG or EXR
images without holding the payload or the decoded frame in memory. It needs
`requirements-rig.txt`. No existing command uses it yet.

## Writing a GLB

```python
from streaming_media_io import StreamingGlbBuilder

with StreamingGlbBuilder(spool_dir=work_dir, max_bytes=2 * 1024 ** 3) as builder:
    positions = builder.accessor(array_or_memmap, 'VEC3', target=34962, bounds=True)
    indices = builder.accessor_blocks(index_blocks, 'SCALAR', 5125, target=34963)
    ...  # Fill builder.json as with GltfBuilder.
    builder.write('assembly.glb')
```

`StreamingGlbBuilder` is a `GltfBuilder`, and the same calls give the same bytes. The
payload goes to a temporary file in `spool_dir`, so the disk needs room for it twice until
`write` ends. Memory holds one block and the glTF metadata. The metadata grows by a small
record for each view and accessor, and its JSON may not exceed 32 MiB.

- A block with a nonfinite value, or an integer that does not fit its component type, is
  refused. A refused block, or an iterable that raises, leaves the builder as it was.
- `write` replaces the destination only after the whole file is on disk. It writes `.glb` only.
- `max_bytes` bounds the finished file. The default, 256 MiB, is the largest source that
  `read_gltf` accepts by default. A larger file needs raised limits to be read back.

It does not replace `export_gltf`, and `read_gltf` still reads a whole file.

## Measuring an image

`verify_image(path, band_rows=64)` decodes a whole PNG or EXR file, one band of rows at a
time. `measure_array(pixels, band_rows=64)` does the same for a NumPy array or memory map.
Both return a JSON-safe report:

- `width`, `height`, `bands`, `band_rows` (the largest band used) and `all_finite`
- `first_nonfinite`: the `x`, `y` and `channel` of the first NaN or infinity, counted from
  the top left of the stored image, or null
- `channels`: for each channel, its name and sample type, the minimum, maximum and mean of its
  finite samples (null if it has none), and its counts of finite, NaN and infinite samples

A NaN or infinity is a result, not an error. A damaged, truncated or unsupported file raises
`RigError`. Values are the stored samples, so color spaces and alpha are not interpreted.

| Format | Supported | Refused |
| --- | --- | --- |
| PNG | 8/16-bit grayscale or RGB, with or without alpha | palette, under 8 bits, interlaced |
| EXR | single-part scanline; half, float and uint; any channel names; uncompressed, ZIPS, ZIP | tiled, deep, multipart, subsampled; RLE, PIZ, PXR24, B44, DWA |

A file is refused if it is too small to hold the size it declares, if it has more than 65,536
rows or columns, 1,024 EXR channels or 8 GiB of decoded samples, or if a decompressed EXR chunk
or PNG stream does not match its rows exactly. A band uses at most 64 MiB, so `band_rows` is
lowered for very wide rows. Decoding needs a few times the band size.
