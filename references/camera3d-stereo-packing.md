# Pack stereo images

`camera3d_stereo.py pack` combines two existing RGB PNG eye images. It does not
render cameras, estimate disparity or encode video. The SBS, top-bottom and
Dubois anaglyph pixels are produced by `camera3d_stereo_pack.pack`.

```sh
python scripts/camera3d_stereo.py pack \
  --left renders/left.png --right renders/right.png \
  --mode sbs --destination review-sbs.png

python scripts/camera3d_stereo.py pack \
  --left renders/left.png --right renders/right.png \
  --mode tb --half --order right-first --destination review-half-tb.png

python scripts/camera3d_stereo.py pack \
  --left renders/left.png --right renders/right.png \
  --mode anaglyph_dubois --destination review-anaglyph.png
```

`--mode` accepts `sbs`, `tb` or `anaglyph_dubois`. SBS places the first eye on
the left and the second on the right. Top-bottom places the first eye above the
second. The default `--order left-first` follows the usual left-eye-first
layout; `--order right-first` reverses only the placement in SBS and top-bottom
layouts. Dubois always uses the left image for the red-filter matrix and the
right image for the cyan-filter matrix, regardless of order.

Without `--half`, each eye keeps its input size: SBS is twice the input width,
top-bottom is twice the input height, and anaglyph is the input size. `--half`
reduces only the packing axis of each SBS or top-bottom eye by one half using a
box filter, so the combined output has the original input dimensions. The
halved axis must have an even input size. Anaglyph is always full-size and
rejects `--half`.

Both inputs must be single-frame, 8-bit RGB PNG files with identical,
non-empty dimensions. The command checks PNG format, frame count, dimensions,
individual input byte sizes and the aggregate pixel budget before decoding the
images. Each input may be at most 256 MiB, each dimension at most 16,384
pixels, and the two inputs plus output together may use at most 16,777,216
pixels. A truncated or otherwise invalid PNG is rejected. Other color modes,
alpha channels and differing eye sizes are not converted implicitly.

The destination must not already exist. On success the command publishes one
complete PNG there; validation, capability discovery and a failed packing run
do not leave a partial destination. The command needs the image dependencies
used by the packing module; `capabilities` and `validate` remain usable without
importing those imaging libraries.

Stereo packing operates on supplied images only. It does not solve disparity,
reproject views, determine comfort or make a visual quality judgment. See
[stereo contracts](camera3d-stereo-contracts.md) for rendering and eye
placement requirements.
