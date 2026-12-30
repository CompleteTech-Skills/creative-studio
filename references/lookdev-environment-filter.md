# Diffuse environment filtering

[`scripts/lookdev_environment_filter.py`](../scripts/lookdev_environment_filter.py)
provides an offline diffuse prefilter for an equirectangular environment map. It
uses the top-down, scene-linear RGB convention of
[`lookdev_hdri_gen.py`](lookdev-hdri.md): azimuth 0 is the image center, positive
azimuth runs to the right, the first row is up, and the longitude seam joins the
left and right edges. The operation does not change or own the source map.

Input and output RGB values are linear radiance values, not display-referred
colors. They are nonnegative, finite floating-point channels and remain
unclipped. Exposure is measured in stops: one stop multiplies radiance by two.
The rotation is a Y-axis rotation in degrees, following the generator's
positive-yaw direction (features move right toward increasing azimuth). The
filtered values are diffuse irradiance in the same channel basis; integrating
radiance against the cosine-weighted solid angle supplies the hemisphere
factor. If a source uses radiance in W·m⁻²·sr⁻¹, output irradiance is in
W·m⁻². The procedural generator's values use its documented scene-linear
reference scale, so its results are relative irradiance on that scale.

```python
import numpy as np
from scripts.lookdev_hdri_gen import decode_hdr, encode_hdr, render, recipe
from scripts.lookdev_environment_filter import prefilter

# Example using the existing generated HDR data and its decoder:
rows = render(recipe('physical_sky_day', width=128))
decoded = decode_hdr(encode_hdr(rows))
irradiance = prefilter(np.asarray(decoded).reshape(64, 128, 3),
                       output_width=64, output_height=32,
                       rotation_y_degrees=90, exposure_stops=1)
```

`prefilter(pixels, *, output_width=None, output_height=None,
rotation_y_degrees=0, exposure_stops=0, samples=256)` accepts an RGB or RGBA
array with shape `(height, width, channels)`. It returns a new NumPy float64
array with shape `(output_height, output_width, 3)`. With omitted output
dimensions it uses the input dimensions. Alpha, when present, is ignored.

The operation wraps longitude, treats the poles with their correct solid-angle
area, and bounds source/output dimensions and total sampling work before
allocating its result. Its output is a diffuse environment result; it does not
ingest texture files, compute specular reflections, simulate scene bounce, or
make claims about any renderer.

Offline contract tests exercise decoded generated environment data, a uniform
field with known hemispherical irradiance, a bright asymmetric feature crossing
the longitude seam under rotation, exposure doubling, resolution convergence,
and input preservation. These tests establish the numerical contract of this
operation; they are not renderer or scene-lighting demonstrations.
