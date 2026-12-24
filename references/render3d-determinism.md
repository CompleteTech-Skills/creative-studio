# Comparing CPU and GPU renders

Cycles can render the same scene on a CPU and a GPU with tiny floating-point
differences. The images look identical, but their PNG files have different
hashes. `scripts/render3d_determinism.py` ([issue #684](https://github.com/CompleteTech-Skills/creative-studio/issues/684))
compares two PNG files under a policy that the caller names.

| Policy | Allowed pairs | Admits |
| --- | --- | --- |
| `exact-hash` | Any | Identical file bytes (SHA-256) only |
| `bounded-perceptual` | One CPU and one GPU render, same `blender_version` | `rmse_rgba <= 0.005`, `global_ssim >= 0.995` and `silhouette_iou >= 0.99` |

Every other pair keeps `exact-hash`: repeat renders on one device, two GPU
backends, two driver versions or two Blender versions. Asking for
`bounded-perceptual` on such a pair raises an error, so an exact check can't be
weakened by accident.

```python
from render3d_determinism import compare_renders, provenance

report = compare_renders(
    'cpu.png', 'optix.png', policy='bounded-perceptual',
    baseline_provenance=provenance('cpu', '4.5.3 LTS'),
    candidate_provenance=provenance('optix', '4.5.3 LTS', '580.95.05'))
```

`report['admitted']` is the verdict and `report['failures']` names each limit
that was missed. The report also holds both file hashes, both provenance tags
and, for `bounded-perceptual`, the measurements.

## Provenance tags

- `device_backend`: `cpu`, `cuda`, `optix` or `metal`
- `driver_version`: required for a GPU, `None` for a CPU. Metal has no separate
  driver, so record the macOS version.
- `blender_version`: compared as text, so record it the same way on both sides

Each version must contain a digit, so a placeholder such as `unknown` is rejected.
The caller supplies these tags. The module does not detect or verify them.

## Measurements

All values use a 0 to 1 scale. Color is multiplied by alpha first, so color
hidden under transparent pixels does not count.

- `rmse_rgba`: root mean square difference over all four channels
- `global_ssim`: structural similarity of luma, with one window over the image
- `silhouette_iou`: overlap of the areas with at least 50% alpha
- `max_abs` and `changed_pixel_fraction`: reported, with no limit

## Limits

- `silhouette_visible` is false when alpha outlines nothing, as in a render with
  an opaque background. The IoU is then 1 by construction. Render with a
  transparent film to check the outline.
- The limits cover the whole image. A defect of a few pixels in a large frame
  can stay under them, so read `max_abs` and `changed_pixel_fraction` too.
- A nearly flat image has little structure, so SSIM rejects even faint noise.
- Only 8-bit PNG is measured, up to 7680 x 4320 pixels. Pillow truncates 16-bit
  PNG, so those files are rejected.
- `exact-hash` covers the whole file. Blender can write the date and render time
  into PNG metadata, so turn that metadata off when comparing repeat renders.
- The tests use generated images. No Blender CPU or GPU render has been compared
  with this module yet, and an admitted pair is not visual approval.
