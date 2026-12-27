# Studio gaffer rigs

`lookdev_gaffer_presets.py` places and powers studio lights from a subject's world bounding box. Boxes with the same proportions get the same light angles and center irradiance at different scales. The script writes ordinary `light3d` and `lighting-rig3d` documents without rendering or creating scene geometry. See [look-development contracts](lookdev-contracts.md).

Run this example from the repository root. The output directory must be new, with an existing parent.

```bash
python scripts/lookdev_gaffer_presets.py --min -0.1 0 -0.05 --max 0.1 0.2 0.05 \
  --style product_cyclorama --ratio 4:1 --camera-azimuth-degrees 30 --output prop-lighting
```

From Python, `gaffer_rig((minimum, maximum), style)` returns the documents as exact bytes in `files`. Pass `list(result['files'].items())` to `lookdev_contracts.Registry`, then resolve `result['rig']`. Keyword arguments set the camera azimuth, contrast ratio, key irradiance and the color temperature of any light by role. Validation needs the optional `requirements-rig.txt` packages.

## Styles

| Style | Default key to fill | Lights |
| --- | --- | --- |
| `three_point_neutral` | 2:1 | Key 45° to camera left, broad fill, rim behind; all 6500 K |
| `rembrandt_dramatic` | 8:1 | Small, high 3200 K key 45° to camera left; 5600 K fill and rim |
| `butterfly_beauty` | 2:1 | High frontal key, shallow frontal fill, hair light behind |
| `rim_silhouette` | 8:1 | Two tall strips behind the subject, the left one being the key; dim frontal fill |
| `product_cyclorama` | 2:1 | Large key and fill, top light behind, and two lights that face only the backdrop |

The ratios are `2:1`, `4:1` and `8:1`. They compare the key alone with the fill alone, each metered at the subject's center with the meter facing that light.

## Placement

Azimuth 0 puts the camera on the subject's +Z side and 90° puts it on the +X side. Every distance and light size is a multiple of the bounding radius, which is half the box diagonal. Doubling the box therefore doubles the distances and sizes, quadruples the power and leaves the irradiance at the center unchanged.

The bottom of the box is taken as the floor. A light with less than 0.05 bounding radii of floor clearance is raised to that clearance. The `raised_to_clear_floor` flag reports the adjustment.

The butterfly fill sits between the camera and subject on the camera azimuth, 20° below the subject's center when there is enough floor clearance. The box's proportions determine how far the fill moves up. It can sit above the center for a flat box.

For the cyclorama style, `backdrop` gives the point and normal where the caller should put the backdrop. The rig contract holds lights only.

## Color and power

Color temperatures from 2700 K to 10000 K use Krystek's 1985 fit to the Planckian locus, converted to linear sRGB with the largest component at 1. The result is stored in `color`. The documents leave out `temperature_kelvin`, because an adapter that multiplies color by temperature would tint the light twice. The kelvin value is in each light's description and in the returned `lights` list.

Each area light is treated as a Lambertian rectangle whose watts are multiplied by its linear color. Power is solved from the exact on-axis view factor and from the color's luminance, so contrast ratios hold between warm and cool lights. By default the key gives pi W/m², at which an 18% gray card facing it reflects a scene-linear 0.18.

`color_management` is a suggestion for the `look3d` that uses the rig. It selects AgX, following the clipping measurements on [#769](https://github.com/CompleteTech-Skills/creative-studio/issues/769). Data passes should stay untransformed.

## Limits

The bounding radius must be between 0.001 m and 1000 m. The tests check the emitted documents by numerical integration. The preset does not evaluate self-shadowing, bounce light, fog or whether a light is visible in the frame.

```bash
python -m unittest discover -s tests -p 'test_rig_lookdev_gaffer.py' -v
```
