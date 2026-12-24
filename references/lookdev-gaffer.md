# Studio gaffer rigs

`lookdev_gaffer_presets.py` places and powers studio lights from a subject's world bounding box, so a 0.2 m prop and a 2 m character get the same lighting. It writes ordinary `light3d` and `lighting-rig3d` documents, described in [look-development contracts](lookdev-contracts.md). It renders nothing and creates no scene geometry.

```bash
python scripts/lookdev_gaffer_presets.py --min -0.1 0 -0.05 --max 0.1 0.2 0.05 \
  --style product_cyclorama --ratio 4:1 --camera-azimuth-degrees 30 --output output/prop-lighting
```

From Python, `gaffer_rig((minimum, maximum), style)` returns the documents as exact bytes in `files`. Pass `list(result['files'].items())` to `lookdev_contracts.Registry`, then resolve `result['rig']`. Keyword arguments set the camera azimuth, contrast ratio, key irradiance and the color temperature of any light by role. Validation needs the optional `requirements-rig.txt` packages.

## Styles

| Style | Default key to fill | Lights |
| --- | --- | --- |
| `three_point_neutral` | 2:1 | Key 45° to camera left, broad fill, rim behind; all 6500 K |
| `rembrandt_dramatic` | 8:1 | Small, high 3200 K key 45° to camera left; 5600 K fill and rim |
| `butterfly_beauty` | 2:1 | Key high above the camera axis, fill below it, hair light behind |
| `rim_silhouette` | 8:1 | Two tall strips behind the subject, the left one being the key; dim frontal fill |
| `product_cyclorama` | 2:1 | Large key and fill, top light behind, and two lights that face only the backdrop |

The ratios are `2:1`, `4:1` and `8:1`. They compare the key alone with the fill alone, each metered at the subject's center with the meter facing that light.

## Placement

Azimuth 0 puts the camera on the subject's +Z side and 90° puts it on the +X side. Every distance and light size is a multiple of the bounding radius, which is half the box diagonal. Doubling the box therefore doubles the distances and sizes, quadruples the power and leaves the irradiance at the center unchanged.

The bottom of the box is taken as the floor. A light that would reach below it is raised until it clears it, and `raised_to_clear_floor` reports this. For a small prop, the butterfly fill then sits almost level with the subject, so check that it stays out of the shot.

For the cyclorama style, `backdrop` gives the point and normal where the caller should put the backdrop. The rig contract holds lights only.

## Color and power

Color temperatures from 2700 K to 10000 K use Krystek's 1985 fit to the Planckian locus, converted to linear sRGB with the largest component at 1. The result is stored in `color`. The documents leave out `temperature_kelvin`, because an adapter that multiplies color by temperature would tint the light twice. The kelvin value is in each light's description and in the returned `lights` list.

Each area light is treated as a Lambertian rectangle whose watts are multiplied by its linear color. Power is solved from the exact on-axis view factor and from the color's luminance, so contrast ratios hold between warm and cool lights. By default the key gives pi W/m², at which an 18% gray card facing it reflects a scene-linear 0.18.

`color_management` is a suggestion for the `look3d` that uses the rig. It selects AgX, following the clipping measurements on [#769](https://github.com/CompleteTech-Skills/creative-studio/issues/769). Data passes should stay untransformed.

## Limits

These are geometric and photometric calculations, tested against the emitted documents by numerical integration. No renderer has confirmed the values. Self-shadowing, bounce light, fog and whether a light is visible in the frame are not evaluated.

```bash
python -m unittest discover -s tests -p 'test_rig_lookdev_gaffer.py' -v
```
