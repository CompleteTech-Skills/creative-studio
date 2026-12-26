# 2D character to 3D card rig

`cards-from-decomp` turns a [character decomposition](character-decomposition.md)
into a cutout rig for 3D scenes: one flat, textured card per component, stacked in
depth, with one bone at each 2D pivot. The result is a GLB that
[`rig.py`](3d-rigging.md) and other glTF tools can pose and animate.

```bash
python -m pip install "Pillow>=10.1" -r requirements-rig.txt
python scripts/bridge_2d3d.py cards-from-decomp \
  --decomp-dir output/decomposed-character --destination output/character-cards
python scripts/rig.py import --model output/character-cards/CHARACTER_ID.glb --run-dir output/character-rig
python scripts/rig.py validate --run-dir output/character-rig
```

The import keeps the skeleton and the skin, so do not run `rig.py auto` on it.

| Option | Meaning |
| --- | --- |
| `--decomp-dir` | A decomposition run, or an exported package directory. It is only read. |
| `--destination` | A new directory outside the source. It receives `<character id>.glb`. |
| `--layer-spacing` | Meters between two `z_index` steps, 0.000001 to 10 (default 0.01). |
| `--scale-meters` | Height of the visible character in meters, 0.001 to 1000 (default 1). |
| `--allow-unreviewed` | Accept a decomposition that is not fully approved, and warn. |

The report on stdout lists every card with its bone, depth, pivot and alpha mode, the
source hashes, the pixel scale and any warnings. A failure prints a JSON error to
stderr, with a code such as `BRIDGE_UNREVIEWED`, and exits with status 2. The same
decomposition, options and package versions always give the same bytes.

## Review

Every source file, hash and pixel check of the decomposition must pass. Without
complete component approval the command refuses, unless `--allow-unreviewed` is
given. A rejected component is always refused. Approving the 2D parts does not
approve the 3D rig: its own review starts as pending.

## Geometry

- **Axes:** +Y up, the character faces +Z, and the right side of the picture is +X.
  The lowest visible pixel is at Y = 0 and the character is centered on X = 0.
- **Depth:** a card lies at `z_index × layer spacing`. Components with the same
  `z_index` are drawn in ID order, so each later one moves forward by a fraction of
  one step. Leftover pixels that belong to no part lie one step behind the character.
- **Cards:** each card is the component's bounding rectangle, visible from both sides.
  The texture has the component's exact pixels and alpha. Fully transparent pixels
  take the color of a visible neighbor, because filtering would otherwise draw a
  dark line around every part.
- **Alpha:** `MASK` with a cutoff of 0.5 when every pixel is either opaque or fully
  transparent, otherwise `BLEND`. Blended cards are stored from back to front, which
  suits a camera in front of the character; from behind, some viewers sort them wrongly.
- **Filtering:** nearest for decompositions marked as pixel art, otherwise linear with
  mipmaps.

## Skeleton

`cards.root` stands on the ground. Every component has a bone with its own ID, placed at
its pivot and parented like the component. All vertices of a card follow that one bone
with weight 1. Bones have no rest rotation, so turning a bone by an angle about Z turns
its card, and every child, by that angle around the 2D joint.

A component without an authored pivot uses the decomposition's suggested point, or the
center of its box. The report marks it as `suggested` or `center` and warns, because the
joint is a guess.

## Limits

- Cards are flat. Nothing reconstructs the back or the volume of the character.
- Only observed pixels are used, also when the decomposition has reconstructed artwork.
  A turned limb or a side view can therefore show holes where another part covered it.
- The native preview of `rig.py render` does not read textures yet
  ([#683](https://github.com/CompleteTech-Skills/creative-studio/issues/683)). Use
  Blender, `rig.py review-ui` or another glTF viewer to see the artwork.

## Checks

```bash
python -m unittest discover -s tests -p 'test_rig_bridge_cards.py' -v
python scripts/rig.py export-validate --file output/character-cards/CHARACTER_ID.glb
python scripts/test_rig_gate.py compatibility
```

`export-validate` needs Node and the tools from `npm ci --ignore-scripts --prefix tools/rig`.
