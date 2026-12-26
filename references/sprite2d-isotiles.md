# Auto-tile and isometric tile packs

`scripts/sprite2d_isotiles.py` assembles finished PNG artwork into tile packs for 2D
environments. It needs only Pillow, makes no network or provider call, and gives the
same pixels for the same input. It does not draw or approve art, and it is not a map editor.

```sh
python scripts/sprite2d_isotiles.py autotile --set 47 --template STRIP.png --tile-width 32 --tile-height 32 --output NEW_DIR
python scripts/sprite2d_isotiles.py autotile --set 16 --tiles TILE_DIR --output NEW_DIR
python scripts/sprite2d_isotiles.py isometric --source GRASS.png --source WATER.png --tile-width 64 --output NEW_DIR
```

`NEW_DIR` must not exist. It appears complete or not at all. A failure prints a JSON
error to stderr and exits with status 2.

| File | Contents |
| --- | --- |
| `tiles.png` | The atlas. Fully transparent pixels are stored as `(0, 0, 0, 0)`. |
| `tilepack.json` | Tile positions, masks, verification results, source hashes and Godot names |
| `tiles.tsj` | A Tiled tileset, with a terrain set or an isometric grid |

## Auto-tiles

A set bit means that the neighbor on that side has the same terrain.

| Set | Bits | Atlas |
| --- | --- | --- |
| 16 | top 1, right 2, bottom 4, left 8 | 4 by 4 |
| 47 | clockwise from the top: top 1, top right 2, right 4, bottom right 8, bottom 16, bottom left 32, left 64, top left 128 | 8 by 6, last cell empty |

In the 47-tile set a corner counts only when both sides next to it are set, which reduces
256 masks to 47. `mask_to_index` in `tilepack.json` accepts the unreduced mask. Tiles are
stored in ascending mask order.

`--template` takes one horizontal strip of five tiles and cuts every tile of the set from
their quarters:

1. `isolated`: no neighbors.
2. `vertical`: neighbors above and below.
3. `horizontal`: neighbors left and right.
4. `cross`: all four sides, no corners, so it has four inner corners.
5. `full`: all eight neighbors.

A 16-tile mask cannot describe diagonal neighbors, so its tiles always draw inner corners
and the strip can leave out `full`. Use the 47-tile set for solid areas. Quarters must
agree where they join: a template whose tiles differ along the center lines is rejected.

`--tiles` takes a directory with one finished `MASK.png` for each mask of the set, using
the reduced masks for 47 tiles. In a 16-tile set, a solid tile for mask 15 can have
different borders from the corridor tiles it connects to. Both seam rules reject such
a set because mask 15 must be interchangeable with those tiles at the join.

### Seam rules

Borders that can meet, those with the same corners at both ends, are compared exactly in
RGBA after the atlas has been encoded and decoded again. Any difference rejects the pack.

- `identical` (default): the two facing pixel lines are the same, so a pixel line appears
  twice at each join.
- `interchangeable`: for textures that wrap without a repeated line. All tiles that can
  stand on one side of a join have the same border there, so every join looks like the
  one in the source. Whether that join looks continuous is not judged.
  `facing_difference_px` counts the pixels that differ across it.

## Isometric tiles

Tiles are twice as wide as they are high, and the width is a multiple of 4. Sources must
already be drawn in 2:1 projection and be opaque inside the diamond. They must have the
exact tile size, unless `--origin X Y` selects a crop in larger ones.

- `--edge pixel` (default) keeps each pixel whose center is inside the diamond. Tiles
  placed `diamond.step` apart cover every pixel exactly once. Use it for floors.
- `--edge antialiased` stores exact area coverage, 64 or 191 on the edge pixels. Neighbors
  add up to 255, but ordinary alpha blending does not add, so a floor shows faint lines
  between tiles. Use it for single tiles, or with an additive compositor.

`diamond.coverage_error_px` is measured on the decoded atlas and is always 0 in a pack.

## Editors

`tiles.tsj` follows Tiled's JSON map format 1.10. Unset sides and corners stay unmarked, as
Tiled expects for terrain that ends in empty space, so the isolated tile has no entry. For
Godot 4, `tilepack.json` names the tile shape, the terrain mode and the peering bits of
every tile; it is not a Godot resource, so an import script has to apply them. The packs
have not been opened in either editor.

## Limits

Sources are still 8-bit PNG files of at most 64 MiB and 2,000,000 pixels. 16-bit files are
rejected rather than rounded. Auto-tiles are 2 to 512 pixels per side, isometric tiles 4 to
1,024 wide with at most 64 in a pack, and an atlas has at most 16,000,000 pixels. Color
profiles are not applied or kept.
