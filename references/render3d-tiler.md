# Tiled Cycles renders

`scripts/render3d_tiler.py` splits one large Cycles frame into overlapping tiles, keeps every finished tile, and joins them into one PNG or EXR at the exact planned size. Use it when a 4K or 8K frame exceeds a worker's time or GPU memory limit.

It plans, verifies, stores and joins tiles. It does not start Blender, choose workers or change Cycles' own internal tiling. A trusted worker renders each job, for example the pool proposed in [#773](https://github.com/CompleteTech-Skills/creative-studio/issues/773).

## Commands

```bash
python scripts/render3d_tiler.py plan --settings settings.json --source scene.blend --grid 2x2 --overlap 32 --work WORK_DIR
python scripts/render3d_tiler.py status --work WORK_DIR
python scripts/render3d_tiler.py checkpoint --work WORK_DIR --index 0 --image RENDERED_TILE.png
python scripts/render3d_tiler.py stitch --work WORK_DIR --output frame.png
```

`settings.json` holds the existing Render3D `RenderSettings` record. Results are printed as JSON with `"ok": true`. Failures go to standard error as `{"ok": false, "error": ...}` with exit code 2. Install `requirements-rig-test.txt` for NumPy, jsonschema and Pillow.

Inside Blender 4.5, with `scripts/` on `sys.path`, a worker renders one tile like this:

```python
import json
from render3d_tiler import apply_tile

plan = json.load(open('WORK_DIR/plan.json'))
apply_tile(bpy.context.scene, plan, 0)
bpy.context.scene.render.filepath = 'RENDERED_TILE.png'
bpy.ops.render.render(write_still=True)
```

From Python, `render_tiles(work, plan, render)` runs the whole loop: it calls `render(plan, index, path)` for each pending tile only.

## How tiles are laid out

- Tile cores divide the frame into whole pixels, so uneven sizes work. Each inner edge then grows by `overlap_px`, so neighbours share a zone of twice that width. A tile must be at least that wide and high.
- Blender stores border fractions as 32-bit floats and rounds down. A plain `pixel / width` therefore starts one pixel early at some edges for most widths. The job aims a quarter pixel further in, which selects the exact pixel for every size up to 16,384.
- Regions count from the top left. The `border` values count rows from the bottom, as Blender does.

`apply_tile` replaces the scene's resolution, border, image format, samples, seed, view transform, look, exposure and gamma with the planned values. It turns off adaptive sampling, the render time limit, dithering and stamps, because each would make a tile differ from the same pixels of a whole render. It refuses scenes with compositing, sequencer strips or multiview, since those work on whole frames: apply them after stitching. A `gpu-required` plan needs a Cycles GPU device already enabled in the worker.

## Resuming

`WORK_DIR` holds `plan.json` and `tiles/`. A tile is decoded and checked against its job, then written by atomic rename, and its receipt is written last. An interruption at any point leaves the tile either finished or pending. `status` hashes every stored tile again. A missing, changed or foreign tile is pending and is rendered again.

The plan is bound to the settings, grid, overlap, frame number and the SHA-256 of `--source`. A changed scene needs a new directory. The digest covers that one file only, so pack external textures and libraries into the `.blend`, or use a frozen `snapshot.json`. A killed process can leave a `.staging-*` folder behind, which is safe to delete.

## Joining

Overlaps are cross-faded with a smoothstep ramp. Where two tiles agree, the result is bit-identical to them. Without denoising, Cycles tiles agree exactly on the CPU, so the overlap only matters for denoised renders. OIDN sees each tile separately, so denoised overlaps differ slightly and the fade hides the step. Denoised plans must use an overlap above zero.

PNG tiles are blended in their display encoding, weighted by alpha. EXR tiles are blended in linear light with the associated alpha that Blender writes. The output has no metadata from the tiles. An existing output file is never replaced.

## Limits

- Cycles, the combined pass, 8 or 16-bit PNG and 16 or 32-bit EXR (ZIP or uncompressed scanlines).
- Up to 16,384 pixels per side, 1,024 tiles, 16 million pixels per tile and 64 million pixels per row of tiles. Stitching holds one row of tiles in memory, not the whole frame.
- EXR plans need exposure 0, because EXR output stays scene-linear.
- Mixing CPU and GPU workers in one frame can leave visible differences between tiles. Nothing here detects that.

## Tests

```bash
python -m unittest discover -s tests -p 'test_render3d_tiler.py' -v
HATCH_RENDER3D_TILER_BLENDER_TEST=1 HATCH_BLENDER=PATH_TO_BLENDER python -m unittest discover -s tests -p 'test_render3d_tiler.py' -v
```

The second command renders the same scene whole and in 3x2 tiles and compares every pixel.
