# Warm Blender worker pool

`scripts/blender_worker_pool.py` keeps one or more headless Blender 4.5 processes
running, so that consecutive frames skip Blender's startup and the scene load. It is a
local Python API for one host process, on Linux and macOS.

```python
from blender_worker_pool import BlenderWorkerPool

with BlenderWorkerPool(size=2, timeout=300, memory_bytes=4 * 1024**3) as pool:
    for frame in range(1, 9):
        pool.render_frame('turntable.blend', f'out/{frame:04d}.png', frame=frame)
    pool.eval_geonodes('turntable.blend', 'Rock', frame=1)
```

Set `HATCH_BLENDER` or pass `executable`. Methods block; call them from several threads
to use several workers. A scene goes to a worker that already holds it when one is free.

```bash
python -m unittest discover -s tests -p 'test_rig_blender_worker_pool.py' -v
# Real renders, warm against cold:
HATCH_BLENDER_POOL_TEST=1 HATCH_BLENDER=<blender> python -m unittest discover -s tests -p 'test_rig_blender_worker_pool.py' -v
```

## Protocol

One JSON object per line, at most 64 KiB, over the worker's stdin and stdout. There is no
socket. A request is `{"id", "command", "params"}`; the reply repeats the `id` with
`"ok": true` and a `result`, or `"ok": false` and an `error`.

| Command | Parameters |
| --- | --- |
| `ping` | none |
| `load_scene` | `path` |
| `render_frame` | `output`, `frame`; optional `width` with `height`, `samples`, `camera` |
| `eval_geonodes` | `object`, `frame` |
| `shutdown` | none |

Both sides check requests against this table, and nothing in it is evaluated as code. The
worker moves Blender's own printing to a log, so it cannot mix with replies. Lines before
the first one that carries the worker's random token are skipped as Blender's banner.

## Failures

| Code | Meaning | Worker |
| --- | --- | --- |
| `BLENDER_POOL_TIMEOUT` | the task, scene load included, passed `timeout` | killed and replaced |
| `BLENDER_POOL_MEMORY` | resident memory passed `memory_bytes` | killed and replaced |
| `BLENDER_POOL_CRASH` | the process ended or closed its pipe | replaced |
| `BLENDER_POOL_PROTOCOL` | an invalid, overlong or mismatched reply | killed and replaced |
| `BLENDER_POOL_START` | no valid hello within `start_timeout` | killed; the next task starts another |
| anything else | Blender refused or failed this task | kept; the scene is loaded again |

The first five raise `WorkerFault`, whose report holds the exit code and the end of the
worker's log. The pool never repeats a failed task by itself. `pool.recycled` counts
replacements by cause. A worker that ends a successful task above its memory cap is
replaced after its result is returned.

`close()`, or leaving the `with` block, waits for running tasks, asks each worker to shut
down and kills one that does not. If the host dies, each worker stops when its input
closes, after the task it is on; a killed host can leave a `hatch-blender-pool-*` directory
in the temporary directory.

## Scenes and results

- Every task sets the frame, size, samples and camera again, so one task's settings do not
  reach the next. An edited `.blend` is loaded again.
- Scenes open with script execution off. Scenes with OSL script nodes, Freestyle Python
  mode, linked libraries, unpacked media or file import nodes are refused: a warm worker
  would not notice later changes to those files. Compositor File Output nodes are dropped
  from the copy in memory, and the sequencer is off.
- Blender writes into the worker's private directory. The PNG's structure is checked, its
  text and time chunks, which name local paths, are removed, and it is then moved to the
  destination without replacing an existing file.
- `eval_geonodes` measures the object after all its viewport modifiers. Bounds are in the
  world, in the repository's Y-up basis. `mesh_sha256` covers local positions and topology
  in Blender's own order. Instances are counted, not merged into the mesh.

## Not covered

- Memory is read every 0.05 seconds (every second on macOS), so a very fast allocation can
  pass the cap for a moment. It counts the Blender process, not its children.
- Simulations depend on the frames evaluated before them. Bake them first.
- External disk caches of a baked simulation are not checked for changes.
- Blender opens an untrusted `.blend` in its native parser. The process limits here are not
  a security sandbox.
- Choosing between CPU and GPU workers is separate work
  ([#778](https://github.com/CompleteTech-Skills/creative-studio/issues/778)), as are durable
  render jobs ([#95](https://github.com/CompleteTech-Skills/creative-studio/issues/95)).
