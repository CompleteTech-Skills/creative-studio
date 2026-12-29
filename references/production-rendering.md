# Production rendering, local review, and editor handoff

The reference renderer turns a validated production project into indexed RGBA PNG frames and a sample-counted PCM WAV master. Those files, their exact dependency manifest, and the authored integer-frame edit are the timing authority. The browser preview and optional movie support review; the editor handoff supplies editable raster drawings and an animation sequence. None of these operations submits a visual approval. Implementation: [`production_render.py`](../scripts/production_render.py), [`production_adapter.py`](../scripts/production_adapter.py), and [`production-preview.js`](../assets/production-preview.js).

## Contents

- [Render a shot or scene](#render-a-shot-or-scene)
- [Coordinate, layer, and color contract](#coordinate-layer-and-color-contract)
- [Exact timing, audio, and optional movies](#exact-timing-audio-and-optional-movies)
- [Loudness and peak limiting](#loudness-and-peak-limiting)
- [Captions for dialogue](#captions-for-dialogue)
- [Resume, dependency reuse, and resource bounds](#resume-dependency-reuse-and-resource-bounds)
- [Review actual output locally](#review-actual-output-locally)
- [Portable editor handoff](#portable-editor-handoff)
- [Synthetic foley](#synthetic-foley)
- [Reproduce focused checks](#reproduce-focused-checks)

## Render a shot or scene

Run commands from the repository root with the Python environment described in [`requirements-test.txt`](../requirements-test.txt). Pillow and defusedxml are required for OpenRaster handoff. FFmpeg and ffprobe are optional local executables for movie creation; rendering PNG/WAV masters does not require them or a network service.

```bash
python scripts/production.py validate --project examples/production-pilot/project.json

python scripts/production.py render \
  --project examples/production-pilot/project.json \
  --scene seed-exchange \
  --destination work/seed-exchange

python scripts/production.py render \
  --project examples/production-pilot/project.json \
  --scene garden-promise \
  --destination work/garden-promise --video

python scripts/production.py render \
  --project examples/production-pilot/project.json \
  --shot exchange \
  --destination work/exchange --max-frames 24
```

The last command limits newly rendered shot frames per invocation. Repeat it to continue; omit `--max-frames` to finish. A cache hit does not consume this work allowance. Partial output is explicitly marked, and a partial shot cannot be accepted as a complete audiovisual master. Scene rendering proceeds shot by shot; interruption leaves owned shot checkpoints that the same command can resume.

The default retains separate screen-space raster layers for visibility review and OpenRaster export. `--no-layers` reduces output storage and supplies flattened frames only. Choose the default when a layered editor handoff is needed. It is safe to rerun the same destination with layers enabled; entries missing required layers are regenerated.

| Output | Meaning |
| --- | --- |
| `render-manifest.json` | Project/scene/shot identity, renderer identity, exact dependencies, frame indices, hashes, layer records, timing, events, interactions, dialogue, audio, and completion status |
| `frames/000000.png`, etc. | One actual RGBA PNG for each rendered integer frame |
| `layers/<hash>.png` | Content-addressed transparent layers with transforms, masks, opacity, and camera already applied |
| `audio.wav` | Exact-duration signed 16-bit PCM master; silent intervals are represented explicitly |
| `preview.html` | Local review page containing the manifest and script; it references the retained PNG/WAV files |
| `shots/<shot-id>/` | A scene's independently resumable shot render caches |
| `review.mp4` and its receipt | Optional encoded movie and actual FFmpeg/ffprobe verification evidence |

For a compact or archived example, first restore its complete project using the commands in [`production-operations.md`](production-operations.md). Restored paths and hashes are checked before the same render commands are used.

## Coordinate, layer, and color contract

All authored coordinates are pixels with X increasing right and Y increasing down. A character's fixed world scale is `shot.cast_scale * character.relative_scale`. Component drawing variants share their declared canvas and pivot; the renderer does not independently fit or resize performance frames. This preserves proportions during drawing changes, acting, and locomotion. The public construction and timing schema is documented in [`production-contracts.md`](production-contracts.md).

An actor's world position combines its shot position, accumulated completed clip displacement, the current clip's root motion, and an additive shot root offset. A root component attaches its pivot at its authored offset from that position. A child attaches its own pivot to its parent's named source-space anchor plus its authored and animated offsets. Parent rotation and scale therefore affect the child through the hierarchy. Positive rotation is clockwise in this Y-down coordinate system. Visibility is inherited: hiding a parent also hides its descendants.

The four independent performance channels are `body`, `face`, `gaze`, and `mouth`. Shot overrides replace only the properties they author; an independently keyed mouth can change while the body loop and head rotation continue. Selected costume drawings and explicit drawing overrides are resolved before rasterization. A full-frame replacement suppresses that actor's component raster layers only over its half-open interval. It retains actor position and scale and leaves the underlying rig's world anchors available for contact inspection. Its picture still needs to be authored and reviewed against those anchors.

Each source is hash-checked before use. An image-local mask multiplies alpha before transformation. Bilinear and bicubic affine filtering operates on premultiplied color to avoid transparent-edge color fringes, then returns straight RGBA. Nearest-neighbor preserves exact nearest sampling. Compositing uses 8-bit encoded-sRGB source-over; it is not a linear-light or ICC color-management pipeline. Lighting direction and unchanged color-treatment declarations are planning metadata; the renderer does not synthesize new lighting or paint.

Layers draw in ascending Z, using declaration order to break ties. Character layers use instance Z plus component Z, so authored components may interleave with props or other actors. The camera maps a world point to `zoom * (point - camera_position)`. Scenery's parallax value multiplies camera translation, while its zoom remains the camera zoom. Camera pan and zoom are evaluated at exact frames and checked against declared bounds.

An attached prop follows its owner's evaluated world anchor. Its own source pivot is placed there, with its explicit prop rotation track. The prop keeps its own world scale and orientation; a hand's rotation does not automatically rotate the prop. This is intentional and requires authored rotation when a turning prop is desired. Ownership changes check both attachments at the change frame and reject a jump over two world pixels. A shared interaction additionally checks the prop and all participants against its explicit target and tolerance.

Contact metadata does not solve inverse kinematics or automatically pin feet. Author stance compensation, then measure actual world-space sole drift through the composed clip root, shot root, hierarchy, and scale. The synthetic regression reel and pilot tests use that geometry. A visually convincing contact or grasp still needs inspection of the actual artwork.

```python
from production_contracts import load_project
from production_render import evaluate_frame, render_frame

bundle = load_project("examples/production-pilot/project.json")
state = evaluate_frame(bundle, "exchange", 84)
print(state["instances"]["milo"]["components"]["hand-right"]["anchors"]["grip"])
print(state["props"]["seed-packet"]["owner"])
image, state = render_frame(bundle, "exchange", 84)
image.save("work/shared-contact.png")
image.close()
```

Use `PYTHONPATH=scripts` for Python API examples. Callers normally pass a bundle returned by `load_project`, or a project path; mutating a loaded dictionary is a test/authoring operation and does not replace schema validation when saving it.

## Exact timing, audio, and optional movies

A duration of N frames displays indices 0 through N−1. Frame n occupies `[n / fps, (n + 1) / fps)`. Scene assembly preserves shot order and exact cut boundaries. Frame rates are stored as integer numerator/denominator pairs, so a rate such as `30000/1001` does not accumulate decimal timing error.

Audio accepts hash-bound uncompressed signed 16-bit PCM WAV, mono or stereo, at one common rate from 8–192 kHz. Convert an incompatible source explicitly before import; the mixer does not secretly resample it. Each frame boundary maps to the nearest integer sample at `frame * sample_rate * fps_denominator / fps_numerator`, with ties rounded upward using integer arithmetic. At 12 fps and 48 kHz, one frame is exactly 4,000 sample frames.

Mixing uses blocks of at most 4,096 sample frames. It honors source intervals, track placement, gains from 0 to 4, and silence padding; it records source hashes, source/start/end sample indices, rational gains, and clipped channel samples. Mono sources are copied to both output channels; stereo-to-mono explicitly averages channels. Gains use deterministic nearest-integer rounding. The WAV header, actual terminal PCM payload, rate, channel count, hash, and exact duration are checked offline. Mouth cues are authored timing data, not an automatic phoneme analysis or a lip-sync verdict.

The renderer rejects a planned WAV larger than the reader's 512 MiB bound before creating output or changing an existing/partial WAV. This is a tighter limit than the independent maximum sample-count bound for some rate/channel/duration combinations.

```bash
PYTHONPATH=scripts python -c \
  "from production_render import validate_render; print(validate_render('work/seed-exchange'))"

PYTHONPATH=scripts python -c \
  "from production_render import mux_video; print(mux_video('work/seed-exchange'))"
```

Movie creation runs the available FFmpeg with one encoder thread, explicit H.264/AAC settings, and the manifest's rational frame rate. ffprobe then verifies the actual decoded frame count, frame rate, and audio duration. AAC duration is allowed one 1,024-sample packet of codec tolerance; exact PCM timing remains in the WAV. The receipt records the source manifest, resulting file hash, tools, and observed measurements. Identical PNG/WAV inputs and renderer identity are deterministic; encoded movie bytes are not promised identical across different FFmpeg builds.

## Loudness and peak limiting

Mastering is optional. Add either option to `render` to master the final mix. For the pilot example, restore the project first.

```bash
python scripts/production_sources.py restore-pilot --destination output/milo-luma
python scripts/production.py render \
  --project output/milo-luma \
  --scene seed-exchange \
  --destination work/seed-exchange --target-lufs -16.0 --ceiling-dbfs -1.0
```

`--target-lufs` (-40 to -5) applies one gain to the whole mix. `--ceiling-dbfs` (-20 to 0, default -1 when only a target is given) limits its peaks and works alone. The limiter receives the unclipped sum of overlapping tracks. It has a 3 dB soft knee, starts about 5 ms before a peak, recovers over about 32 ms and gives both channels the same gain. The ceiling uses a true-peak measurement at four times the sample rate. A meter with finer oversampling can read above that ceiling, especially on bright or noisy sounds. Brief noise bursts can differ by more than 1 dB.

The processor measures each written file. For audible mixes it accepts a result only within 1 LU of any requested target and at or below the ceiling. If the bounded gain search finds no such result under the ceiling, it returns `AUDIO_TARGET_UNREACHABLE`. A ceiling can make the target unreachable for a mix with a few loud hits in near silence. A very quiet mix can also hit the 40 dB gain limit. Digital silence passes through unchanged. A requested target fails if the mix contains sound and its loudness is undefined, for example when every measurement block falls below the meter's absolute gate.

Before drawing any frames for a mastered render, the renderer checks the one-hour limit, the project’s `max_work_bytes` budget, the track count and sample rates, and the size of each output WAV. If mastering fails after frames have been drawn, the renderer discards the staged WAV and keeps the frames for reuse. Retrying in a previously completed folder can return its manifest to `partial` until a successful render completes it again.

`audio.mastering` in the manifest records the settings, gain, largest reduction, levels before and after, and how many samples the plain mix would have clipped. For a scene, only the assembled mix is mastered. Each shot keeps its plain WAV. Render again without the options to get the plain mix back.

The standalone `measure` and `master` commands need only Python. The `master` command requires a new destination and writes the PCM audio without extra metadata chunks. Both accept uncompressed signed 16-bit PCM WAV files with one or two channels, sample rates from 8 to 192 kHz, a file size of at most 512 MiB, and a duration of at most one hour.

```bash
python scripts/production_audio_dsp.py measure --input work/seed-exchange/audio.wav
python scripts/production_audio_dsp.py master --input voice.wav --destination voice-mastered.wav --target-lufs -16.0
```

For 48 kHz stereo, allow roughly 0.1–0.2 seconds of processing per second of audio for measurement and roughly 0.2–1.3 seconds for mastering. Times vary with the material, machine and number of passes. The audio processing runs without progress updates.

`lufs_approx` follows the K-weighting and gating of ITU-R BS.1770-4. It counts a mono file as one channel, so the same sound in stereo reads 3 LU louder. A clip under 0.4 seconds is shorter than one gating block and is measured as if it repeated. These are measurements of the PCM samples.

## Captions for dialogue

Export a scene's or shot's dialogue as SubRip and WebVTT. The project must be complete, so restore an archived example first; rendering it is not required:

```bash
python scripts/production_sources.py restore-pilot --destination output/milo-luma
python scripts/production_subtitles.py \
  --project output/milo-luma \
  --scene seed-exchange \
  --destination work/seed-captions
```

The command validates the project like a render does, then writes `subtitles.srt` and `subtitles.vtt` into a new folder. It never replaces existing files. `--shot exchange` captions one shot from its own frame 0. Success prints JSON with the cue count and file hashes; a failure prints a JSON error and exits with status 2.

- **Timing.** Cues follow the authored frames on the `audio.wav` timeline. Each boundary is rounded down to a whole millisecond so it falls after the previous frame’s onset and at or before the authored frame’s onset, without accumulated drift.
- **Overlapping speech:** cues never overlap. Where lines do, the interval is split and both lines are shown for the shared part.
- **Speakers.** Each spoken line starts with the character's `name`, as in `Milo: Hello.` By default, audio with no speaker, such as sound effects or narration, is omitted and counted in `omitted_unattributed`, even at zero gain. `--include-unattributed` adds audible lines without a label. All remaining lines with zero gain are omitted and counted in `omitted_muted`. Each omitted line is counted once.
- **Text.** Line breaks and control characters become spaces. WebVTT escapes `&`, `<` and `>`. SubRip uses `‹`, `›`, `(` and `)` in place of `<`, `>`, `{` and `}` to prevent players from reading them as styling. FFmpeg-based players may display literal `\N` and `\h` as a line break and a space, respectively.

Captions repeat the authored `text`. The command does not listen to the audio, so check the wording against the recording. If no lines remain after filtering, the command returns an error. Implementation: [`production_subtitles.py`](../scripts/production_subtitles.py).

## Resume, dependency reuse, and resource bounds

Every completed frame updates an atomic checkpoint. A process lock protects a shot or scene destination. Both new and resumed scene rendering check retained ownership before any writes, including a first-shot interruption that has only a nested shot checkpoint. A different project, scene, render kind, corrupt checkpoint, or unowned scene output produces an error; disabling cache reuse does not bypass ownership. Preserve the earlier output and use a new destination for a different render. The OS releases a process lock after a terminated process; there is no force-unlock workflow that ignores a live owner.

Reuse verifies every retained frame and required layer by hash. Visual signatures include renderer identity, source raster hashes, transform/mask/opacity/drawing state, camera effects, dimensions, filtering, and background. A changed drawing invalidates frames that use it. An FPS-only change can reuse identical PNG pixels while rewriting frame timing, audio, and the source manifest. Exact source dependencies still change when a semantic or timing input changes, so old reviews do not remain valid merely because some pixels were reused.

Scene PNGs are atomically hardlinked to their own identical shot frame where supported, with an atomic-copy fallback across filesystems or where linking is unavailable. Different frame indices are never hardlinked together. A scene and its corresponding shot file share storage on a supporting filesystem: editing either copy in place changes that same frame in both views and is detected by hashes. Treat completed renders as immutable evidence; import edited artwork as a new source version. Interrupted copy publication preserves the preceding complete destination.

Raster buffers and the decoded-image cache are bounded independently of duration. Metadata necessarily grows with the frame/layer count and is estimated separately. Scene preflight accounts for the assembled scene manifest, the largest current shot manifest, and raster work before writing; it rejects a scene that exceeds `limits.max_work_bytes` even if each shot is individually affordable. These are conservative work estimates, not a measured operating-system RSS guarantee.

| Bound | Effective rule |
| --- | --- |
| Accepted project raster | At most **2,000,000 pixels**, with each dimension at most 4,096; the loader's lower pixel bound applies |
| Accepted project FPS | Rational **1–60 fps**; internal helpers' 120 fps ceiling is defensive and does not enlarge the public contract |
| Internal raster ceiling | `4096 * 2160` pixels is an additional defensive limit for rendering/adapter helpers, not the accepted project maximum |
| Layers / frames | At most 256 composited layers per shot; at most 18,000 rendered frames, also subject to lower project limits |
| Source raster | At most the configured source-pixel budget; 64 MiB encoded file cap; source dimensions and hashes checked before decoding |
| Decoded source cache | LRU, at most 64 MiB and at most half the configured working budget |
| Shot raster output cache | At most 4 GiB, including retained frame/layer PNGs from earlier revisions; preserve/archive it and use a fresh destination when full |
| Audio | At most 32 mixed tracks, 8–192 kHz, signed 16-bit, one or two channels, 512 MiB WAV cap and independent sample-count cap |
| Storyboard | At most 64 selected frames, 1–8 columns, 64–640-pixel cell width, and 16 million output pixels |
| Editor handoff | At most 32 selected layered snapshots and 2 GiB total files; complete numbered animation sequence included |

The public project also bounds JSON size, asset inventory, shots, scenes, and total work; see [`production-contracts.md`](production-contracts.md). Retained old cache files are counted, not silently deleted. Generation, extraction, review, archive and render budgets are separate operations.

## Review actual output locally

Open `work/seed-exchange/preview.html` with its adjacent frames/layers/audio retained. The page is self-contained except for those local files, makes no model calls, and records no approval. A local server is an alternative if the browser's local-file policy restricts playback:

```bash
python -m http.server --bind 127.0.0.1 --directory work/seed-exchange 8000
```

Then open `http://127.0.0.1:8000/preview.html`. The controls scrub to an integer frame, step with buttons or arrow keys, show the exact interval and shot-local index, and expose current source hashes, event markers, shared contacts, and dialogue. Track checkboxes composite actual retained layer PNGs. Pin a frame for side-by-side comparison or an onion overlay. Hidden tracks affect both comparison views. A flattened render cannot provide separated layer visibility. While the frame field has focus, its number stays as you left it and the label beside it shows the current frame. A typed number applies when you press Enter or leave the field; Escape drops it.

Playback follows elapsed time and catches up after a stalled browser thread; it does not add one frame per callback. Audio is explicitly opted into. The preview preloads opted-in local WAV data and waits for a seekable range before seeking; an obsolete seek cannot rewind a later scrub. With audio playing, media time drives the preview frame. Playback stops at the final frame or when the page becomes hidden. There is no autoplay, including with reduced motion enabled. Image caching is bounded to 64 images and a nominal 32 MiB of decoded pixels; browser/runtime overhead is additional.

```bash
python scripts/production.py storyboard \
  --render-dir work/seed-exchange --destination work/seed-storyboard.png \
  --frames 0,48,96,144,228,300,360,431 --columns 4
```

A storyboard samples actual output frames and labels their indices. It is useful for identity, composition, and contact inspection, but cannot establish the quality of every intervening motion or replace timed review. Record an approval only through the dependency-bound review workflow after inspecting the relevant actual files.

## Portable editor handoff

```bash
python scripts/production.py export-editor \
  --render-dir work/seed-exchange \
  --destination work/seed-editor \
  --frames 0,144,228,431
```

The export contains the complete flattened numbered PNG sequence, `audio.wav`, an exact retained source render manifest, selected layered `.ora` drawings, `EDITING.md`, and `handoff.json`. Every file is listed and hash-bound. Validation compares handoff identity, dimensions, frame rate/count, numbered frame hashes, source manifest hash, actual PCM length, and snapshot source hashes; updating only an inventory hash cannot conceal a changed retained source or different timing.

Only the designated root `consumer-integration.json` and root `consumer-evidence/` hold auxiliary consumer results outside that core export inventory. Similarly named nested files do not evade the inventory. All encountered paths, including auxiliary evidence, reject symlinks, and consumer output paths are checked before an external application is called.

OpenRaster snapshots preserve raster layers and draw order after transforms, masks and camera have been baked into pixels. Their deterministic ZIP contains the mandatory first uncompressed mimetype, layer-stack XML, PNG layers, merged image, and thumbnail, following the official [file layout](https://www.openraster.org/baseline/file-layout-spec.html). The uppermost layer comes first in the XML, as defined by the official [layer-stack specification](https://www.openraster.org/baseline/layer-stack-spec.html). The supported reader handles source-over layers, offsets, opacity, visibility, and isolated groups; unsupported blending, nonisolated groups, unsafe paths, links, duplicate members, XML entities, and excessive allocations fail explicitly.

In Krita, open a selected `.ora`, edit its paint layers, and save a working `.kra`. For animation, create a document at the manifest's resolution and frame rate, set the end frame to N−1, then use **File → Import Animation Frames** with ascending numerical order, start 0, and step 1. Krita documents these [frame import controls](https://docs.krita.org/en/reference_manual/import_animation.html). Add `audio.wav` through the Timeline Docker's audio menu. Krita retains the audio path, so keep that WAV with the working document or reload it after relocation; see [Audio for Animation](https://docs.krita.org/en/reference_manual/audio_for_animation.html). If an editor cannot represent a particular rational rate, preserve the exact masters and use an editor that can conform it.

The numbered sequence provides editable animation pixels. The ORA files provide selected layered drawing edits. Neither reconstructs the source rig, parameterized component transforms, reusable clips, contacts, or an editable camera timeline inside Krita. Source project JSON and component artwork remain the editable production model. Bring edited drawings back through import as new versions and obtain current review before using them as approved assets.

### Separate three claims

| Evidence | What was exercised |
| --- | --- |
| `exported_assets: true` | Complete files were exported with manifests and hashes |
| `adapter_roundtrip_tested: true` | This adapter reopened the ORA and reconstructed pixels equal to the retained source PNG; sequence and actual audio contract also passed |
| `application_integration: verified` | An available real Krita imported the ORA and exported both PNG and ORA, preserving dimensions, pixels within one channel value, and layer count |

The optional `--exercise-krita` runs the available executable through its documented [export command](https://docs.krita.org/en/reference_manual/linux_command_line.html), with temporary configuration/cache/data directories and offscreen Qt. It installs no application. It records version, commands, diagnostics, exported evidence, and results in `consumer-integration.json`. If the executable is unavailable, the report says `not-performed`; adapter success does not become an integration result. Even successful drawing import/export leaves `timeline_integration: not-performed` until the actual animation timeline import is separately exercised. Visual acceptance remains a separate review in every case.

## Synthetic foley

`production_foley.py` computes short sound effects from a seed and places them on a scene's footfalls and prop handoffs. No recording is used:

```bash
python scripts/production_sources.py restore-pilot --destination output/milo-luma
python scripts/production_foley.py cues \
  --project output/milo-luma \
  --scene seed-exchange \
  --destination work/seed-foley --seed 7 --footstep footstep_stone

python scripts/production_foley.py synthesize \
  --sound chime_gentle --seed 7 --sample-rate 48000 --duration-s 1.5 \
  --destination work/chime.wav
```

The sounds are `footstep_soft`, `footstep_stone`, `prop_handoff_tap`, `servo_whir` and `chime_gentle`. Each is a mono 16-bit WAV at 24 or 48 kHz, from 0.01 to 10 seconds long. It starts and ends at zero, its samples sum to zero, and it peaks at -12 dBFS. The same sound, seed, rate and duration give the same bytes on every platform. `synthesize` is the way to get the servo and the chime, which no authored event asks for.

`synthesize` rounds the decimal duration in `--duration-s` to the nearest sample. An exact half sample rounds up.

`cues` reads the project and never changes it. Choose a new destination outside the project. Use a direct path without links, junctions or `..` for both commands. The [publisher](atomic-publication.md) leaves an empty private staging directory beside the output.

The cue folder contains `cue-sheet.json` and one WAV per shot that has events. A shot gets a single track however many steps it has, because a render mixes at most 32 tracks for a whole scene. A sheet can contain up to 4,096 cues and each track can span up to ten minutes.

- **Footfalls** start on the first frame of an authored `foot` contact during clip playback when the character and foot component are visible. Add a contact to the clip for each landing you want to hear. A contact that continues across a loop or a cut between clips sounds only once. A retained pose can carry an existing contact through a gap. At a clip entry, if the previous frame was outside playback or the outgoing placement never played a foot marker for that same component and anchor, a new contact sounds only if its anchor came down by more than 0.01 world pixels since the previous frame. When adjacent shots declare position continuity for the character, frame 0 uses the preceding shot’s last displayed frame and the same clip entry rule. Otherwise only a looping clip can cue a step at frame 0, using the last frame of its cycle.
- **Handoffs** use `prop_handoff_tap` on the frame of an ownership change when the prop is visible.
- **Rate** follows the existing scene audio. All tracks must be 16-bit mono or stereo PCM WAVs at the same supported rate. With no existing audio, the default is 48 kHz. Even with `--shot`, the full scene and each shot must fit the renderer's 512 MiB stereo WAV limit.
- **Timing** uses the scene timeline even with `--shot`. Each cue's `start_sample` is the rounded scene sample of the event minus the rounded scene sample of the shot's first frame. A standalone shot render reuses the same WAV, so a cue can differ from its rounded shot-local position by one sample.
- **Evidence:** `cues` in the sheet lists each event's frame, source, sound, seed and samples. Every track's provenance has the origin `synthetic-foley`.

The WAV generator writes standard little-endian PCM. Use a little-endian host for scene mixing. The existing renderer swaps native samples an extra time on big-endian hosts, which can affect gain and overlapping tracks.

To use the sheet, work on a copy of the project. If another source records the scene's hash as evidence, preserve that file and give the editable scene its own independent file before exporting. The check also detects hard links and case aliases.

For both manifest edits below, write a fresh file in the same directory and use `os.replace` to replace the manifest in the copy. Editing either manifest in place can change the original project when the copy shares hard links with it.

1. Copy only missing WAVs to the paths listed in the sheet, creating missing directories under `audio/foley`. Never replace files or follow links. Skip an existing regular file only if its SHA-256 matches the sheet. Stop if a file differs or a directory is blocked.
2. Append `shots.<shot-id>.audio` from the sheet to the `audio` list of that shot in its scene file. To match the exporter's checks for the 16 MiB scene and 1 GiB project source limits, write `(json.dumps(scene, indent=2) + "\n").encode("utf-8")` to the fresh file and replace the scene manifest.
3. Update the scene's SHA-256 in a fresh copy of `project.json` without changing the formatting. Replace `project.json` and run `production.py validate`.

This changes the shot, so its reviews need renewal. Lower `gain` in a record to make its track quieter; run `cues` again with another seed for different steps. Nobody has listened to the result, so listen before approving it.

## Reproduce focused checks

```bash
python -m unittest discover -s tests -p 'test_production_foley.py' -v
python -m unittest discover -s tests -p 'test_production_render.py' -v
python -m unittest discover -s tests -p 'test_production_adapter.py' -v
python -m unittest discover -s tests -p 'test_production_preview.py' -v
python -m unittest discover -s tests -p 'test_production_pilot.py' -v
python -m unittest discover -s tests -p 'test_production_subtitles.py' -v
```

The preview suite uses Playwright against a local server and checks actual canvas pixels, frame stepping, stalled-thread catch-up, layer visibility, pinned comparison, audio seeking, and reduced-motion behavior. Configure `PLAYWRIGHT_BROWSERS_PATH` or `HATCH_BROWSER_EXECUTABLE` to an installed supported browser. A missing optional browser can be reported as unavailable; once a binary is found, launch or behavior failures are test failures. Current focused logs are in [`tests/results`](../tests/results). The adapter's optional real Krita exercise is reported separately from its format tests; synthetic fixtures exercise software behavior and do not substitute for production-art acceptance.

Set `HATCH_PRODUCTION_PILOT` to an already materialized pilot root to test it directly. Without that override, the pilot suite restores the checked source bundle and separate original-audio bundle into a temporary project, including the original speech WAVs, text, receipts, and Flite copyright. It then rebuilds components, cues and scenes while forbidding all subprocesses and reporting external executables unavailable. This proves that rebuilding retained speech needs no new TTS or FFmpeg invocation; optional movie encoding remains separate. A missing or corrupt retained source/audio bundle is a build failure when the bundle is expected, rather than permission to invent replacement evidence. The older `HATCH_PRODUCTION_PILOT_ROOT` alias and complete-project bundle remain supported.
