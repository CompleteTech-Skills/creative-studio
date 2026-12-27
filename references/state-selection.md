# Select expanded character states

Read this before compiling a state selection. [Character states](character-states.md) holds the full catalog guide.

Read [character states](character-states.md) for catalog discovery, packs, archetypes, recipes and complete examples. Use `python scripts/hatch.py states list`, `states search curious`, `states show running`, `states packs` and `states archetypes` to inspect definitions and generation requirements. The catalog's `running` remains task processing; directional running uses separate identifiers.

Compile a selected subset before preparing artwork:

```bash
python scripts/hatch.py states compile --selection examples/state-selections/expressive-cat.json --output output/cat-profile.json
python scripts/hatch.py prepare --run-dir output/cat-run --profile output/cat-profile.json --pet-name Miso --reference art/cat.png
```

Read the compilation estimates, substitutions and omissions. Confirm the chosen archetype/capabilities against the actual reference; presets are assumptions. Use explicit `--anatomy-policy substitute` or `filter` only when that behavior is intended. Reconcile required props with `identity.approved_props`. The adjacent `.selection.json` is validated, copied into the run, and retained with review/export evidence. Keep it with the profile. Select new states in a new run; `revise-profile` retains original selection provenance as history.

Treat every catalog entry as a definition, not generated artwork. `states preview` reports available assets and their origin/review status; an ungenerated state has no animation preview. Never build or generate the Complete Character Studio as one atlas. Use bounded subsets, inspect state/frame/memory/call estimates, and retain the existing attempt/concurrency/budget controls. Use `--reduced-motion` at compilation for one expressive still per selected state, or the ordinary per-state still alternatives in browser playback. Expanded profiles are custom exports; they do not extend Codex's fixed nine rows.
