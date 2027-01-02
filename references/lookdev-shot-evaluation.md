# Evaluating an animated LookDev shot

`lookdev_shot_evaluation.evaluate_shot(base, overrides, tracks, frame, *, locks=())`
provides one entry point for an authored shot and a sampled frame. It first
checks the signed base state, applies whole-property shot overrides through
`lookdev_styles.shot_state`, then samples animation through
`lookdev_tracks.evaluate_state`. The output is the evaluated state for that
frame; it does not execute shaders or render an image.

Each lock is a nonempty key path, such as
`["materials", "body", "palette"]`. Locks may name a namespace, a complete
property, or a nested value. The same paths are checked by both evaluation
stages. Since shot overrides replace a whole top-level property, an override
of `materials.body` must retain any locked descendants with their original
values. Changing or removing a locked descendant is rejected. Tracks that
change a locked value are rejected as well. Unknown lock paths and attempts to
lock or animate root metadata such as `schema_version` or `sha256` are invalid.

Pass the original signed base for every call. Evaluation is stateless, so seeks
can visit frames and shots in any order without inheriting another result.
Neither overrides nor track sampling mutate the base. The style owner performs
whole-property override checks and refreshes the state digest; the track owner
checks track bindings and lock behavior. Both retain their color validation
and derived color digest updates. Interpolation remains owned by
`lookdev_tracks`; color conversion and shader execution remain with their
existing owners.

Focused tests:

```bash
python -m unittest discover -s tests -p 'test_rig_lookdev_shot_evaluation.py' -v
```
