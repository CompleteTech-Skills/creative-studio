# Animation3D state-machine transition selection

`animation3d_transitions.select_transition` evaluates one state-machine decision from a supplied snapshot. It is a pure selection step: it does not advance playback, execute a crossfade, decode clips, or mutate the machine or caller inputs.

```python
from animation3d_transitions import select_transition

result = select_transition(
    machine, current_state='idle',
    parameter_updates={'moving': True},
    pending_triggers={'jump'},
    normalized_progress=0.0,
    crossed_markers=set(),
)
```

The machine must be a valid Animation3D state-machine contract. Selection reuses `animation3d_contracts.validate_contract`, including its state, parameter, transition, condition and expansion checks. The validator limits wildcard-expanded transitions to `MAX_STATE_TRANSITION_EXPANSIONS` (65,536). Malformed updates and invalid decision inputs fail with a `RigError`; they are not silently coerced.

## Evaluation

Parameter updates are keyed by declared parameter name and must match its declared type: `bool`, `float`, or `int`. A boolean is not treated as a number, so `False` does not equal numeric zero. Trigger parameters are supplied through `pending_triggers`, as parameter names; they are conditions, not persistent boolean values. Values not supplied in an update retain their declared defaults for this decision.

A candidate applies when its `from_state` is the current state or `*`, and its condition group passes. `condition_mode: all` requires every condition; `any` requires at least one. Supported operators are `eq`, `neq`, `lt`, `lte`, `gt`, `gte` for compatible non-trigger parameters and `triggered` for trigger parameters.

Exit gates are also required when authored. `exit_time_normalized` is met when the supplied normalized progress reaches or exceeds that value. An `exit_marker` is met only when its name is in `crossed_markers` for this decision. The selector uses the supplied snapshot and does not estimate missed markers from progress; callers replaying a late update should include every marker crossed since the prior decision.

Among applicable candidates, the highest numeric `priority` wins. If candidates remain tied, selection is deterministic: the concrete current-state source takes precedence over a wildcard source, then transition IDs sort in ascending Unicode code-point order. If no candidate applies, the selected transition is `None` and triggers remain pending.

The result includes the selected transition, remaining triggers, and a rejection record for each non-selected candidate explaining whether its source, condition group, or exit gate failed (or that it lost priority/tie ordering). A trigger is consumed only when the selected transition uses that trigger in a passing `triggered` condition. Other pending triggers remain available for the next decision.

## Replay

For reproducible replay, provide the same validated machine, current state, parameter updates, pending-trigger set, normalized progress and crossed-marker set. The function has no clock, random source or hidden state. Store the returned remaining triggers and apply the selected transition in the caller’s state machine; the selector does not update the current state. Replay therefore reproduces the same choice and rejection reasons when these inputs match.

This module chooses transitions only. Blend execution, interruption policy execution, phase synchronization and clip playback remain outside its scope.
