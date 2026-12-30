# Animation3D preserve world handoffs

`animation3d_handoff` evaluates one prop at one requested frame from its
initial ownership state and the supplied native rig motions. It uses each
rig's animation evaluator to sample its pose and the rig attachment owner to
resolve the named sockets and compute world transforms. It does not render,
solve IK, or interpolate a transfer.

## Inputs

Start with a schema-valid `animation_interaction_3d` document. For a transfer,
give each participant an `actor_id`, `hand_bone`, and `grip_anchor`; the actor
IDs must resolve to the supplied native rigs and the anchors must resolve to
real sockets on those rigs. Supply the initial prop exactly once, with its
owner and socket, plus one native motion for each actor. Motion sampling is
absolute at the requested frame, so seeking frames in any order does not
depend on a previous evaluation.

The example below describes the required data relationships. The exact native
motion objects are the same ones accepted by `rig_animation.evaluate_animation`:

```python
interaction = {
    "schema_version": 1,
    "kind": "animation_interaction_3d",
    "id": "parcel-pass",
    "participants": [
        {"actor_id": "giver", "role": "giver", "hand_bone": "hand.R", "grip_anchor": "palm.R"},
        {"actor_id": "receiver", "role": "receiver", "hand_bone": "hand.L", "grip_anchor": "palm.L"},
    ],
    "prop_id": "parcel",
    "start_frame": 0,
    "end_frame": 24,
    "synchronization_markers": [],
    "ownership_changes": [{
        "frame": 12,
        "previous_owner": "giver",
        "next_owner": "receiver",
        "previous_anchor": "palm.R",
        "next_anchor": "palm.L",
        "world_pose_policy": "preserve",
        "transfer_duration_frames": 0,
    }],
    "constraints": [],
    "position_tolerance_m": 0.02,
    "orientation_tolerance_rad": 0.1,
    "failure_policy": "error",
}

# Evaluate from the initial prop and both independently moving native motions.
# The prop's initial local transform is offset from the giver's socket.
at_18 = evaluate_handoff(interaction, actors, initial_prop, motions, frame=18)
at_6 = evaluate_handoff(interaction, actors, initial_prop, motions, frame=6)
at_18_again = evaluate_handoff(interaction, actors, initial_prop, motions, frame=18)
```

The first result is owned by the receiver and retains the prop's initial
world-space offset at the frame 12 transfer. The receiver's later hand motion
moves it independently; the giver's motion continues independently as well.
The results for frames 18 and 6 can be requested in either order, and repeated
frame 18 evaluation produces the same state because each result is rebuilt
from the initial prop and native samples.

## Failures and limits

The ownership events must form a valid chain: every event's previous owner
must equal the owner established by the initial prop or the preceding
successful event. A broken chain is rejected. At the event frame, the two
resolved sockets must meet within both the positional and angular grip
tolerances. A missed grip under `failure_policy: "error"` raises a failure;
under `"flag_for_review"`, the result is flagged and the prop keeps its
previous single owner. A failed event never assigns a second owner.

Only instantaneous `world_pose_policy: "preserve"` transfers in the shared
world frame are supported. Blended or explicit transfer policies, and any
nonzero transfer duration, are rejected as unsupported. The evaluator handles
one prop; it does not create additional prop instances. Rendering and new IK
solvers are outside this interaction evaluator.
