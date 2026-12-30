"""Deterministic activation of pre-authored fracture fragments.

This decides when a valid PhysicsWorld changes a fracture body into its
declared fragments. Mesh preparation and solver execution remain separate.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Iterable

from physics_contracts import validate_contract

MAX_LOADS = 100_000


def _magnitude(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite nonnegative number")
    value = float(value)
    if not math.isfinite(value) or value < 0 or value > 1e12:
        raise ValueError(f"{field} must be a finite nonnegative number within bounds")
    return value


def _world_bodies(world: dict) -> tuple[dict, dict]:
    validate_contract(world, "PhysicsWorld")
    bodies = {body["id"]: body for body in world["bodies"]}
    fractures = {key: body for key, body in bodies.items() if "fracture" in body}
    parents = {}
    for parent_id, body in fractures.items():
        if body["mode"] == "dynamic":
            raise ValueError(f"fracture parent {parent_id} must be non-dynamic while intact")
        for fragment_id in body["fracture"]["fragments"]:
            fragment = bodies[fragment_id]
            if fragment["mode"] != "dynamic" or fragment["category"] == "fracture":
                raise ValueError(f"fragment {fragment_id} must be a dynamic leaf body")
            if fragment.get("parent") is not None:
                raise ValueError(f"fragment {fragment_id} has ambiguous transform ownership")
            if fragment_id in parents:
                raise ValueError(f"fragment {fragment_id} has multiple fracture owners")
            parents[fragment_id] = parent_id
    return bodies, fractures


def activate_fractures(world: dict, loads: Iterable[dict] | None = None) -> list[dict]:
    """Return one ordered intact-to-fragments change per triggered parent.

    Measured load samples contain ``frame``, ``sequence``, ``body``, ``force``,
    ``torque``, ``force_unit`` and ``torque_unit``. Both thresholds are
    inclusive and evaluated independently. Passing ``loads`` selects measured
    input; omitting it evaluates authored PhysicsWorld ``break`` events.
    """
    _, fractures = _world_bodies(world)
    result = {}
    if loads is not None:
        iterator = iter(loads)
        samples = []
        for _ in range(MAX_LOADS + 1):
            try:
                samples.append(next(iterator))
            except StopIteration:
                break
        if len(samples) > MAX_LOADS:
            raise ValueError("measured load stream exceeds the sample bound")
        previous = None
        start, end = world["frame_range"]["start"], world["frame_range"]["end"]
        required = {"frame", "sequence", "body", "force", "torque", "force_unit", "torque_unit"}
        for index, sample in enumerate(samples):
            if not isinstance(sample, dict) or set(sample) != required:
                raise ValueError(f"malformed measured load at index {index}")
            body_id, frame, sequence = sample["body"], sample["frame"], sample["sequence"]
            if not isinstance(body_id, str) or body_id not in fractures:
                raise ValueError(f"load references unknown fracture body at index {index}")
            if (type(frame) is not int or not 0 <= frame <= 2**31 - 1 or not start <= frame < end or
                    type(sequence) is not int or not 0 <= sequence <= 2**31 - 1):
                raise ValueError(f"load has invalid frame or sequence at index {index}")
            order = frame, sequence
            if previous is not None and order <= previous:
                raise ValueError("measured loads must be strictly ordered by frame and sequence")
            previous = order
            if sample["force_unit"] != "newton" or sample["torque_unit"] != "newton-meter":
                raise ValueError("measured loads must declare newton and newton-meter")
            force, torque = _magnitude(sample["force"], "force"), _magnitude(sample["torque"], "torque")
            fracture = fractures[body_id]["fracture"]
            causes = []
            if force >= fracture["break_force"]:
                causes.append("force")
            if torque >= fracture["break_torque"]:
                causes.append("torque")
            if causes and body_id not in result:
                result[body_id] = {"body": body_id, "fragments": list(fracture["fragments"]),
                                   "frame": frame, "sequence": sequence,
                                   "cause": "measured-" + "+".join(causes),
                                   "observation": dict(sample)}
    else:
        start, end = world["frame_range"]["start"], world["frame_range"]["end"]
        for event in world["events"]:
            if event["type"] != "break":
                continue
            body_id = event["target"]
            if body_id not in fractures:
                raise ValueError("authored break event targets a non-fracture body")
            if type(event["frame"]) is not int or not start <= event["frame"] < end:
                raise ValueError("authored break event is outside the world frame range")
            if body_id not in result:
                result[body_id] = {"body": body_id, "fragments": list(fractures[body_id]["fracture"]["fragments"]),
                                   "frame": event["frame"], "sequence": event["sequence"],
                                   "cause": "authored-break", "observation": dict(event)}
    return sorted(result.values(), key=lambda change: (change["frame"], change["sequence"], change["body"]))
