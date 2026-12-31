"""Exact frame selection for validated silent-video frame inventories.

This module only describes a new timeline and its source-frame references. It
does not read, transform, resize, or encode image data. Output sample times are
the half-open interval ``[0, source_duration)`` at the requested frame rate.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import json

from silent_video import fps_fraction, validate_source

# A separate ceiling allows deliberate upsampling while bounding memory use.
MAX_OUTPUT_FRAMES = 180_000


def _rate(value, name):
    try:
        return fps_fraction(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from None


def _ceil(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def _nearest_ties_up(value: Fraction) -> int:
    """Round a nonnegative rational to nearest integer, with halves upward."""
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def retime_inventory(source, output_rate, policy=None,
                     max_output_frames=MAX_OUTPUT_FRAMES):
    """Return an exact, bounded output-to-source frame map.

    ``policy`` is required when rates differ and must be ``nearest_ties_up``
    (nearest source frame, with exact ties rounded to the later frame) or
    ``floor`` (the source frame whose presentation time is at or before the
    output time). At equal rates the mapping is identity and policy may be
    omitted; a supplied policy must still be one of those supported values.

    Frame ``k`` is presented at ``k / output_rate``. The terminal source time
    ``len(source.frames) / source_rate`` is excluded. A nearest sample that
    would reach the terminal frame is pinned to the final existing frame.
    Times are returned as :class:`fractions.Fraction` values. Input frame
    records, including their original index, path, byte count and SHA-256, are
    copied into each output frame record.
    """
    validate_source(source)
    out_rate = _rate(output_rate, "output rate")
    in_rate = _rate(source["fps"], "source rate")
    allowed = {"nearest_ties_up", "floor"}
    if policy is not None and (not isinstance(policy, str) or policy not in allowed):
        raise ValueError("policy must be 'nearest_ties_up' or 'floor'")
    if in_rate != out_rate and policy is None:
        raise ValueError("explicit conversion policy required when rates differ")
    if policy is None:
        policy = "nearest_ties_up"
    if type(max_output_frames) is not int or max_output_frames < 1:
        raise ValueError("max_output_frames must be a positive integer")

    frame_count = len(source["frames"])
    duration = Fraction(frame_count, 1) / in_rate
    count = _ceil(duration * out_rate)
    if count > max_output_frames:
        raise ValueError("retime output exceeds frame expansion limit")

    # All arithmetic and bounds checks above occur before either output list
    # is allocated. Source timestamps are exact multiples of 1 / input rate.
    indices = []
    times = []
    for output_index in range(count):
        at = Fraction(output_index, 1) / out_rate
        source_position = at * in_rate
        if policy == "floor":
            source_index = source_position.numerator // source_position.denominator
        else:
            source_index = _nearest_ties_up(source_position)
        source_index = min(source_index, frame_count - 1)
        indices.append(source_index)
        times.append(at)

    usage = Counter(indices)
    selected = []
    for output_index, (source_index, at) in enumerate(zip(indices, times)):
        frame = dict(source["frames"][source_index])
        selected.append({"output_index": output_index, "presentation_time": at,
                         "source_index": source_index, "source_frame": frame})
    canonical = json.dumps(source, sort_keys=True, separators=(",", ":"),
                           allow_nan=False).encode("utf-8")
    return {
        "schema_version": 1,
        "kind": "silent-video-retime-map",
        "source_manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "source_fps": Fraction(in_rate),
        "output_fps": Fraction(out_rate),
        "policy": policy,
        "rounding": "nearest ties round later" if policy == "nearest_ties_up" else "floor",
        "terminal_boundary": "excluded; terminal nearest selection pins to final source frame",
        "output_count": count,
        "output_times": times,
        "source_indices": indices,
        "frames": selected,
        "dropped_frames": frame_count - len(usage),
        "repeated_frames": sum(amount - 1 for amount in usage.values() if amount > 1),
    }


__all__ = ["MAX_OUTPUT_FRAMES", "retime_inventory"]
