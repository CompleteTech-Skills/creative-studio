"""Bounded, hash-checked comparison of caller-supplied character masks.

This module measures raster coverage only. It does not render, segment, align,
resize, identify or approve characters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path


MAX_MASK_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 8_000_000
MAX_DIMENSION = 8192
_HASH = re.compile(r"[0-9a-f]{64}\Z")


def _read_regular(root: Path, relative: str) -> bytes:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("mask path must be a nonempty root-relative path")
    rel = Path(relative)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError("mask path must stay below the supplied root")
    current = root
    for index, part in enumerate(rel.parts):
        current = current / part
        try:
            info = current.lstat()
        except OSError:
            raise ValueError("mask file is unavailable") from None
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("mask path cannot contain symlinks")
        if index < len(rel.parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise ValueError("mask parent is not a directory")
        if index == len(rel.parts) - 1 and not stat.S_ISREG(info.st_mode):
            raise ValueError("mask must be a regular file")
    if info.st_size > MAX_MASK_BYTES:
        raise ValueError("mask exceeds the byte limit")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(current, flags)
        with os.fdopen(fd, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_ino != info.st_ino or opened.st_dev != info.st_dev:
                raise ValueError("mask changed while opening")
            data = stream.read(MAX_MASK_BYTES + 1)
    except OSError:
        raise ValueError("mask file is unavailable") from None
    if len(data) > MAX_MASK_BYTES or len(data) != info.st_size:
        raise ValueError("mask changed or exceeds the byte limit")
    return data


def _parse_pgm(data: bytes, width: int, height: int) -> list[bool]:
    # The deliberately narrow header makes byte count and dimensions unambiguous.
    match = re.match(rb"P5\n([1-9][0-9]*) ([1-9][0-9]*)\n255\n", data)
    if not match:
        raise ValueError("mask must use the canonical PGM P5 8-bit encoding")
    encoded_width, encoded_height = (int(match.group(1)), int(match.group(2)))
    if (encoded_width, encoded_height) != (width, height):
        raise ValueError("PGM dimensions do not match the descriptor")
    pixels = data[match.end():]
    if len(pixels) != width * height:
        raise ValueError("PGM pixel byte count does not match dimensions")
    if any(value not in (0, 255) for value in pixels):
        raise ValueError("PGM mask pixels must be binary 0 or 255")
    return [value != 0 for value in pixels]


def _descriptor(root: Path, value: dict, label: str):
    if not isinstance(value, dict):
        raise ValueError(f"{label} descriptor must be an object")
    if value.get("available", True) is False:
        return {"available": False, "subject": value.get("subject"), "frame": value.get("frame"),
                "view": value.get("view"), "reason": value.get("reason", "mask unavailable")}, None
    for field in ("subject", "frame", "view"):
        item = value.get(field)
        if isinstance(item, bool) or not isinstance(item, (str, int)) or (isinstance(item, str) and not item.strip()):
            raise ValueError(f"{label} {field} is required")
    width, height = value.get("width"), value.get("height")
    if (isinstance(width, bool) or not isinstance(width, int) or isinstance(height, bool)
            or not isinstance(height, int) or width < 1 or height < 1
            or width > MAX_DIMENSION or height > MAX_DIMENSION or width * height > MAX_PIXELS):
        raise ValueError(f"{label} dimensions are invalid or exceed limits")
    expected = value.get("sha256")
    if not isinstance(expected, str) or not _HASH.fullmatch(expected):
        raise ValueError(f"{label} sha256 must be a lowercase SHA-256 digest")
    source = _read_regular(root, value.get("path"))
    actual = hashlib.sha256(source).hexdigest()
    if actual != expected:
        raise ValueError(f"{label} input SHA-256 mismatch")
    pixels = _parse_pgm(source, width, height)
    record = {"available": True, "subject": value["subject"], "frame": value["frame"],
              "view": value["view"], "width": width, "height": height,
              "path": value["path"], "sha256": actual}
    return record, pixels


def _bounds(pixels, width, height):
    coords = [(index % width, index // width) for index, active in enumerate(pixels) if active]
    if not coords:
        return None, None
    xs, ys = zip(*coords)
    box = [min(xs), min(ys), max(xs), max(ys)]
    center = [sum(xs) / len(xs) + 0.5, sum(ys) / len(ys) + 0.5]
    return box, center


def _ppm(width: int, height: int, pixels: bytes) -> bytes:
    return f"P6\n{width} {height}\n255\n".encode("ascii") + pixels


def _atomic_write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".continuity-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return hashlib.sha256(data).hexdigest()


def compare_masks(root, left, right, output_dir):
    """Compare two descriptors and write deterministic PPM artifacts and JSON report."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise ValueError("root must be an existing directory")
    lrec, lm = _descriptor(root_path, left, "left")
    rrec, rm = _descriptor(root_path, right, "right")
    report = {"kind": "continuity-silhouette-comparison", "version": "1.0.0",
              "inputs": {"left": lrec, "right": rrec}, "metrics": None,
              "status": None, "outputs": {}, "identity_approved": False,
              "overlay_key": {"left_only": [255, 0, 0], "shared": [255, 255, 0],
                              "right_only": [0, 0, 255], "background": [0, 0, 0]}}
    if lm is None or rm is None:
        report["status"] = "missing"
        report["coverage"] = "one or both masks were declared unavailable"
    elif (lrec["subject"] != rrec["subject"] or lrec["view"] != rrec["view"]
          or lrec["width"] != rrec["width"] or lrec["height"] != rrec["height"]):
        report["status"] = "incompatible"
        report["coverage"] = "subject, view or image dimensions do not match"
    else:
        width, height = lrec["width"], lrec["height"]
        union = sum(a or b for a, b in zip(lm, rm))
        intersection = sum(a and b for a, b in zip(lm, rm))
        gained = sum((not a) and b for a, b in zip(lm, rm))
        lost = sum(a and (not b) for a, b in zip(lm, rm))
        left_bounds, left_center = _bounds(lm, width, height)
        right_bounds, right_center = _bounds(rm, width, height)
        both_empty = not any(lm) and not any(rm)
        displacement = (None if left_center is None or right_center is None else
                        [right_center[0] - left_center[0], right_center[1] - left_center[1]])
        report["status"] = "empty" if both_empty else "comparable"
        report["coverage"] = "both masks are empty" if both_empty else "complete for supplied binary masks"
        report["metrics"] = {"iou": None if union == 0 else intersection / union,
                             "intersection_pixels": intersection, "union_pixels": union,
                             "gained_pixels": gained, "lost_pixels": lost,
                             "bounds": {"left": left_bounds, "right": right_bounds},
                             "centroid_displacement": displacement}
        overlay = bytearray(width * height * 3)
        side = bytearray(width * height * 6)
        for i, (a, b) in enumerate(zip(lm, rm)):
            if a and b:
                color = (255, 255, 0)
            elif b:
                color = (0, 0, 255)
            elif a:
                color = (255, 0, 0)
            else:
                color = (0, 0, 0)
            overlay[i * 3:i * 3 + 3] = bytes(color)
            side[i * 6:i * 6 + 3] = bytes((255, 0, 0) if a else (0, 0, 0))
            side[i * 6 + 3:i * 6 + 6] = bytes((0, 255, 255) if b else (0, 0, 0))
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if report["status"] in ("comparable", "empty"):
        width, height = lrec["width"], lrec["height"]
        artifacts = {"overlay.ppm": _ppm(width, height, overlay),
                     "side-by-side.ppm": _ppm(width * 2, height, bytes(side))}
        for name, data in artifacts.items():
            key = "side_by_side" if name == "side-by-side.ppm" else "overlay"
            report["outputs"][key] = {"path": name, "sha256": _atomic_write(output_path / name, data)}
    encoded_report = (json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    report_digest = _atomic_write(output_path / "report.json", encoded_report)
    # The report cannot include its own digest without a recursive definition.
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="root directory for mask paths")
    parser.add_argument("--request", required=True, help="JSON object containing left and right descriptors")
    parser.add_argument("--output", required=True, help="output directory for report and PPMs")
    args = parser.parse_args(argv)
    try:
        request = json.loads(Path(args.request).read_text(encoding="utf-8"))
        if not isinstance(request, dict) or set(request) != {"left", "right"}:
            raise ValueError("request must contain exactly left and right descriptors")
        result = compare_masks(args.root, request["left"], request["right"], args.output)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"error": "INVALID_SILHOUETTE_REQUEST", "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
